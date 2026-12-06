#!/usr/bin/env python3
"""Fund Manager add-on for TradingAgents (does not modify the native project).

Pipeline:
  1. latest per-ticker TradingAgents reports (holdings + optional watchlist candidates)
  2. quantitative portfolio picture (prices, weights, P&L, correlations, vol, beta, VaR,
     stress, concentration, drift, market regime, FRED macro, candidate diversification)
  3. Fund Manager (Sol) writes a DRAFT whole-portfolio plan incl. a dynamic cash target
  4. portfolio risk team (Aggressive / Conservative / Neutral) debates the draft, N rounds
  5. Fund Manager reads the debate and issues the FINAL plan (with changes vs draft)

Runs inside the tradingagents Docker image (reuses yfinance/pandas/openai and .env).
"""
from __future__ import annotations

import argparse
import html
import hashlib
import json
import math
import os
import re
import sys
import time
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ADDON_DIR = Path(__file__).resolve().parent
ADDONS_ROOT = ADDON_DIR.parent
if str(ADDONS_ROOT) not in sys.path:
    sys.path.insert(0, str(ADDONS_ROOT))
from portfolio_book import PortfolioBookError, normalize_book
from trade_validation import TradePolicyError, parse_trade_policy, validate_trades as validate_account_trades
from decision_continuity import (attach_position_results, build_decision_context,
                                 previous_review, validate_decision_contract)
DATA_ROOT = Path(os.getenv("FM_DATA_ROOT", "/home/appuser/.tradingagents"))
DEFAULT_MODEL = os.getenv("FUND_MANAGER_MODEL", "openai/gpt-6.1-sol")
# Quick model already used for per-stock runs (cli prefs: openai/gpt-6-luna).
# Neutral uses it so that voice is not the fund manager's own Sol model.
# Conservative is Opus on purpose: Cayden wants that seat in the risk debate.
QUICK_MODEL = "openai/gpt-6-luna"
CONSERVATIVE_MODEL = "anthropic/claude-opus-5.5"
OPENROUTER_BASE = os.getenv("FUND_MANAGER_BASE_URL", "https://openrouter.ai/api/v1")
BENCH = "SPY"
TRADING_DAYS = 252
REGIME_SYMBOLS = ["QQQ", "SMH", "IWM", "^VIX", "^VIX3M"]
# Fallback only. A live run reads data/targets.json "ai_sleeve" and merges it
# over this table. Ticker weights override theme weights. 0 excludes a name.
# AAPL is 0 after the 2026-11-05 Yahoo check (corr to SMH about 0.05 over 1y
# and -0.12 over 60 sessions, below MSFT and GOOG and below 0.5).
DEFAULT_AI_SLEEVE = {
    "theme_weight": {"ai_growth": 1.0},
    "ticker_weight": {
        "AAPL": 0.0, "MSFT": 1.0, "GOOG": 1.0, "GOOGL": 1.0, "SPY": 0.33,
        "QQQ": 0.50, "SMH": 1.0, "IWM": 0.0, "XLE": 0.0, "XLF": 0.0, "GLD": 0.0,
    },
}
RISK_POLICY = {
    "ai_sleeve": DEFAULT_AI_SLEEVE,
    "earnings_warn_days": 7,
    # Retained for legacy reports; instrument type is not the owner's investment role.
    "core_etf_warn_pct": 100.0,
    "core_etf_breach_pct": 100.0,
}
# Used when a holding has no quote type. Any instrument whose type is etf counts too.
KNOWN_ETFS = frozenset({
    "SPY", "QQQ", "SMH", "IWM", "XLE", "XLF", "GLD", "XLV", "XLP", "XLU", "TLT", "DRAM", "DISK",
})


def log(msg: str) -> None:
    print(f"[fund-manager] {msg}", flush=True)


# --------------------------------------------------------------------------- inputs
def load_json(path: Path, default=None):
    if path and path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return default


def approved_target_weights(targets: dict | None) -> dict:
    """Return only allocation weights explicitly approved by the owner.

    Older targets.json files may contain `weights_pct` copied from the example
    template. Preserve those files, but never treat those example values as an
    investment mandate.
    """
    raw = (targets or {}).get("approved_targets_pct")
    if not isinstance(raw, dict):
        return {}
    return {str(ticker): float(weight) for ticker, weight in raw.items()
            if isinstance(weight, (int, float)) and not isinstance(weight, bool)
            and math.isfinite(float(weight)) and 0 <= float(weight) <= 100}


def approved_portfolio_guidance(targets: dict | None) -> dict | None:
    """Read the owner's explicitly approved soft portfolio mix, if configured."""
    raw = (targets or {}).get("portfolio_guidance")
    if not isinstance(raw, dict):
        return None
    try:
        values = {key: float(raw[key]) for key in
                  ("cash_reference_pct", "long_term_pct", "swing_pct")}
    except (KeyError, TypeError, ValueError):
        return None
    if (not all(math.isfinite(v) and 0 <= v <= 100 for v in values.values())
            or abs(sum(values.values()) - 100) > 0.01):
        return None
    return {**values, "cash_is_soft": True, "force_rebalance": False,
            "sector_weights_are_guidelines": True, "swing_horizon": "flexible"}


def find_latest_reports(reports_dir: Path, tickers: list[str], since: str | None) -> dict:
    """Latest report folder per ticker: <TICKER>_<YYYYMMDD>_<HHMMSS>."""
    latest: dict[str, tuple[str, Path]] = {}
    if not reports_dir.exists():
        return {}
    for d in reports_dir.iterdir():
        if not d.is_dir():
            continue
        m = re.match(r"^(.+)_(\d{8}_\d{6})$", d.name)
        if not m:
            continue
        tk, stamp = m.group(1), m.group(2)
        if tk not in tickers:
            continue
        if since and stamp[:8] < since.replace("-", ""):
            continue
        if not (d / "complete_report.md").exists():
            continue
        if tk not in latest or stamp > latest[tk][0]:
            latest[tk] = (stamp, d)
    return {tk: v[1] for tk, v in latest.items()}


def _read(p: Path, limit: int | None = None) -> str:
    if not p.exists():
        return ""
    txt = p.read_text(encoding="utf-8", errors="replace").strip()
    if limit and len(txt) > limit:
        txt = txt[:limit] + " …[truncated]"
    return txt


def _field(text: str, name: str) -> str | None:
    m = re.search(rf"\*\*{re.escape(name)}\*\*:\s*(.+)", text)
    return m.group(1).strip() if m else None


def _clip(t: str | None, n: int = 220) -> str:
    t = re.sub(r"\s+", " ", (t or "")).strip().replace("|", "/")
    return t if len(t) <= n else t[: n - 1].rsplit(" ", 1)[0] + "…"


def _gist_debater(text: str) -> str:
    """Headline + final recommendation line of a bull/bear debater note."""
    if not text:
        return ""
    head = re.search(r"##\s*(.+)", text)
    rec = re.findall(r"\*\*Recommendation:?\*\*:?\s*(.+)|\*\*Recommendation:\s*(.+?)\*\*", text)
    rec_txt = ""
    if rec:
        last = rec[-1]
        rec_txt = (last[0] or last[1]).strip("* ")
    return _clip((head.group(1) if head else "") + (" | " + rec_txt if rec_txt else ""), 240)


def _gist_last_para(text: str) -> str:
    paras = [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip() and not p.strip().startswith("#")]
    return _clip(re.sub(r"^\w+ Analyst:\s*", "", paras[-1]) if paras else "", 200)


def parse_report(tk: str, d: Path, include_risk: bool, max_chars: int) -> dict:
    header = _read(d / "complete_report.md")[:1500]
    pm = _read(d / "5_portfolio" / "decision.md")
    trader = _read(d / "3_trading" / "trader.md")
    research = _read(d / "2_research" / "manager.md")
    if not pm:  # fall back to the PM section of the complete report
        full = _read(d / "complete_report.md")
        idx = full.find("## V. Portfolio Manager Decision")
        pm = full[idx:] if idx >= 0 else ""
    analysis_date = re.search(r"Analysis date:\s*(\S+)", header)
    generated = re.search(r"Generated:\s*(.+)", header)
    rating = _field(pm, "Rating") or (re.search(r"- Rating:\s*(.+)", header) or [None, None])[1]
    brief = load_research_brief(d, tk)
    if (d / "research_brief.json").exists() and brief is None:
        # A malformed/unsupported profile cannot be certified as either new
        # research-only output or safe legacy evidence.
        return {"ticker": tk, "report_dir": d.name, "analysis_date": None,
                "generated_utc": None, "pm_rating": "unknown report profile",
                "pm_price_target": None, "pm_time_horizon": None,
                "trader_action": None, "trader_position_sizing": None,
                "trader_stop_loss": None, "trader_entry": None,
                "source_status": "unknown", "research_brief": None,
                "legacy_evidence": None, "pm_decision": None,
                "research_manager": None, "gists": {}}
    if brief:
        return {
            "ticker": tk, "report_dir": d.name,
            "analysis_date": brief["analysis_date"], "generated_utc": brief["generated_utc"],
            "pm_rating": brief["outlook"], "pm_price_target": brief["valuation"].get("target_price"),
            "pm_target_range": brief["valuation"].get("target_range"),
            "pm_time_horizon": brief.get("thesis_horizon"), "trader_action": None,
            "trader_position_sizing": None, "trader_stop_loss": None, "trader_entry": None,
            "source_status": "research_only", "research_brief": brief,
            "legacy_evidence": None, "pm_decision": None, "research_manager": None,
            "gists": {"bull": "", "bear": "", "research_manager": None,
                      "risk_aggressive": "", "risk_conservative": "", "risk_neutral": ""},
        }
    out = {
        "ticker": tk,
        "report_dir": d.name,
        "analysis_date": analysis_date.group(1) if analysis_date else None,
        "generated_utc": generated.group(1).strip() if generated else None,
        "pm_rating": "legacy portfolio-aware rating excluded" if rating else None,
        "pm_price_target": _field(pm, "Price Target"),
        "pm_time_horizon": _field(pm, "Time Horizon"),
        "trader_action": _field(trader, "Action"),
        "trader_position_sizing": _field(trader, "Position Sizing"),
        "trader_stop_loss": _field(trader, "Stop Loss"),
        "trader_entry": _field(trader, "Entry Price"),
        "source_status": "legacy_portfolio_aware",
        "research_brief": None,
        "legacy_evidence": {name: _read(d / rel, max_chars // 4)
                            for name, rel in {
                                "market": "1_analysts/market.md",
                                "sentiment": "1_analysts/sentiment.md",
                                "news": "1_analysts/news.md",
                                "fundamentals": "1_analysts/fundamentals.md",
                                "bull": "2_research/bull.md",
                                "bear": "2_research/bear.md",
                            }.items()},
        # A legacy PM/Trader/Research Manager saw allocation context. Never
        # forward their recommendation or sizing narrative as current research.
        "pm_decision": None,
        "research_manager": None,
    }
    out["gists"] = {
        "bull": _gist_debater(_read(d / "2_research" / "bull.md")),
        "bear": _gist_debater(_read(d / "2_research" / "bear.md")),
        "research_manager": _field(research, "Recommendation"),
        **{f"risk_{k}": _gist_last_para(_read(d / "4_risk" / f"{k}.md"))
           for k in ("aggressive", "conservative", "neutral")},
    }
    if include_risk:
        out["risk_debate"] = {
            k: _read(d / "4_risk" / f"{k}.md", max_chars // 3)
            for k in ("aggressive", "conservative", "neutral")
        }
    return out


def _brief_text(value, limit: int) -> str:
    if not isinstance(value, str):
        raise ValueError("research brief text field is invalid")
    value = value.strip()
    if not value or len(value) > limit:
        raise ValueError("research brief text field is empty or too long")
    return value


def load_research_brief(report_dir: Path, ticker: str) -> dict | None:
    """Read only the explicitly versioned, account-blind instrument contract."""
    path = report_dir / "research_brief.json"
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or raw.get("schema_version") != 1 or raw.get("profile") != "research_only":
            return None
        forbidden = {"account", "account_id", "shares", "quantity", "position_sizing", "target_shares",
                     "portfolio", "holdings", "cash", "allocation", "order", "trade", "recommended_action"}
        def has_portfolio_fields(value):
            if isinstance(value, dict):
                return any(str(key).lower() in forbidden or has_portfolio_fields(item)
                           for key, item in value.items())
            if isinstance(value, list):
                return any(has_portfolio_fields(item) for item in value)
            return False
        if has_portfolio_fields(raw):
            return None
        if str(raw.get("ticker") or "").strip().upper() != ticker.upper():
            return None
        outlook = raw.get("outlook")
        if outlook not in {"attractive", "neutral", "avoid", "unclear"}:
            return None
        valuation = raw.get("valuation")
        if not isinstance(valuation, dict):
            return None
        target = valuation.get("target_price")
        if target is not None and (isinstance(target, bool) or not isinstance(target, (int, float))
                                   or not math.isfinite(target) or target <= 0):
            return None
        target_range = valuation.get("target_range")
        if target_range is not None:
            if not isinstance(target_range, dict):
                return None
            low, high = target_range.get("low"), target_range.get("high")
            if (any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0
                    for v in (low, high)) or low > high):
                return None
            target_range = {"low": low, "high": high}
        dates = raw.get("evidence_dates")
        if not isinstance(dates, list) or any(not isinstance(item, dict) for item in dates):
            return None
        catalysts, risks, unknowns, levels = (raw.get(k) for k in ("catalysts", "risks", "unknowns", "conditional_levels"))
        if any(not isinstance(value, list) or len(value) > 30 for value in (catalysts, risks, unknowns, levels)):
            return None
        if any(not isinstance(item, str) or len(item) > 2000 for group in (catalysts, risks, unknowns) for item in group):
            return None
        clean_levels = []
        for item in levels:
            if not isinstance(item, dict) or not isinstance(item.get("condition"), str) or not isinstance(item.get("meaning"), str):
                return None
            level = item.get("level")
            if level is not None and (isinstance(level, bool) or not isinstance(level, (int, float))
                                      or not math.isfinite(level) or level <= 0):
                return None
            clean_levels.append({"condition": item["condition"][:500], "level": level,
                                 "meaning": item["meaning"][:1000]})
        sentiment = raw.get("sentiment")
        if not isinstance(sentiment, dict) or not isinstance(sentiment.get("summary"), str):
            return None
        clean_dates = []
        for item in dates:
            if not isinstance(item.get("source"), str) or (item.get("as_of") is not None and not isinstance(item.get("as_of"), str)):
                return None
            clean_dates.append({"source": item["source"][:200], "as_of": item.get("as_of")})
        confidence = raw.get("confidence")
        if confidence not in {"high", "medium", "low"}:
            return None
        horizon = raw.get("thesis_horizon")
        if horizon is not None and (not isinstance(horizon, str) or len(horizon) > 500):
            return None
        return {
            "schema_version": 1, "profile": "research_only", "ticker": ticker.upper(),
            "analysis_date": _brief_text(raw.get("analysis_date"), 20),
            "generated_utc": _brief_text(raw.get("generated_utc"), 64),
            "outlook": outlook,
            "thesis": _brief_text(raw.get("thesis"), 8000),
            "counter_thesis": _brief_text(raw.get("counter_thesis"), 8000),
            "valuation": {"target_price": target, "target_range": target_range,
                          "method": str(valuation.get("method") or "")[:1000],
                          "assumptions": str(valuation.get("assumptions") or "")[:2000]},
            "thesis_horizon": horizon, "catalysts": catalysts, "risks": risks,
            "sentiment": {"summary": sentiment["summary"][:3000], "as_of": sentiment.get("as_of")},
            "conditional_levels": clean_levels, "confidence": confidence,
            "unknowns": unknowns, "evidence_dates": clean_dates,
        }
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
        return None


REPORT_FRESH_DAYS = 7


def source_freshness(report: dict | None, as_of: str, max_age_days: int = REPORT_FRESH_DAYS) -> dict:
    """Label a reused report by its source date; unknown dates fail closed as unknown."""
    if not report:
        return {"status": "missing", "source_date": None, "age_days": None}
    source_date = report.get("analysis_date")
    if not source_date and report.get("generated_utc"):
        try:
            source_date = datetime.fromisoformat(str(report["generated_utc"].replace("Z", "+00:00"))).date().isoformat()
        except (TypeError, ValueError):
            source_date = None
    if not source_date:
        match = re.search(r"_(\d{8})_\d{6}$", str(report.get("report_dir") or ""))
        if match:
            source_date = f"{match.group(1)[:4]}-{match.group(1)[4:6]}-{match.group(1)[6:8]}"
    try:
        age = (datetime.strptime(as_of, "%Y-%m-%d").date()
               - datetime.strptime(str(source_date), "%Y-%m-%d").date()).days
    except (TypeError, ValueError):
        return {"status": "unknown", "source_date": source_date, "age_days": None}
    if age < 0:
        status = "future"
    elif age == 0:
        status = "current"
    elif age <= max_age_days:
        status = "reused"
    else:
        status = "stale"
    return {"status": status, "source_date": source_date, "age_days": age}


def load_scout_report(scout_dir: Path, as_of: str, max_age_days: int = REPORT_FRESH_DAYS) -> dict:
    """Load the latest dated scout report no later than the portfolio decision date."""
    candidates = []
    if scout_dir.is_dir():
        for folder in scout_dir.iterdir():
            if folder.is_dir() and re.fullmatch(r"\d{4}-\d{2}-\d{2}", folder.name) and folder.name <= as_of:
                report_path = folder / "report.json"
                if report_path.is_file():
                    candidates.append((folder.name, report_path))
    if not candidates:
        return {"status": "missing", "date": None, "age_days": None, "report": None}
    day, path = max(candidates, key=lambda row: row[0])
    try:
        report = load_json(path, {})
    except (OSError, json.JSONDecodeError) as exc:
        return {"status": "unavailable", "date": day, "age_days": None,
                "error": f"Could not read scout report: {exc}", "report": None}
    if not isinstance(report, dict):
        return {"status": "unavailable", "date": day, "age_days": None,
                "error": "Theme scout report root must be a JSON object", "report": None}
    freshness = source_freshness({"analysis_date": day}, as_of, max_age_days)
    selected = {key: report.get(key) for key in (
        "headline", "macro", "headlines", "relative_strength", "themes", "ranking",
        "screen", "discovery_pool", "changes", "sectors", "ranking_errors", "ranking_status",
        "ranking_count", "ranking_expected_count", "ranking_missing_tickers", "ranking_warnings",
        "model_skipped")
        if report.get(key) is not None}
    # The full scout ranking preserves all holdings and makes partial coverage
    # counts meaningful to downstream portfolio analysis.
    for key, limit in (("headlines", 20), ("screen", 30),
                       ("discovery_pool", 30), ("changes", 40)):
        if isinstance(selected.get(key), list):
            selected[key] = selected[key][:limit]
    return {**freshness, "date": day, "generated_utc": report.get("generated_utc"), "report": selected}


# --------------------------------------------------------------------------- market data
def _addons_root() -> Path:
    root = Path(__file__).resolve().parents[1]
    if not (root / "macro_panel.py").is_file():
        root = Path("/home/appuser/addons")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def _period_days(period: str) -> int:
    """Calendar days for a yfinance period such as 2y or 14mo, with a few spare days."""
    m = re.fullmatch(r"(\d+)(y|mo|d)", str(period).strip())
    if not m:
        return 740
    n, unit = int(m.group(1)), m.group(2)
    return n * 365 + 10 if unit == "y" else (n * 31 + 5 if unit == "mo" else n)


def fetch_prices(tickers: list[str], period: str = "2y", as_of: str | None = None) -> pd.DataFrame:
    import yfinance as yf

    syms = sorted(set(tickers + [BENCH]))
    for attempt in range(3):
        try:
            if as_of:
                _addons_root()
                import macro_panel
                # Window ends at the decision date. period= would end at the wall clock.
                start, end = macro_panel.history_window(as_of, _period_days(period))
                df = yf.download(syms, start=start, end=end, interval="1d", auto_adjust=True,
                                 progress=False, group_by="column", threads=True)
            else:
                df = yf.download(syms, period=period, interval="1d", auto_adjust=True,
                                 progress=False, group_by="column", threads=True)
            close = df["Close"] if isinstance(df.columns, pd.MultiIndex) else df[["Close"]]
            if isinstance(close, pd.Series):
                close = close.to_frame(syms[0])
            close = close.dropna(how="all")
            if not close.empty:
                if as_of:
                    _addons_root()
                    import macro_panel
                    close = macro_panel.clip_frame(close, as_of)
                return close
        except Exception as e:  # noqa: BLE001
            log(f"yfinance download failed (attempt {attempt + 1}): {e}")
        time.sleep(3)
    raise RuntimeError("Could not download price history from yfinance")


def fetch_prices_with_regime(tickers: list[str], as_of: str | None = None) -> pd.DataFrame:
    """Holdings plus the regime tape. A bad index symbol must not sink the book download."""
    try:
        return fetch_prices(list(tickers) + REGIME_SYMBOLS, as_of=as_of)
    except RuntimeError:
        log("price download failed with regime symbols; retrying holdings only")
        return fetch_prices(list(tickers), as_of=as_of)


def _positive_price(value) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        px = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return px if math.isfinite(px) and px > 0 else None


def live_quotes(tickers: list[str], close: pd.DataFrame, as_of: str | None = None) -> dict:
    """Best-effort latest price; falls back to last daily close.

    A decision date before today uses the clipped close. Yahoo fast_info is live
    and has no vintage, so it is labeled when it is used.
    """
    historical = bool(as_of) and as_of < date.today().isoformat()
    out = {}
    for tk in tickers:
        px, src, timing = None, None, "as_of" if historical else None
        if not historical:
            try:
                import yfinance as yf
                fi = yf.Ticker(tk).fast_info
                px = _positive_price(fi.get("last_price"))
                if px is not None:
                    src = "yfinance fast_info last_price"
                    timing = "live"
            except Exception:  # noqa: BLE001
                px = None
        if px is None and tk in close:
            s = close[tk].dropna()
            if len(s):
                close_px = _positive_price(s.iloc[-1])
                if close_px is not None:
                    px, src = close_px, f"last close {s.index[-1].date()}"
                    timing = "as_of"
        out[tk] = {"price": px, "source": src, "as_of": as_of, "timing": timing or "as_of"}
    return out


def ticker_meta(tickers: list[str]) -> dict:
    import yfinance as yf

    meta = {}
    for tk in tickers:
        try:
            i = yf.Ticker(tk).info
            meta[tk] = {"name": i.get("longName") or i.get("shortName"), "type": i.get("quoteType"),
                        "sector": i.get("sector"), "industry": i.get("industry"),
                        "timing": "live", "live_fields": ["name", "type", "sector", "industry"]}
        except Exception:  # noqa: BLE001
            meta[tk] = {"name": None, "type": None, "sector": None, "industry": None, "timing": "live"}
    return meta


def fred_snapshot(as_of: str) -> dict:
    """Vintage-pinned FRED values from the shared macro panel."""
    _addons_root()
    import macro_panel
    return macro_panel.fred_snapshot(as_of)


# --------------------------------------------------------------------------- analytics
def theme_of(tk: str, themes: dict) -> str:
    for th, members in themes.get("themes", {}).items():
        if tk in members:
            return th
    return "other"


def bucket_of(theme: str, themes: dict) -> str:
    for b, ths in themes.get("buckets", {}).items():
        if theme in ths:
            return b
    return "other"


def correlation_clusters(corr: pd.DataFrame, threshold: float) -> list[dict]:
    names = list(corr.columns)
    parent = {n: n for n in names}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if corr.loc[a, b] >= threshold:
                parent[find(a)] = find(b)
    groups: dict[str, list[str]] = {}
    for n in names:
        groups.setdefault(find(n), []).append(n)
    out = []
    for g in groups.values():
        if len(g) < 2:
            continue
        sub = corr.loc[g, g].values
        avg = (sub.sum() - len(g)) / (len(g) * (len(g) - 1))
        out.append({"tickers": sorted(g), "avg_pairwise_corr": round(float(avg), 2)})
    return sorted(out, key=lambda x: -len(x["tickers"]))


def load_watchlist(path: Path, held: list[str]) -> list[dict]:
    """Accepts a list of tickers / dicts, or {"candidates"|"watchlist"|"tickers": [...]}."""
    raw = load_json(path, [])
    if isinstance(raw, dict):
        raw = next((raw.get(key) for key in ("items", "candidates", "watchlist", "tickers")
                    if isinstance(raw.get(key), list)), [])
    out, seen = [], set()
    for item in raw or []:
        if isinstance(item, str):
            item = {"ticker": item}
        if not isinstance(item, dict) or not item.get("ticker"):
            continue
        tk = str(item["ticker"]).strip().upper()
        if tk in held or tk in seen:
            continue
        seen.add(tk)
        out.append({"ticker": tk, "sector": item.get("sector"), "type": item.get("type"),
                    "theme": item.get("theme"), "note": item.get("note")})
    return out


def _beta(a: pd.Series, b: pd.Series) -> float | None:
    j = pd.concat([a, b], axis=1, join="inner").dropna()
    if len(j) < 30:
        return None
    return float(np.cov(j.iloc[:, 0], j.iloc[:, 1])[0, 1] / j.iloc[:, 1].var())


def _trend_stats(p: pd.Series) -> dict:
    p = p.dropna()
    n = len(p)
    if n < 2:
        return {"history_bars": int(n)}
    last = float(p.iloc[-1])
    out: dict = {"history_bars": int(n),
                 "ret_1d_pct": round((last / float(p.iloc[-2]) - 1) * 100, 2)}
    if n >= 6:
        out["ret_5d_pct"] = round((last / float(p.iloc[-6]) - 1) * 100, 2)
    if n < 6:
        return out
    y = p.tail(TRADING_DAYS + 1)
    out["ret_1m_pct"] = round((last / float(y.iloc[max(-22, -len(y))]) - 1) * 100, 1)
    out["ret_3m_pct"] = round((last / float(y.iloc[max(-64, -len(y))]) - 1) * 100, 1)
    out["from_52w_high_pct"] = round((last / float(y.max()) - 1) * 100, 1)
    if n >= TRADING_DAYS:
        out["ret_1y_pct"] = round((last / float(y.iloc[0]) - 1) * 100, 1)
        dd = y / y.cummax() - 1
        out["max_drawdown_1y_pct"] = round(float(dd.min() * 100), 1)
    if n >= 50:
        sma50 = float(p.tail(50).mean())
        out["sma50"] = round(sma50, 2)
        out["vs_sma50_pct"] = round((last / sma50 - 1) * 100, 1)
    if n >= 200:
        sma200 = float(p.tail(200).mean())
        out["sma200"] = round(sma200, 2)
        out["vs_sma200_pct"] = round((last / sma200 - 1) * 100, 1)
    return out


def _atr_stop(p: pd.Series) -> float | None:
    """Downside level from a close-to-close ATR proxy. High/low are not in the close frame."""
    p = p.dropna()
    if len(p) < 15:
        return None
    atr = float(p.diff().abs().tail(14).mean())
    px = float(p.iloc[-1])
    low20 = float(p.tail(20).min())
    dist = max(2.5 * atr, px - low20)
    if not math.isfinite(dist) or dist <= 0:
        return None
    return round(px - dist, 2)


def _earnings_info(tk: str, today: date) -> dict:
    import yfinance as yf
    fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    try:
        frame = yf.Ticker(tk).get_earnings_dates(limit=12)
        index = getattr(frame, "index", None)
        if frame is None or index is None or len(index) == 0:
            return {}
        events = []
        for position, idx in enumerate(index):
            event_dt = idx.to_pydatetime() if hasattr(idx, "to_pydatetime") else idx
            if isinstance(event_dt, date) and not isinstance(event_dt, datetime):
                event_date = event_dt
                event_dt = None
            elif isinstance(event_dt, datetime):
                event_date = event_dt.date()
            else:
                continue
            row = frame.iloc[position] if hasattr(frame, "iloc") else {}
            def number(*names):
                for name in names:
                    try:
                        value = float(row[name])
                    except (KeyError, TypeError, ValueError):
                        continue
                    if math.isfinite(value):
                        return value
                return None
            events.append({"date": event_date, "datetime": event_dt,
                           "reported_eps": number("Reported EPS", "Reported EPS (USD)"),
                           "estimated_eps": number("EPS Estimate", "EPS Estimate (USD)"),
                           "surprise_percent": number("Surprise(%)", "Surprise (%)")})
        if not events:
            return {}
        now_utc = datetime.now(timezone.utc)
        def event_key(event):
            event_dt = event.get("datetime")
            if isinstance(event_dt, datetime) and event_dt.tzinfo is not None and event_dt.utcoffset() is not None:
                return event_dt.astimezone(timezone.utc).timestamp()
            return datetime.combine(event["date"], datetime.min.time(), tzinfo=timezone.utc).timestamp()
        def is_future(event):
            event_dt = event.get("datetime")
            if isinstance(event_dt, datetime) and event_dt.tzinfo is not None and event_dt.utcoffset() is not None:
                # Live provider timestamps are classified by their actual instant,
                # independent of a report's historical analysis-date anchor.
                return event_dt.astimezone(timezone.utc) > now_utc
            # Date-only or naive values have no exact instant. Group them against
            # the current calendar, never a possibly historical report anchor.
            # Today's entry remains on the upcoming side because its time is unknown.
            return event["date"] >= now_utc.date()
        future = sorted((e for e in events if is_future(e)), key=event_key)
        past = [e for e in events if not is_future(e)]
        latest_past = max(past, key=event_key) if past else None
        next_event = future[0] if future else None
        def event_timestamp(event):
            value = event.get("datetime")
            if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
                return None
            return value.isoformat()
        def event_details(event):
            if event is None:
                return None
            return {"date": event["date"].isoformat(), "datetime": event_timestamp(event),
                    "reported_eps": event["reported_eps"], "estimated_eps": event["estimated_eps"],
                    "surprise_percent": event["surprise_percent"]}
        result = {"timing": "live", "as_of": today.isoformat(), "fetched_at": fetched_at,
                  "last": latest_past["date"].isoformat() if latest_past else None,
                  "last_datetime": event_timestamp(latest_past) if latest_past else None,
                  "date": next_event["date"].isoformat() if next_event else None,
                  "next_datetime": event_timestamp(next_event) if next_event else None,
                  "last_event": event_details(latest_past), "next_event": event_details(next_event),
                  "calendar_days": (next_event["date"] - now_utc.date()).days if next_event else None,
                  "reported_eps": latest_past["reported_eps"] if latest_past else None,
                  "estimated_eps": next_event["estimated_eps"] if next_event else None,
                  "surprise_percent": latest_past["surprise_percent"] if latest_past else None,
                  "live_fields": ["last", "date", "calendar_days", "reported_eps", "estimated_eps", "surprise_percent"]}
        if not future:
            result["date"] = None
            result["next_datetime"] = None
            result["calendar_days"] = None
        return result
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)[:160], "timing": "live", "as_of": today.isoformat(), "fetched_at": fetched_at}


def speaking_order(rnd: int, anchor: str) -> tuple[str, ...]:
    """Rotate who opens, so a one-round debate does not always end on neutral.

    The seat advances once per round and once per calendar day of the decision date.
    """
    roles = ("aggressive", "conservative", "neutral")
    try:
        ordinal = datetime.strptime(anchor, "%Y-%m-%d").date().toordinal()
    except ValueError:
        ordinal = date.today().toordinal()
    start = (ordinal + rnd - 1) % len(roles)
    return roles[start:] + roles[:start]


def resolve_ai_sleeve(targets: dict | None) -> dict:
    """Merge targets.json ai_sleeve over the defaults. Listed tickers win over themes."""
    raw = {}
    if isinstance(targets, dict) and isinstance(targets.get("ai_sleeve"), dict):
        raw = targets["ai_sleeve"]
    theme = {str(k): float(v) for k, v in DEFAULT_AI_SLEEVE["theme_weight"].items()}
    tick = {str(k).upper(): float(v) for k, v in DEFAULT_AI_SLEEVE["ticker_weight"].items()}
    for k, v in (raw.get("theme_weight") or {}).items():
        theme[str(k)] = float(v)
    for k, v in (raw.get("ticker_weight") or {}).items():
        tick[str(k).strip().upper()] = float(v)
    out = {"theme_weight": theme, "ticker_weight": tick}
    if raw.get("as_of"):
        out["as_of"] = str(raw["as_of"])
    return out


def is_etf_instrument(ticker: str, info: dict | None = None) -> bool:
    """True for an identified ETF; unknown quote types are not inferred as ETFs."""
    kind = str((info or {}).get("type") or "").strip().lower()
    if kind == "etf":
        return True
    return str(ticker or "").strip().upper() in KNOWN_ETFS


def trading_sleeve(ticker: str, info: dict | None = None) -> str:
    """Analysis grouping by instrument, not an owner-approved investment role."""
    if str(ticker or "").strip().upper() in {"", "CASH"}:
        return "swing"
    if is_etf_instrument(ticker, info):
        return "core_etf"
    kind = str((info or {}).get("type") or "").strip().lower()
    if kind in {"equity", "stock"}:
        return "swing"
    return "unclassified"


def _sleeve_book(rows: list[dict], cash: float, total: float) -> dict:
    """Unrealized P&L and weight by sleeve. Cash sits in the swing sleeve and has no P&L."""
    out = {
        "core_etf": {"weight_pct": 0.0, "market_value": 0.0, "cost_basis": 0.0, "unrealized_pnl": 0.0},
        "swing": {"weight_pct": 0.0, "market_value": 0.0, "cost_basis": 0.0, "unrealized_pnl": 0.0},
        "unclassified": {"weight_pct": 0.0, "market_value": 0.0, "cost_basis": 0.0, "unrealized_pnl": 0.0},
    }
    values_known = all(r.get("market_value") is not None for r in rows)
    costs_known = all(r.get("cost_basis") is not None for r in rows)
    for r in rows:
        bucket = out[r.get("sleeve") if r.get("sleeve") in out else "unclassified"]
        bucket["weight_pct"] += r.get("weight_pct") or 0
        if r.get("market_value") is not None:
            bucket["market_value"] += r["market_value"]
        if r.get("cost_basis") is not None:
            bucket["cost_basis"] += r["cost_basis"]
        if r.get("unrealized_pnl") is not None:
            bucket["unrealized_pnl"] += r["unrealized_pnl"]
    if cash is not None:
        out["swing"]["market_value"] += cash
        out["swing"]["cost_basis"] += cash
    if total is not None and total:
        out["swing"]["weight_pct"] += cash / total * 100
    for bucket in out.values():
        bucket["weight_pct"] = round(bucket["weight_pct"], 1)
        for key in ("market_value", "cost_basis", "unrealized_pnl"):
            bucket[key] = round(bucket[key], 2)
    if not values_known:
        for bucket in out.values():
            bucket["weight_pct"] = None
            bucket["market_value"] = None
    elif cash is None:
        for bucket in out.values():
            bucket["weight_pct"] = None
    if not costs_known:
        for bucket in out.values():
            bucket["cost_basis"] = None
            bucket["unrealized_pnl"] = None
    return out


def sleeve_fraction(ticker: str, theme: str | None, sleeve: dict | None) -> float:
    """Share of this position's weight that counts in the AI look-through."""
    table = sleeve or DEFAULT_AI_SLEEVE
    tick = table.get("ticker_weight") or {}
    if ticker in tick:
        return float(tick[ticker])
    themes = table.get("theme_weight") or {}
    if theme and theme in themes:
        return float(themes[theme])
    return 0.0


def sleeve_label(sleeve: dict | None) -> str:
    table = sleeve or DEFAULT_AI_SLEEVE
    bits = []
    for name, weight in (table.get("theme_weight") or {}).items():
        bits.append(name if float(weight) == 1 else f"{name} {float(weight):.0%}")
    for ticker, weight in (table.get("ticker_weight") or {}).items():
        if float(weight) == 0:
            continue
        bits.append(f"{ticker} {float(weight):.0%}")
    excluded = [ticker for ticker, weight in (table.get("ticker_weight") or {}).items() if float(weight) == 0]
    text = " + ".join(bits)
    if excluded:
        text += " (excluded: " + ", ".join(excluded) + ")"
    return text


def _policy_with_sleeve(targets: dict | None) -> dict:
    sleeve = resolve_ai_sleeve(targets)
    policy = {**RISK_POLICY, "ai_sleeve": sleeve}
    spy = float((sleeve.get("ticker_weight") or {}).get(BENCH, 0.33))
    policy["spy_tech_share"] = spy
    policy["ai_megacap"] = sorted(
        ticker for ticker, weight in (sleeve.get("ticker_weight") or {}).items()
        if ticker != BENCH and float(weight) > 0)
    return policy


def opus_on_other_seat(model: str, seat: str) -> bool:
    return "opus" in (model or "").lower() and "conservative" not in (seat or "").lower()


def _without_opus(model: str, allow_opus: bool, seat: str) -> str:
    """Opus on a non-conservative seat is a warning, not a substitution."""
    if not opus_on_other_seat(model, seat) or allow_opus:
        return model
    log(f"warning: {seat} uses {model}. Opus on this seat is allowed and is not blocked.")
    return model


def _load_agent_config():
    root = Path(__file__).resolve().parents[1]
    if not (root / "agent_config.py").is_file():
        root = Path("/home/appuser/addons")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import agent_config
    return agent_config


def agent_plan_from_config() -> dict:
    """Models, efforts, and system prompts the next fund-manager run will use."""
    ac = _load_agent_config()
    specs = (
        ("fm_manager", DEFAULT_MODEL, "high", 24000, FM_SYSTEM),
        ("fm_aggressive", DEFAULT_MODEL, "medium", 12000, ANALYST_ROLES["aggressive"]),
        ("fm_conservative", CONSERVATIVE_MODEL, "medium", 12000, ANALYST_ROLES["conservative"]),
        ("fm_neutral", QUICK_MODEL, "medium", 12000, ANALYST_ROLES["neutral"]),
    )
    plan = {}
    for seat_id, builtin_model, builtin_effort, builtin_tokens, builtin_system in specs:
        seat = ac.resolved_seat(seat_id)
        plan[seat_id] = {
            "model": seat.get("model") or builtin_model,
            "effort": seat.get("effort"),
            "max_tokens": seat.get("max_tokens") or builtin_tokens,
            "temperature": seat.get("temperature"),
            "system": seat.get("system") or builtin_system,
        }
    _separate_neutral(plan)
    return plan


def _separate_neutral(plan: dict) -> None:
    if plan["fm_neutral"]["model"] != plan["fm_manager"]["model"]:
        return
    alt = QUICK_MODEL if plan["fm_manager"]["model"] != QUICK_MODEL else DEFAULT_MODEL
    if alt == plan["fm_manager"]["model"]:
        alt = QUICK_MODEL
    log(f"neutral model {plan['fm_neutral']['model']} matches the fund manager; using {alt} instead")
    plan["fm_neutral"]["model"] = alt


def _apply_cli_overrides(plan: dict, args) -> dict:
    mapping = {
        "fm_manager": ("model", "reasoning_effort", "max_tokens"),
        "fm_aggressive": ("aggressive_model", "analyst_effort", "analyst_max_tokens"),
        "fm_conservative": ("conservative_model", "analyst_effort", "analyst_max_tokens"),
        "fm_neutral": ("neutral_model", "analyst_effort", "analyst_max_tokens"),
    }
    labels = {"fm_manager": "fund manager", "fm_aggressive": "aggressive",
              "fm_conservative": "conservative", "fm_neutral": "neutral"}
    for seat_id, (model_attr, effort_attr, tokens_attr) in mapping.items():
        spec = plan[seat_id]
        cli_model = getattr(args, model_attr)
        if cli_model:
            spec["model"] = cli_model
        cli_effort = getattr(args, effort_attr)
        if cli_effort:
            spec["effort"] = None if cli_effort == "none" else cli_effort
        cli_tokens = getattr(args, tokens_attr)
        if cli_tokens:
            spec["max_tokens"] = int(cli_tokens)
        spec["model"] = _without_opus(spec["model"], args.allow_opus, labels[seat_id])
    _separate_neutral(plan)
    return plan


def build_stats(book: dict, close: pd.DataFrame, quotes: dict, themes: dict, targets: dict | None,
                meta: dict, corr_threshold: float, watchlist: list[dict], reports: dict,
                macro: dict | None, cash_policy: dict, as_of: str | None = None) -> dict:
    positions = book["positions"]
    cash_raw = book.get("cash", 0 if "accounts" not in book else None)
    cash = float(cash_raw) if isinstance(cash_raw, (int, float)) and not isinstance(cash_raw, bool) and math.isfinite(cash_raw) else None
    data_checks = []
    tickers = [p["ticker"] for p in positions]
    anchor = datetime.strptime(as_of, "%Y-%m-%d").date() if as_of else date.today()

    rows = []
    for p in positions:
        tk, qty = p["ticker"], float(p["quantity"])
        avg_raw = p.get("average_price")
        avg = float(avg_raw) if isinstance(avg_raw, (int, float)) and not isinstance(avg_raw, bool) and math.isfinite(avg_raw) else None
        report_age = source_freshness(reports.get(tk), anchor.isoformat())
        px = _positive_price(quotes.get(tk, {}).get("price"))
        mv = qty * px if isinstance(px, (int, float)) and not isinstance(px, bool) and math.isfinite(px) and px > 0 else None
        th = theme_of(tk, themes)
        rows.append({"ticker": tk, "quantity": qty, "avg_cost": avg, "price": px,
                     "price_source": quotes.get(tk, {}).get("source"),
                     "market_value": mv, "cost_basis": qty * avg if avg is not None else None,
                     "unrealized_pnl": (mv - qty * avg) if mv is not None and avg is not None else None,
                     "unrealized_pnl_pct": ((px / avg - 1) * 100) if px and avg else None,
                     "theme": th,
                     "bucket": bucket_of(th, themes),
                     "agent_report_status": report_age["status"],
                     "agent_report_date": report_age["source_date"],
                     "agent_report_age_days": report_age["age_days"],
                     **(meta.get(tk) or {})})
    priced_holdings = all(r["market_value"] is not None for r in rows)
    invested = sum(r["market_value"] for r in rows) if priced_holdings else None
    total = invested + cash if invested is not None and cash is not None else None
    whole_book_available = total is not None
    if cash is None:
        data_checks.append("USD cash is unknown for at least one account; cash-inclusive equity and whole-book risk/exposure are unavailable")
    if not priced_holdings:
        data_checks.append("At least one nonzero holding has no current quote; cash-inclusive equity and whole-book risk/exposure are unavailable")
    for r in rows:
        r["weight_pct"] = r["market_value"] / total * 100 if whole_book_available and total else None
        r["sleeve"] = trading_sleeve(r["ticker"], r)

    rets_all = close.pct_change(fill_method=None).iloc[1:]
    win1 = rets_all.tail(TRADING_DAYS)          # 1y
    win2 = rets_all.tail(2 * TRADING_DAYS)      # 2y
    bench1 = win1[BENCH] if BENCH in win1 else None
    bench2 = win2[BENCH] if BENCH in win2 else None

    report_sources = {}
    expected_reports = [str(ticker) for ticker in tickers] + [row["ticker"] for row in watchlist]
    for ticker in dict.fromkeys(expected_reports):
        report = reports.get(ticker) or {}
        freshness = source_freshness(reports.get(ticker), anchor.isoformat())
        report_sources[ticker] = {**freshness, "report_dir": report.get("report_dir"),
                                  "source_profile": report.get("source_status", "missing"),
                                  "analysis_date": report.get("analysis_date")}
        if freshness["status"] == "reused":
            data_checks.append(f"{ticker}: reusing ticker report from {freshness['source_date']} ({freshness['age_days']} days old)")
        elif freshness["status"] == "stale":
            data_checks.append(f"{ticker}: ticker report is stale ({freshness['source_date']}, {freshness['age_days']} days old)")
        elif freshness["status"] == "missing":
            data_checks.append(f"{ticker}: no ticker analysis report is available")
        elif freshness["status"] in {"unknown", "future"}:
            data_checks.append(f"{ticker}: ticker report date is {freshness['status']} ({freshness.get('source_date')})")
    per = {}
    for tk in dict.fromkeys(tickers + [BENCH]):
        if tk not in win1:
            data_checks.append(f"{tk}: no price history from yfinance")
            continue
        s1 = win1[tk].dropna()
        # obs_1y is the 1y estimation sample (vol, beta). Total history is history_bars.
        ent = {"ann_vol_pct": round(float(s1.std() * math.sqrt(TRADING_DAYS) * 100), 1), "obs_1y": int(len(s1))}
        if bench1 is not None:
            s2 = win2[tk].dropna()
            b1 = _beta(s1, bench1)
            # A short history makes the 2y window the same sample as the 1y window. Do not copy it.
            b2 = _beta(s2, bench2) if len(s2) >= len(s1) + 40 else None
            ent["beta_1y"] = round(b1, 2) if b1 is not None else None
            ent["beta_2y"] = round(b2, 2) if b2 is not None else None
            ent["corr_spy_1y"] = round(float(win1[tk].corr(bench1)), 2)
            ent["corr_spy_2y"] = round(float(win2[tk].corr(bench2)), 2)
            # stress uses the more conservative (higher) of 1y / 2y beta
            ent["beta_spy"] = ent["beta_1y"]
            ent["stress_beta"] = round(max(x for x in (b1, b2, 0.0) if x is not None), 2)
            if b1 is not None and b2 is not None and abs(b1 - b2) >= 0.3:
                ent["beta_unstable"] = True
                data_checks.append(f"{tk}: 1y beta {b1:.2f} vs 2y beta {b2:.2f} - unstable; stress uses {ent['stress_beta']}")
        ent.update(_trend_stats(close[tk]))
        if tk in close:
            ent["atr_stop"] = _atr_stop(close[tk])
        per[tk] = ent
    for r in rows:
        r.update(per.get(r["ticker"], {}))
        kind = (r.get("type") or "").lower()
        if kind != "etf" and r["ticker"] != BENCH:
            earn = _earnings_info(r["ticker"], anchor)
            if earn:
                r["earnings"] = earn
                if earn.get("calendar_days") is not None and earn["calendar_days"] <= RISK_POLICY["earnings_warn_days"]:
                    data_checks.append(
                        f"{r['ticker']}: earnings {earn.get('date')} in {earn['calendar_days']} calendar days")
                elif earn.get("error"):
                    data_checks.append(f"{r['ticker']}: earnings calendar unavailable ({earn['error']})")

    # Cash-inclusive risk requires known cash and a current quote for every
    # nonzero holding. Never scale a partial holdings sum as though it were NAV.
    if whole_book_available and total and total > 0:
        w = pd.Series({r["ticker"]: r["market_value"] / total for r in rows})
        w = w[[t for t in w.index if t in win1.columns]]
        sub = win1[w.index].fillna(0.0)
        port_ret = pd.Series(sub.values @ w.values, index=sub.index)
        cov = sub.cov() * TRADING_DAYS
        port_vol = float(math.sqrt(max(w.values @ cov.values @ w.values, 0)))
        contrib = (w * (cov.values @ w.values)) / (port_vol ** 2) if port_vol else w * 0
        port_beta1 = _beta(port_ret, bench1) if bench1 is not None else None
        sub2 = win2[w.index].fillna(0.0)
        port_ret2 = pd.Series(sub2.values @ w.values, index=sub2.index)
        port_beta2 = _beta(port_ret2, bench2) if bench2 is not None else None
        nav = (1 + port_ret).cumprod()
        port_mdd = float((nav / nav.cummax() - 1).min())
        var95_1d = float(-np.percentile(port_ret, 5)) * total
        stress = {}
        for shock in (-0.05, -0.10, -0.20):
            loss = sum(r["market_value"] * (r.get("stress_beta") if r.get("stress_beta") is not None else 1.0) * shock
                       for r in rows)
            stress[f"SPY_{int(shock * 100)}pct_beta_scaled"] = {"pnl_usd": round(loss, 0),
                                                                "pnl_pct_of_account": round(loss / total * 100, 1)}
    else:
        w = pd.Series(dtype=float)
        sub = win1.iloc[:, 0:0]
        port_ret = pd.Series(index=win1.index, dtype=float)
        port_vol = port_beta1 = port_beta2 = port_mdd = var95_1d = None
        contrib = pd.Series(dtype=float)
        stress = {}
    if whole_book_available and total and total > 0 and bench1 is not None:
        spy5 = (1 + bench1).rolling(5).apply(np.prod, raw=True) - 1
        loc = win1.index.get_loc(spy5.idxmin())
        span = win1.iloc[max(loc - 4, 0): loc + 1]
        replay = sum((r["market_value"] or 0) * (float((1 + span[r["ticker"]].fillna(0)).prod()) - 1)
                     for r in rows if r["ticker"] in span)
        stress["replay_worst_spy_5d_window"] = {
            "window": f"{span.index[0].date()} to {span.index[-1].date()}",
            "spy_move_pct": round(float(spy5.min()) * 100, 1),
            "pnl_usd": round(replay, 0), "pnl_pct_of_account": round(replay / total * 100, 1)}

    wts = np.array([(r["market_value"] / invested if invested else 0) for r in rows])
    inv_w = wts / wts.sum() if wts.sum() else wts
    hhi = float((inv_w ** 2).sum()) if priced_holdings else None
    by_theme, by_bucket = {}, {}
    for r in rows:
        if r["market_value"] is not None and invested:
            invested_weight = r["market_value"] / invested * 100
            by_theme[r["theme"]] = by_theme.get(r["theme"], 0) + invested_weight
            by_bucket[r["bucket"]] = by_bucket.get(r["bucket"], 0) + invested_weight
    top3 = sorted((r for r in rows if r["market_value"] is not None),
                  key=lambda r: -(r["market_value"] / invested if invested else 0))[:3]
    corr = win1[[t for t in tickers if t in win1]].corr().round(2)

    drift = None
    tw = approved_target_weights(targets)
    if tw:
        drift = []
        for r in rows:
            t = tw.get(r["ticker"])
            if t is None or not r["price"]:
                continue
            if not whole_book_available or r["weight_pct"] is None:
                continue
            drift.append({"ticker": r["ticker"], "current_pct": round(r["weight_pct"], 1), "target_pct": t,
                          "drift_pct": round(r["weight_pct"] - t, 1),
                          "shares_to_target": int(round((t / 100 * total - (r["market_value"] or 0)) / r["price"]))})
        guidance = cash_policy.get("portfolio_guidance") or {}
        cash_reference = guidance.get("cash_reference_pct", cash_policy["soft_default_pct"])
        if whole_book_available and total:
            drift.append({"ticker": "cash", "current_pct": round(cash / total * 100, 1),
                      "target_pct": f"dynamic guideline ({cash_reference}% reference; 0-100% allowed)",
                      "drift_pct": round(cash / total * 100 - cash_reference, 1)})

    # market regime
    regime = {}
    if BENCH in close:
        regime.update({f"spy_{k}": v for k, v in _trend_stats(close[BENCH]).items()})
        regime["spy_realized_vol_20d_pct"] = round(float(win1[BENCH].tail(20).std() * math.sqrt(TRADING_DAYS) * 100), 1)
        regime["spy_realized_vol_1y_pct"] = per.get(BENCH, {}).get("ann_vol_pct")
    above200 = [r["ticker"] for r in rows if r.get("vs_sma200_pct") is not None and r["vs_sma200_pct"] > 0]
    above50 = [r["ticker"] for r in rows if r.get("vs_sma50_pct") is not None and r["vs_sma50_pct"] > 0]
    regime["holdings_above_sma200"] = f"{len(above200)}/{len(rows)}"
    regime["holdings_above_sma50"] = f"{len(above50)}/{len(rows)}"
    for sym, label in (("QQQ", "qqq"), ("SMH", "smh"), ("IWM", "iwm")):
        if sym in close:
            st = _trend_stats(close[sym])
            regime[f"{label}_ret_1d_pct"] = st.get("ret_1d_pct")
            regime[f"{label}_ret_5d_pct"] = st.get("ret_5d_pct")
    if "^VIX" in close:
        vx = close["^VIX"].dropna()
        if len(vx):
            age = (anchor - vx.index[-1].date()).days
            regime["vix_yahoo"] = {"value": round(float(vx.iloc[-1]), 2), "date": str(vx.index[-1].date()),
                                   "as_of": anchor.isoformat(), "age_days": age, "source": "yfinance ^VIX",
                                   "timing": "as_of", "stale": age > 4}
            if age > 4:
                data_checks.append(f"^VIX is stale: {regime['vix_yahoo']['value']} on {regime['vix_yahoo']['date']} ({age} days)")
    if "^VIX3M" in close:
        v3 = close["^VIX3M"].dropna()
        if len(v3):
            age = (anchor - v3.index[-1].date()).days
            regime["vix3m_yahoo"] = {"value": round(float(v3.iloc[-1]), 2), "date": str(v3.index[-1].date()),
                                     "as_of": anchor.isoformat(), "age_days": age, "source": "yfinance ^VIX3M",
                                     "timing": "as_of", "stale": age > 4}
    if macro:
        for k in ("vix", "10y_treasury", "2y_treasury", "10y_2y_spread", "fed_funds",
                  "core_cpi_index", "unemployment"):
            entry = macro.get(k)
            if isinstance(entry, dict) and "value" in entry:
                regime[k] = {"value": entry["value"], "date": entry.get("date"), "as_of": entry.get("as_of") or anchor.isoformat(),
                             "age_days": entry.get("age_days"), "stale": bool(entry.get("stale"))}
                if entry.get("yoy_pct") is not None:
                    regime[k]["yoy_pct"] = entry["yoy_pct"]
                if entry.get("stale"):
                    data_checks.append(
                        f"{k} is stale: {entry['value']} as of {entry.get('date')} "
                        f"({entry.get('age_days')} days before {anchor.isoformat()})")
    ratings = {}
    for tk, rep in reports.items():
        ratings.setdefault(str(rep.get("pm_rating")), []).append(tk)
    regime["agent_ratings"] = ratings

    # watchlist candidates
    cands = []
    top_risk = contrib.sort_values(ascending=False).index[0] if len(contrib) else None
    for c in watchlist:
        tk = c["ticker"]
        report_age = source_freshness(reports.get(tk), anchor.isoformat())
        ent = {**c, "sleeve": trading_sleeve(tk, c), "price": _positive_price(quotes.get(tk, {}).get("price")),
               "has_agent_report": tk in reports,
               "agent_report_status": report_age["status"],
               "agent_report_date": report_age["source_date"],
               "agent_report_age_days": report_age["age_days"],
               "agent_rating": reports.get(tk, {}).get("pm_rating") if tk in reports else None,
               **({k: v for k, v in (meta.get(tk) or {}).items() if k == "name"})}
        if tk not in win1 or win1[tk].dropna().empty:
            ent["error"] = "no price history"
            cands.append(ent)
            continue
        s = win1[tk]
        ent["ann_vol_pct"] = round(float(s.std() * math.sqrt(TRADING_DAYS) * 100), 1)
        if bench1 is not None:
            s2 = win2[tk].dropna()
            b1 = _beta(s.dropna(), bench1)
            b2 = _beta(s2, bench2) if len(s2) >= len(s.dropna()) + 40 else None
            ent["beta_1y"] = round(b1, 2) if b1 is not None else None
            ent["beta_2y"] = round(b2, 2) if b2 is not None else None
        ent["corr_to_book_1y"] = round(float(s.corr(port_ret)), 2) if whole_book_available else None
        holding_tickers = [r["ticker"] for r in rows
                           if r.get("market_value") is not None and r["ticker"] in win1.columns]
        holding_corr = win1[holding_tickers].corrwith(s).dropna() if holding_tickers else pd.Series(dtype=float)
        ent["avg_corr_to_holdings_1y"] = (
            round(float(holding_corr.mean()), 2)
            if not holding_corr.empty and math.isfinite(float(holding_corr.mean())) else None)
        ent.update(_trend_stats(close[tk]))
        if tk in close:
            ent["atr_stop"] = _atr_stop(close[tk])
        if (ent.get("type") or "").lower() != "etf":
            earn = _earnings_info(tk, anchor)
            if earn:
                ent["earnings"] = earn
                if earn.get("calendar_days") is not None and earn["calendar_days"] <= RISK_POLICY["earnings_warn_days"]:
                    data_checks.append(f"{tk}: earnings {earn.get('date')} in {earn['calendar_days']} calendar days")
        # diversification benefit: add 3% funded from cash, and swap 3% out of top risk contributor
        x = s.fillna(0.0)
        for label, w_new in (("add3pct_from_cash", w.copy()), (f"swap3pct_from_{top_risk}", w.copy())) if whole_book_available else ():
            if label.startswith("swap") and top_risk:
                w_new[top_risk] = max(w_new[top_risk] - 0.03, 0)
            mat = pd.concat([sub, x.rename(tk)], axis=1).fillna(0.0)
            ww = np.append(w_new.values, 0.03)
            vol_new = float(math.sqrt(max(ww @ (mat.cov().values * TRADING_DAYS) @ ww, 0)))
            ent[f"port_vol_change_pp_{label}"] = round((vol_new - port_vol) * 100, 2)
        cands.append(ent)

    return {
        "as_of_prices": str(close.index[-1].date()),
        "account": {"total_value": round(total, 2) if total is not None else None,
                    "invested": round(invested, 2) if invested is not None else None, "cash": cash,
                    "cash_pct": round(cash / total * 100, 1) if whole_book_available and total else None,
                    "unrealized_pnl": (round(sum(r["unrealized_pnl"] for r in rows), 2)
                                       if all(r["unrealized_pnl"] is not None for r in rows) else None),
                    "whole_book_available": whole_book_available},
        "accounts": [{**{k: v for k, v in account.items() if k != "positions"},
                      "positions": [{**position, "price": _positive_price(quotes.get(position.get("ticker"), {}).get("price"))}
                                    for position in account.get("positions", [])]}
                     for account in book.get("accounts", [])],
        "sleeves": _sleeve_book(rows, cash, total),
        "cash_policy": cash_policy,
        "positions": rows,
        "risk": {"portfolio_ann_vol_pct": round(port_vol * 100, 1) if port_vol is not None else None,
                 "portfolio_beta_spy_1y": round(port_beta1, 2) if port_beta1 is not None else None,
                 "portfolio_beta_spy_2y": round(port_beta2, 2) if port_beta2 is not None else None,
                 "spy_ann_vol_pct": per.get(BENCH, {}).get("ann_vol_pct"),
                 "max_drawdown_1y_current_weights_pct": round(port_mdd * 100, 1) if port_mdd is not None else None,
                 "var95_1d_usd": round(var95_1d, 0) if var95_1d is not None else None,
                 "risk_contribution_pct": {k: round(float(v) * 100, 1) for k, v in contrib.sort_values(ascending=False).items()}},
        "stress": stress,
        "concentration": {"basis": "invested holdings" if whole_book_available else ("priced holdings only" if priced_holdings else "unavailable"),
                          "hhi_invested": round(hhi, 3) if hhi is not None else None,
                          "effective_positions": round(1 / hhi, 1) if hhi else None,
                          "top3": [{"ticker": r["ticker"], "weight_pct": round(r["market_value"] / invested * 100, 1)
                                    if invested else None} for r in top3],
                          "by_theme_pct": {k: round(v, 1) for k, v in by_theme.items()},
                          "by_bucket_pct": {k: round(v, 1) for k, v in by_bucket.items()}},
        "regime": regime,
        "risk_policy": _policy_with_sleeve(targets),
        "report_sources": report_sources,
        "correlation_matrix": corr.to_dict(),
        "correlation_clusters": correlation_clusters(corr.drop(index=BENCH, columns=BENCH, errors="ignore"), corr_threshold),
        "correlation_threshold": corr_threshold,
        "target_drift": drift,
        "watchlist": cands,
        "watchlist_swap_source": top_risk,
        "data_checks": data_checks,
    }


# --------------------------------------------------------------------------- prompts & schemas
FM_SYSTEM = """You are the senior Fund Manager / CIO sitting on top of a TradingAgents desk.
Instrument reports are research evidence, not portfolio allocation decisions. New research-only briefs
are account-blind; legacy analyst and bull/bear evidence may be used but old trader sizing and legacy
portfolio-manager/research-manager advice must not be treated as current authority. You alone decide
whole-portfolio exposure, account-specific actions, quantities and review timing.

Rules:
1. Diagnose the portfolio from the quantitative stats (weights, P&L, vol, 1y/2y beta, risk contribution,
   correlation clusters, VaR, stress, concentration, drift) plus the market regime and macro snapshot.
2. For EVERY account holding decide keep / trim / exit / add. Identify the account for every trade and
   include every active watchlist candidate in candidate_coverage exactly once, including missing or stale evidence.
   Buys and trims use whole shares; a complete exit may include a fractional available remainder. Never
   sell more than held. No shorting, options or margin; use only the provided quote and account cash.
3. Weigh dated thesis and risk evidence against the full book and alternatives. Consider HOLD, a full
   adjustment, and staging when a material exposure change is proposed. The minimum buy is an economic
   floor, never a target order size. State target_shares, review_horizon, sizing_rationale, execution_intent,
   condition, and change_reason for each position decision. A target is a proposal, not a mandate.
   Reconsider relevant prior objections and explain changes without assuming earlier advice was filled.
4. Only `approved_targets_pct` contains owner-approved allocation targets; absent entries are not mandates.
   Cash is NOT fixed: choose a proposed target cash % each run. The approved cash reference is a guideline,
   not a minimum; 0% cash is allowed when justified. Consider
   the market regime (VIX, SPY vs SMA50/200, realized vol, drawdown), FRED macro,
   stress results, and the opportunity set (agent ratings, candidate quality). The cash reference is only a
   starting point. Justify the level and give concrete conditions to deploy or raise cash. Your trades must
   actually land near your stated cash target (within ~3 points) unless you explain staged deployment.
5. Consider swaps: whether freed cash is better used in watchlist candidates (stocks or sector ETFs) than
   kept or recycled into holdings. Use candidates' trend, vol, beta, correlation to the book and the
   diversification numbers (port_vol_change_pp_*). A candidate without an agent report can still be bought,
   but say its rating is missing and size it smaller / stage it; prefer diversified ETFs when evidence is thin.
6. Prioritise execution (risk reduction before adds). Give a numeric stop_or_reassess for every name you keep.
   If you omit one, code fills the supplied atr_stop and warns. atr_stop is a close-to-close ATR proxy, not a hard stop.
7. State what evidence would change your mind. Be concrete, numeric, honest about data gaps.
8. Concentration, single-name weights, volatility, history length, broad-index weight, and AI look-through
   are descriptive risk context, not inherited percentage targets or owner-imposed limits. Compare the
   actual exposures with the evidence, sector opportunities, and downside scenarios; explain material risks
   in context without trying to satisfy an arbitrary percentage. Sleeve membership and AI look-through remain
   analytical context: `theme_weight` applies to a theme and
   `ticker_weight` overrides it; unknown exposure is not automatically 100% AI. These metrics do not rank
   or exclude opportunities by themselves.
   Keep actual execution constraints: do not short, use options or margin, spend more cash than is
   available, sell more shares than held, or propose an unaffordable trade. Per-order fees and minimum
   entry/residual guidance are provided in the trade policy; account cash cannot be pooled.
   Flag earnings inside earnings_warn_days and assess gap/event risk. Explain whether to enter before the
   event, wait until after it, or reduce exposure, with the supporting evidence and proposed size; an
   upcoming earnings date is a risk factor, not an automatic ban on an otherwise supported opportunity.
   Regime values carry their dates;
   a stale flag means the print is older than one session (or one release for monthly series).
9. Core ETF and swing are analysis groupings by instrument type, not owner-approved investment roles.
   Unknown instruments are unclassified; do not infer stock, ETF, or role from missing quote type. An ETF
   (quote type etf, including SPY, QQQ, SMH, IWM, XLE, XLF,
   GLD, XLV, XLP, and any other ETF) is sleeve `core_etf`. Single stocks and cash are sleeve `swing`.
    Instrument sleeves do not determine investment role. When owner soft guidance is provided in context,
    use it as a guideline; otherwise do not invent allocation percentages. ETFs may have either proposed role.
    Set `investment_role` for every trade to `long_term`, `swing`, or `unassigned`.
    Choose reassessment or exit conditions from the proposed role and evidence, not from ETF/stock identity.
    A swing-role ETF can have swing entry and invalidation conditions; a long-term ETF can have a thesis-based
    reassessment condition. Do not invent tight price stops when evidence does not support them. State the
    assumption and explain unassigned roles. Each position and candidate already carries `sleeve`.
10. Check `decision_context`, `report_sources` and `scout_source` before relying on reused evidence. Ticker reports older than
    seven calendar days are marked stale; missing, undated, future-dated, and stale reports are evidence gaps.
    Treat scout rankings and ideas as dated research context, never as approved watchlist changes. Set
    candidate dispositions to selected, watch, pass, or insufficient_evidence; selected must correspond to
    a proposed account-scoped BUY, while watch/pass do not create trades. Use `decision_contract_version: 2`.
This is decision support, not financial advice."""

ANALYST_ROLES = {
    "aggressive": """You are the AGGRESSIVE portfolio risk analyst on the fund's risk committee. You champion
upside capture and challenge over-de-risking: excessive cash drag, selling quality winners into weakness,
trimming too much of strong trends, under-using the opportunity set. You still respect hard limits
(no margin/shorts) and must use the numbers.""",
    "conservative": """You are the CONSERVATIVE portfolio risk analyst on the fund's risk committee. Your priority
is capital preservation: tail and gap risk, correlation spikes in stress, concentration, beta, drawdown,
liquidity, earnings events, macro/rate risk, and data reliability. Push for more protection where the
numbers justify it, but don't argue for cash for its own sake.""",
    "neutral": """You are the NEUTRAL portfolio risk analyst on the fund's risk committee. Weigh the aggressive and
conservative arguments against the numbers, call out where either overreaches, and propose the balanced
adjustments that best improve risk-adjusted outcome.""",
}
ANALYST_TASK = """Critique the Fund Manager's DRAFT plan using the whole-portfolio stats (correlation clusters,
1y/2y beta, VaR, risk contribution, stress tests, concentration, target drift, regime, macro) and the
watchlist candidates. Debate the CASH level explicitly (give your own target cash %, justified against any
soft owner guidance). Core ETF and swing are analysis groupings by instrument type, not owner-approved roles.
Review investment roles and reassessment conditions from the proposed role and evidence, regardless of
instrument type. Do not invent a tight stop without evidence.
   Respond directly to the other analysts' earlier points where present. Challenge HOLD versus full or staged
adjustments and compare opportunity cost across holdings and candidates. Propose specific account-scoped changes
(ticker, action, shares) or say 'no change'. Be concise and numeric (<= ~500 words of content)."""


def _obj(props: dict, req: list | None = None) -> dict:
    return {"type": "object", "additionalProperties": False, "required": req or list(props), "properties": props}


S, N, I = {"type": "string"}, {"type": "number"}, {"type": "integer"}
NN = {"type": ["number", "null"]}
ARR_S = {"type": "array", "items": S}

LEGACY_TRADE_ITEM = _obj({
    "ticker": S,
    "account_id": S,
    "is_holding": {"type": "boolean"},
    "investment_role": {"type": "string", "enum": ["long_term", "swing", "unassigned"]},
    "decision": {"type": "string", "enum": ["keep", "trim", "exit", "add", "new_position", "pass"]},
    "action": {"type": "string", "enum": ["BUY", "SELL", "HOLD"]},
    "shares": {**N, "description": "whole shares for buys/trims; fractional shares only for complete exits; 0 for HOLD"},
    "est_price": N, "order_type": {"type": "string", "enum": ["market", "limit", "stop", "staged", "none"]},
    "limit_price": NN, "timing": S, "agent_rating": S,
    "follows_agent": {"type": "string", "enum": ["agrees", "sizes_differently", "overrides", "no_agent_report"]},
    "rationale": S,
})
TRADE_ITEM = _obj({
    **LEGACY_TRADE_ITEM["properties"],
    "shares": {**N, "description": "Proposed order quantity: 0 for HOLD; whole shares for buys/trims; fractional shares only for complete exits."},
    "target_shares": {**NN, "description": "Proposed total target position/exposure, not an order quantity; a staged order may move partway toward that target. Null is allowed when unavailable. For HOLD, use observed account shares when known."},
    "review_horizon": S,
    "sizing_rationale": S,
    "execution_intent": {"type": "string", "enum": ["current", "deferred", "none"],
                          "description": "HOLD requires none. Use deferred only with a positive BUY/SELL quantity and a future condition."},
    "condition": {**S, "description": "For deferred BUY/SELL, state the future trigger. A HOLD reassessment note does not imply an order."},
    "change_reason": S,
})
CASH_DECISION = _obj({
    "target_cash_pct": N, "regime": {"type": "string", "enum": ["risk_on", "neutral", "cautious", "risk_off", "crisis"]},
    "regime_signals": ARR_S, "rationale": S, "deploy_conditions": ARR_S, "raise_conditions": ARR_S,
})
PLAN_PROPS = {
    "decision_contract_version": {"type": "integer", "enum": [2]},
    "headline": S, "diagnosis": S, "cash_decision": CASH_DECISION,
    "key_risks": {"type": "array", "items": _obj({"risk": S, "severity": {"type": "string", "enum": ["high", "medium", "low"]}, "detail": S})},
    "correlation_clusters": {"type": "array", "items": _obj({"name": S, "tickers": ARR_S, "comment": S})},
    "decision_summary": S,
    "trades": {"type": "array", "items": TRADE_ITEM},
    "candidate_coverage": {"type": "array", "items": _obj({
        "ticker": S,
        "disposition": {"type": "string", "enum": ["selected", "watch", "pass", "insufficient_evidence"]},
        "rationale": S,
        "research_status": S,
        "source_profile": S,
        "evidence_date": {"type": ["string", "null"]},
    })},
    "swaps_considered": {"type": "array", "items": _obj({"from": S, "to": S, "verdict": {"type": "string", "enum": ["do_now", "staged", "watch", "reject"]}, "reason": S})},
    "priority_order": ARR_S,
    "cash_plan": _obj({"summary": S, "deployments": {"type": "array", "items": _obj({"use": S, "amount_usd": N, "condition": S})}}),
    "levels": {"type": "array", "items": _obj({"ticker": S, "stop_or_reassess": NN, "add_or_reclaim": NN, "note": S})},
    "what_would_change_my_mind": ARR_S, "data_gaps": ARR_S,
    "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
}
# Keep exact pre-v2 schemas registered for journal recovery. New calls use
# explicitly versioned response names, so changing current requirements never
# makes old saved responses unrecoverable.
LEGACY_PLAN_PROPS = {
    "headline": S, "diagnosis": S, "cash_decision": CASH_DECISION,
    "key_risks": PLAN_PROPS["key_risks"], "correlation_clusters": PLAN_PROPS["correlation_clusters"],
    "decision_summary": S, "trades": {"type": "array", "items": LEGACY_TRADE_ITEM},
    "swaps_considered": PLAN_PROPS["swaps_considered"], "priority_order": ARR_S,
    "cash_plan": PLAN_PROPS["cash_plan"], "levels": PLAN_PROPS["levels"],
    "what_would_change_my_mind": ARR_S, "data_gaps": ARR_S,
    "confidence": PLAN_PROPS["confidence"],
}
LEGACY_DRAFT_SCHEMA = _obj(LEGACY_PLAN_PROPS)
LEGACY_FINAL_SCHEMA = _obj({
    **LEGACY_PLAN_PROPS,
    "debate_takeaways": {"type": "array", "items": _obj({"analyst": S, "point": S,
        "accepted": {"type": "string", "enum": ["accepted", "partly", "rejected"]}, "response": S})},
    "changes_vs_draft": {"type": "array", "items": _obj({"item": S, "draft": S, "final": S, "reason": S})},
})
DRAFT_SCHEMA = _obj(PLAN_PROPS)
FINAL_SCHEMA = _obj({
    **PLAN_PROPS,
    "debate_takeaways": {"type": "array", "items": _obj({"analyst": S, "point": S, "accepted": {"type": "string", "enum": ["accepted", "partly", "rejected"]}, "response": S})},
    "changes_vs_draft": {"type": "array", "items": _obj({"item": S, "draft": S, "final": S, "reason": S})},
})
ANALYST_SCHEMA = _obj({
    "stance_summary": S,
    "cash_view": _obj({"target_cash_pct": N, "rationale": S}),
    "key_points": ARR_S,
    "proposed_changes": {"type": "array", "items": _obj({"ticker": S, "action": {"type": "string", "enum": ["BUY", "SELL", "HOLD", "NO_CHANGE"]}, "shares": I, "reason": S})},
    "rebuttals": ARR_S,
    "risks_flagged": ARR_S,
})


def build_context(book, targets, stats, reports, macro, as_of, scout_report: dict | None = None,
                  decision_context: dict | None = None) -> str:
    slim_pos = [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items() if k != "price_source"}
                for r in stats["positions"]]
    stats_view = {k: v for k, v in stats.items() if k not in ("positions", "watchlist")}
    # Only the explicitly approved target field belongs in owner-policy context.
    # Cash, risk, AI-sleeve and budget settings are surfaced separately as
    # configured safeguards, never as owner-approved mandates.
    approved_targets = approved_target_weights(targets)
    owner_policy = {"approved_targets_pct": approved_targets} if approved_targets else {}
    guidance = approved_portfolio_guidance(targets)
    if guidance:
        owner_policy["portfolio_guidance"] = guidance
    owner_policy_text = json.dumps(owner_policy, indent=1) if owner_policy else "none provided"
    if guidance:
        owner_policy_text += (
            "\n\n## Owner-approved portfolio guidelines (soft, not a rebalance mandate)\n"
            f"Use {guidance['cash_reference_pct']:g}% cash, {guidance['long_term_pct']:g}% long-term and "
            f"{guidance['swing_pct']:g}% swing as a starting mix of the whole account. "
            f"Cash can be below {guidance['cash_reference_pct']:g}%, including zero, when opportunities justify it; "
            "state the reason and reduced flexibility. Recommend long-term or swing roles from each holding's "
            "evidence, regardless of whether it is a stock or ETF. Sector weights are guidelines, not "
            "equal-weight requirements. No automatic trades or forced rebalancing. For swing ideas, give a "
            "flexible horizon, entry conditions, position-size rationale and invalidation/exit conditions. "
            "Discuss market protection and diversification without claiming downturns can be reliably predicted."
        )
    parts = [
        f"# Fund review - decision date {as_of}",
        "## Decision encoding contract (applies to draft and final plans)",
        "Encode HOLD as shares=0 and execution_intent=none. Set target_shares to the observed account quantity when known; null is allowed when unavailable. A review horizon, reassessment level, or possible future opportunity is not a deferred order. Use execution_intent=deferred only for an actual conditional BUY or SELL, with positive proposed shares and an explicit future condition. `shares` is the proposed order quantity; `target_shares` is the proposed total target position/exposure, and a staged order may move partway toward that target. These are advisory proposals only.",
        "## Book (shares, average cost, cash)", json.dumps(book, indent=1),
        "## Owner-approved allocation targets and soft portfolio guidance (missing fields are not mandates)",
        owner_policy_text,
        "## Trade policy (per account; deterministic checks apply these limits)",
        json.dumps(stats.get("trade_policy") or {}, indent=1),
        "## Positions with live prices and per-stock stats", json.dumps(slim_pos, indent=1),
        "## Portfolio-level quantitative stats, regime and configured safeguards", json.dumps(stats_view, indent=1),
        "## Dated theme scout report and freshness (ideas and ranking are evidence, not approved changes)",
        json.dumps(scout_report or {"status": "missing", "date": None, "report": None}, indent=1),
        "## Prior completed fund review (advice and snapshots do not establish fills)",
        json.dumps(decision_context or {"baseline_status": "unavailable", "comparisons": []}, indent=1),
        "## Macro snapshot (FRED, latest values)", json.dumps(macro, indent=1) if macro else "not fetched",
        "## Watchlist candidates (NOT held)",
        json.dumps(stats["watchlist"], indent=1) if stats["watchlist"] else "none",
        "## Instrument research (latest saved report per ticker; provenance and dates are evidence)",
    ]
    for tk, r in reports.items():
        tag = "HOLDING" if tk in {p["ticker"] for p in book["positions"]} else "CANDIDATE"
        freshness = source_freshness(r, as_of)
        parts.append(f"### [{tag}] {tk} - profile: {r.get('source_status', 'unknown')} | "
                     f"evidence date: {r.get('analysis_date') or 'unknown'} | freshness: {freshness['status']} "
                     f"| report: {r.get('report_dir') or 'missing'}")
        if r.get("research_brief"):
            parts.append("Validated research-only brief:\n" + json.dumps(r["research_brief"], ensure_ascii=False, indent=1))
        elif r.get("legacy_evidence"):
            parts.append("Safe legacy instrument evidence (analyst and bull/bear only; legacy downstream advice is excluded):")
            for name, content in r["legacy_evidence"].items():
                if content:
                    parts.append(f"{name}:\n{content}")
        else:
            parts.append("No safe instrument research evidence is available.")
    candidates = [c for c in stats.get("watchlist") or []]
    candidate_lines = []
    for candidate in candidates:
        ticker = str(candidate.get("ticker") or "").upper()
        report = reports.get(ticker)
        freshness = source_freshness(report, as_of)
        candidate_lines.append({"ticker": ticker, "research_status": freshness["status"],
                                "source_profile": report.get("source_status") if report else "missing",
                                "evidence_date": (report or {}).get("analysis_date")})
    parts.append("## Required candidate coverage universe (include every row exactly once in candidate_coverage)")
    parts.append(json.dumps(candidate_lines, indent=1) if candidate_lines else "No active watchlist candidates.")
    return "\n\n".join(parts)


def call_llm(model: str, system: str, user: str, schema: dict, name: str, max_tokens: int,
             effort: str | None, label: str, temperature: float | None = None,
             attempt_path: Path | None = None) -> dict:
    from openai import OpenAI

    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY not set in the container environment (.env)")
    client = OpenAI(base_url=OPENROUTER_BASE, api_key=key, timeout=900, max_retries=2)
    extra = {"usage": {"include": True}}
    if effort:
        extra["reasoning"] = {"effort": effort}
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    attempts = [("json_schema", {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}}),
                ("json_object", {"type": "json_object"}), ("text", None)]
    last_err, attempt_rows, last_response = None, [], None
    for attempt_no, (mode, response_format) in enumerate(attempts, 1):
        started = time.time()
        try:
            kwargs = dict(model=model, messages=msgs, max_tokens=max_tokens, extra_body=extra)
            if temperature is not None:
                kwargs["temperature"] = float(temperature)
            if response_format:
                kwargs["response_format"] = response_format
            if mode == "json_object":
                kwargs["messages"] = [msgs[0], {"role": "user", "content": user + "\n\nReturn ONLY JSON matching this schema:\n" + json.dumps(schema)}]
            response = client.chat.completions.create(**kwargs)
        except Exception as exc:  # provider did not return a completion
            last_err = exc
            error_row = {"event": "request_error", "attempt": attempt_no, "label": label,
                         "mode": mode, "schema_name": name,
                         "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                         "error": str(exc)[:500]}
            if attempt_path:
                _append_attempt(attempt_path, error_row)
            attempt_rows.append(error_row)
            log(f"  {label}: mode '{mode}' failed: {str(exc)[:300]}")
            continue

        content = response.choices[0].message.content or ""
        usage = response.usage.model_dump() if response.usage else {}
        actual_model = getattr(response, "model", model)
        choice = response.choices[0]
        attempt_id = hashlib.sha256(f"{attempt_path.resolve() if attempt_path else ''}|{label}|{attempt_no}|{mode}".encode()).hexdigest()
        attempt = {"event": "response", "attempt": attempt_no, "attempt_id": attempt_id, "label": label, "mode": mode,
                   "schema_name": name, "schema": schema, "model_requested": model,
                   "model_returned": actual_model, "response_id": getattr(response, "id", None),
                   "finish_reason": getattr(choice, "finish_reason", None),
                   "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "analysis_date": attempt_path.parent.parent.name if attempt_path else None,
                   "usage": usage, "content": content}
        # If this durable write fails, fail closed before another paid retry.
        if attempt_path:
            _append_attempt(attempt_path, attempt)
        attempt_rows.append(attempt)
        cost_error = None
        try:
            _addons_root()
            import cost_ledger
            cost_ledger.write_chat_cost(DATA_ROOT, label=label, model=actual_model, usage=usage,
                                        analysis_date=attempt_path.parent.parent.name if attempt_path else None,
                                        attempt_id=attempt_id, generated_utc=attempt["created_utc"])
        except Exception as exc:  # noqa: BLE001
            cost_error = str(exc)[:300]
            log(f"  cost file skipped: {cost_error}")
        try:
            parsed = parse_structured_response(content, schema)
            parse_error = None
        except Exception as exc:  # preserve raw provider response, then retry format
            parsed, parse_error, last_err = None, str(exc)[:500], exc
        result_row = {"event": "parse_result", "attempt": attempt_no, "label": label,
                      "status": "valid" if parsed is not None else "invalid",
                      "error": parse_error, "cost_error": cost_error}
        if attempt_path:
            _append_attempt(attempt_path, result_row)
        attempt_rows.append(result_row)
        last_response = {"label": label, "mode": mode, "content": content, "parsed": parsed,
                         "usage": usage, "seconds": round(time.time() - started, 1),
                         "model": actual_model, "attempt_id": attempt_id, "attempts": attempt_rows,
                         "parse_error": parse_error, "cost_error": cost_error}
        log(f"  {label}: {model} returned ({mode}), tokens {usage.get('prompt_tokens')}/"
            f"{usage.get('completion_tokens')}, cost {usage.get('cost', 'n/a')}")
        if parsed is not None:
            if cost_error:
                raise RuntimeError(f"usage was returned but cost accounting failed: {cost_error}")
            return last_response
        if cost_error:
            # Do not make another paid attempt while usage from this completion is unaccounted.
            return last_response
    if last_response is not None:
        return last_response
    raise RuntimeError(f"{label}: all provider attempts failed before a response: {last_err}")


def _append_attempt(path: Path, row: dict) -> None:
    """Append and fsync an attempt record before additional work or paid retries."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(row, ensure_ascii=False, default=str) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        # Each report run owns one journal and invokes model stages serially.
        # O_APPEND keeps records at EOF on both POSIX and Windows.
        written = os.write(fd, raw)
        if written != len(raw):
            raise OSError("incomplete response journal write")
        os.fsync(fd)
    finally:
        os.close(fd)


def _validate_schema(value: Any, schema: dict, path: str = "$") -> None:
    kind = schema.get("type")
    validators = {"object": lambda x: isinstance(x, dict), "array": lambda x: isinstance(x, list),
                  "string": lambda x: isinstance(x, str), "integer": lambda x: isinstance(x, int) and not isinstance(x, bool),
                  "number": lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)
                  and (not isinstance(x, float) or math.isfinite(x)),
                  "boolean": lambda x: isinstance(x, bool), "null": lambda x: x is None}
    if isinstance(kind, list):
        matching = [candidate for candidate in kind if candidate not in validators or validators[candidate](value)]
        if not matching:
            raise ValueError(f"{path}: expected one of {kind}")
        kind = matching[0]
    if kind in validators and not validators[kind](value):
        raise ValueError(f"{path}: expected {kind}")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{path}: value is outside enum")
    if kind == "object":
        missing = [key for key in schema.get("required", []) if key not in value]
        if missing:
            raise ValueError(f"{path}: missing required fields {missing}")
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            unexpected = set(value) - set(props)
            if unexpected:
                raise ValueError(f"{path}: unexpected fields {sorted(unexpected)}")
        for key, item in value.items():
            if key in props:
                _validate_schema(item, props[key], f"{path}.{key}")
    elif kind == "array":
        for index, item in enumerate(value):
            _validate_schema(item, schema.get("items", {}), f"{path}[{index}]")


def _container_end(text: str, start: int) -> int | None:
    pairs = {"{": "}", "[": "]"}
    stack = []
    quoted = escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
            continue
        if char == '"':
            quoted = True
        elif char in pairs:
            stack.append(pairs[char])
        elif char in ("}", "]"):
            if not stack or stack.pop() != char:
                return index + 1
            if not stack:
                return index + 1
    return None


def parse_structured_response(content: str, schema: dict) -> dict:
    """Parse one unambiguous complete JSON object and validate its stage schema."""
    def reject_constant(token: str):
        raise ValueError(f"non-standard JSON number {token} is not accepted")
    decoder = json.JSONDecoder(parse_constant=reject_constant)
    objects = []
    cursor = 0
    while True:
        starts = [index for index in (content.find("{", cursor), content.find("[", cursor)) if index >= 0]
        if not starts:
            break
        start = min(starts)
        try:
            value, end = decoder.raw_decode(content, start)
        except json.JSONDecodeError as exc:
            # Never mine an inner object from a truncated/broken outer object or array.
            container_end = _container_end(content, start)
            if container_end is None:
                raise ValueError("truncated JSON container") from exc
            raise ValueError("malformed JSON container") from exc
        if isinstance(value, list) and any(isinstance(item, dict) for item in value):
            raise ValueError("top-level JSON arrays containing objects are not accepted")
        if isinstance(value, dict):
            objects.append(value)
        cursor = end
    if len(objects) != 1:
        raise ValueError("expected exactly one JSON object in the response")
    value = objects[0]
    _validate_schema(value, schema)
    return value


def validate_candidate(decision: dict, stats: dict, label: str, attempt_path: Path,
                       attempt_id: str | None = None) -> dict:
    """Run deterministic trade validation and journal its result before promotion."""
    try:
        result = validate_trades(decision, stats)
    except Exception as exc:
        _append_attempt(attempt_path, {"event": "trade_validation_result", "label": label, "attempt_id": attempt_id,
                                       "status": "invalid", "error": str(exc)[:1000]})
        raise
    _append_attempt(attempt_path, {"event": "trade_validation_result", "label": label, "attempt_id": attempt_id,
                                   "status": "valid", "hold_target_corrections": result.get("hold_target_corrections", [])})
    return result


def _attempt_summaries(attempt_path: Path) -> list[dict]:
    if not attempt_path.is_file():
        return []
    rows, statuses, trade_statuses = [], {}, {}
    for line in attempt_path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        key = (row.get("label"), row.get("attempt"))
        if row.get("event") == "parse_result":
            statuses[key] = row
        elif row.get("event") == "trade_validation_result":
            trade_statuses[row.get("attempt_id") or row.get("label")] = row
        elif row.get("event") in ("response", "request_error"):
            rows.append(row)
    result = []
    for row in rows:
        key = (row.get("label"), row.get("attempt"))
        parsed = statuses.get(key, {})
        result.append({"label": row.get("label"), "attempt": row.get("attempt"),
                       "mode": row.get("mode"), "schema_name": row.get("schema_name"),
                       "created_utc": row.get("created_utc"),
                       "model_requested": row.get("model_requested"),
                       "returned_model": row.get("model_returned"),
                       "response_id": row.get("response_id"), "finish_reason": row.get("finish_reason"),
                       "usage": row.get("usage"), "content": row.get("content"),
                       "parse_status": parsed.get("status", "request_error" if row.get("event") == "request_error" else "pending"),
                       "error": parsed.get("error") or row.get("error"),
                       "cost_error": parsed.get("cost_error"),
                       "trade_validation_status": trade_statuses.get(row.get("attempt_id") or row.get("label"), {}).get("status"),
                       "trade_validation_error": trade_statuses.get(row.get("attempt_id") or row.get("label"), {}).get("error")})
    return result


def _unvalidated_outputs(attempt_path: Path) -> list[dict]:
    if not attempt_path.is_file():
        return []
    responses, parse_results, trade_results, debate_results = {}, {}, {}, set()
    for line in attempt_path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        key = (row.get("label"), row.get("attempt"))
        if row.get("event") == "response":
            responses[key] = row
        elif row.get("event") == "parse_result":
            parse_results[key] = row
        elif row.get("event") == "trade_validation_result":
            trade_results[row.get("attempt_id") or row.get("label")] = row
        elif row.get("event") == "debate_result" and row.get("status") == "accepted":
            debate_results.add(row.get("label"))
    records = []
    for key, response in responses.items():
        parsed = parse_results.get(key, {})
        schema_name = response.get("schema_name")
        trade = trade_results.get(response.get("attempt_id") or response.get("label"), {})
        include, reason = False, None
        if parsed.get("status") != "valid":
            include, reason = True, parsed.get("error") or "Structured response validation failed"
        elif schema_name in ("fund_manager_draft", "fund_manager_final",
                             "fund_manager_draft_v2", "fund_manager_final_v2") and trade.get("status") != "valid":
            include, reason = True, trade.get("error") or parsed.get("cost_error") or "Decision not deterministically trade-validated"
        elif schema_name in ("aggressive_risk_view", "conservative_risk_view", "neutral_risk_view") and response.get("label") not in debate_results:
            include, reason = True, parsed.get("cost_error") or "Risk response was not accepted into the completed debate"
        if include:
            records.append({"label": response.get("label"), "mode": response.get("mode"),
                            "content": response.get("content", ""), "reason": reason,
                            "usage": response.get("usage"), "model": response.get("model_returned")})
    return records


def run_debate(context: str, draft: dict, plan: dict, rounds: int, anchor: str,
               attempt_path: Path | None = None, transcript: list[dict] | None = None) -> list[dict]:
    transcript = transcript if transcript is not None else []
    for rnd in range(1, rounds + 1):
        order = speaking_order(rnd, anchor)
        log(f"  risk round {rnd} speaking order: {' -> '.join(order)}")
        for role in order:
            prior = "\n\n".join(
                f"[Round {t['round']}] {t['role'].upper()} ({t['model']}):\n" + json.dumps(t["parsed"] or t["content"], indent=1)
                for t in transcript) or "(you speak first this round)"
            user = (context + "\n\n## Fund Manager DRAFT plan\n" + json.dumps(draft, indent=1)
                    + f"\n\n## Risk committee debate so far (round {rnd} of {rounds})\n" + prior
                    + "\n\n## Your task\n" + ANALYST_TASK)
            spec = plan[f"fm_{role}"]
            res = call_llm(spec["model"], spec["system"], user, ANALYST_SCHEMA, f"{role}_risk_view",
                           spec["max_tokens"], spec["effort"], f"risk/{role} r{rnd}",
                           spec.get("temperature"), attempt_path)
            if res["parsed"] is None:
                raise RuntimeError(f"risk/{role} r{rnd} returned no schema-valid response: {res.get('parse_error')}")
            _append_attempt(attempt_path, {"event": "debate_result", "label": res["label"],
                                           "attempt_id": res.get("attempt_id"),
                                           "round": rnd, "role": role, "status": "accepted"})
            transcript.append({"round": rnd, "role": role, "model": spec["model"], "parsed": res["parsed"],
                               "content": res["content"] if not res["parsed"] else None,
                               "usage": res["usage"], "seconds": res["seconds"], "mode": res["mode"]})
    return transcript


# --------------------------------------------------------------------------- guardrails
def _info_for(tk: str, pos: dict, wl: dict) -> dict:
    return pos.get(tk) or wl.get(tk) or {}


def _beta_of(info: dict) -> tuple[float, str]:
    for key in ("stress_beta", "beta_1y", "beta_spy"):
        v = info.get(key)
        if isinstance(v, (int, float)) and math.isfinite(v):
            return float(v), key
    return 1.0, "assumed 1.0 (no beta)"


def _stop_number(value) -> float | None:
    if isinstance(value, (int, float)) and math.isfinite(value) and value > 0:
        return float(value)
    return None


def _legacy_validate_trades(decision: dict, stats: dict) -> dict:
    pos = {r["ticker"]: r for r in stats["positions"]}
    wl = {c["ticker"]: c for c in stats.get("watchlist", [])}
    cash = float(stats["account"]["cash"])
    total = float(stats["account"]["total_value"] or 0)
    pol = stats["cash_policy"]
    policy = {**RISK_POLICY, **(stats.get("risk_policy") or {})}
    warnings, rows = [], []
    new_qty = {tk: r["quantity"] for tk, r in pos.items()}
    prices = {}
    seen = set()
    for t in decision.get("trades", []):
        tk = t.get("ticker")
        info = _info_for(tk, pos, wl)
        if info.get("price"):
            px = float(info["price"])
        else:
            px = float(t.get("est_price") or 0)
            if tk not in pos:
                warnings.append(f"{tk}: not in book or watchlist - priced at model estimate ${px:,.2f}")
        prices[tk] = px
        try:
            sh = float(t.get("shares") or 0)
        except (TypeError, ValueError):
            sh = 0.0
        act = (t.get("action") or "HOLD").upper()
        if tk in seen:
            warnings.append(f"{tk}: duplicate trade ignored (first row kept)")
            continue
        if act == "HOLD" and sh:
            warnings.append(f"{tk}: HOLD with {sh} shares; treated as no trade")
            sh = 0
        if act == "SELL":
            held = new_qty.get(tk, 0)
            if sh > held:
                warnings.append(f"{tk}: model asked to sell {sh} but only {held:g} held - capped")
                sh = float(held)
            new_qty[tk] = held - sh
            cash += sh * px
        elif act == "BUY":
            new_qty[tk] = new_qty.get(tk, 0) + sh
            cash -= sh * px
        decision_name = (t.get("decision") or "").lower()
        if decision_name in ("trim", "exit") and act != "SELL":
            warnings.append(f"{tk}: decision {decision_name} but action is {act}")
        if decision_name in ("add", "new_position") and act != "BUY":
            warnings.append(f"{tk}: decision {decision_name} but action is {act}")
        if (t.get("order_type") or "").lower() == "staged" and act in ("BUY", "SELL") and sh:
            warnings.append(f"{tk}: staged order is counted as filled in the post-trade cash and risk figures")
        seen.add(tk)
        rows.append({**t, "shares": sh, "value_usd": round(sh * px, 2), "calc_price": round(px, 2),
                     "investment_role": t.get("investment_role") if t.get("investment_role") in
                     {"long_term", "swing", "unassigned"} else "unassigned",
                     "sleeve": trading_sleeve(tk, info)})
    missing = [tk for tk in pos if tk not in seen]
    if missing:
        warnings.append(f"no instruction for: {', '.join(missing)} (treated as HOLD)")
    if cash < 0:
        warnings.append(f"trades overspend cash by ${-cash:,.0f} - buys must be reduced")
    cash_pct = cash / total * 100 if total else 0
    tgt = (decision.get("cash_decision") or {}).get("target_cash_pct")
    if tgt is not None:
        if not (pol["min_pct"] <= tgt <= pol["max_pct"]):
            warnings.append(f"proposed cash {tgt}% is outside the configured safeguard range {pol['min_pct']}-{pol['max_pct']}%")
        if abs(cash_pct - tgt) > 3:
            warnings.append(f"post-trade cash {cash_pct:.1f}% differs from stated target {tgt}% by more than 3 points")

    levels = {}
    for lv in decision.get("levels") or []:
        if isinstance(lv, dict) and lv.get("ticker") and lv["ticker"] not in levels:
            levels[lv["ticker"]] = lv
    after = []
    beta_w = 0.0
    ai = 0.0
    etf_raw = 0.0
    assumed = []
    for tk, q in new_qty.items():
        info = _info_for(tk, pos, wl)
        px = prices.get(tk)
        if px is None:
            px = float(info.get("price") or 0)
        value = q * (px or 0)
        weight = value / total * 100 if total else 0
        beta, beta_src = _beta_of(info)
        if beta_src.startswith("assumed") and q:
            assumed.append(tk)
        beta_w += (value / total) * beta if total else 0
        frac = sleeve_fraction(tk, info.get("theme"), policy.get("ai_sleeve"))
        if frac and q:
            ai += weight * frac
        sleeve = trading_sleeve(tk, info)
        if sleeve == "core_etf" and q:
            etf_raw += weight
        downside, downside_src = None, None
        if q and sleeve != "core_etf":
            stop = _stop_number((levels.get(tk) or {}).get("stop_or_reassess"))
            if stop is None:
                fallback = _stop_number(info.get("atr_stop"))
                if fallback is not None:
                    downside, downside_src = fallback, "atr_fallback"
                    warnings.append(
                        f"{tk}: no stop/downside in the plan; ATR fallback ${fallback:,.2f} "
                        "(2.5x 14-day close-to-close ATR, and not above a break of the 20-day low)")
                else:
                    warnings.append(f"{tk}: no stop/downside and no ATR fallback (not enough history)")
            else:
                downside, downside_src = stop, "plan"
            earn = info.get("earnings") or {}
            days = earn.get("calendar_days")
            if days is not None and days <= policy["earnings_warn_days"]:
                warnings.append(
                    f"{tk}: earnings {earn.get('date')} in {days} calendar days "
                    f"(warning window is {policy['earnings_warn_days']} days)")
        elif q:
            stop = _stop_number((levels.get(tk) or {}).get("stop_or_reassess"))
            if stop is not None:
                downside, downside_src = stop, "plan"
        after.append({"ticker": tk, "shares_after": q, "value_after": round(value, 2),
                      "weight_after_pct": round(weight, 1), "is_new": tk not in pos,
                      "sleeve": sleeve, "beta": round(beta, 2), "beta_source": beta_src,
                      "downside": downside, "downside_source": downside_src})
    if assumed:
        warnings.append("post-trade beta uses 1.0 for: " + ", ".join(assumed))
    ranked = sorted((a for a in after if a["shares_after"]), key=lambda a: -a["weight_after_pct"])
    top3 = sum(a["weight_after_pct"] for a in ranked[:3])
    shocks = {}
    for shock in (-0.05, -0.10, -0.20):
        pnl = 0.0
        for a in after:
            if not a["shares_after"]:
                continue
            pnl += a["value_after"] * a["beta"] * shock
        shocks[f"SPY_{int(shock * 100)}pct_beta_scaled"] = {
            "pnl_usd": round(pnl, 0), "pnl_pct_of_account": round(pnl / total * 100, 1) if total else None}
    after.append({"ticker": "cash", "shares_after": None, "value_after": round(cash, 2),
                  "weight_after_pct": round(cash_pct, 1), "is_new": False, "sleeve": "swing",
                  "beta": 0.0, "beta_source": "cash", "downside": None, "downside_source": None})
    warn_at = float(policy["core_etf_warn_pct"])
    breach_at = float(policy["core_etf_breach_pct"])
    breaches = []
    if etf_raw > breach_at + 0.05:
        msg = (f"core ETF analysis sleeve {etf_raw:.1f}% exceeds the configured {breach_at:.0f}% safeguard "
               f"(guide {warn_at:.0f}%; remaining holdings and cash are grouped in the swing sleeve)")
        warnings.append(msg)
        breaches.append(msg)
        etf_status = "breach"
    elif etf_raw > warn_at + 0.05:
        warnings.append(
            f"core ETF analysis sleeve {etf_raw:.1f}% is above the configured {warn_at:.0f}% guide "
            f"(safeguard above {breach_at:.0f}%; remaining holdings and cash are grouped in the swing sleeve)")
        etf_status = "warn"
    else:
        etf_status = "ok"
    sleeves = {
        "core_etf": {"weight_pct": round(etf_raw, 1)},
        "swing": {"weight_pct": round(100 - etf_raw, 1) if total else 0.0},
        "status": etf_status,
        "warn_pct": warn_at,
        "breach_pct": breach_at,
    }
    post_trade_risk = {"beta_spy": round(beta_w, 2), "ai_lookthrough_pct": round(ai, 1),
                       "top3_pct": round(top3, 1), "core_etf_pct": round(etf_raw, 1),
        "non_etf_analysis_pct": round(100 - etf_raw, 1) if total else 0.0,
                       "core_etf_status": etf_status, "stress": shocks,
        "note": "Beta and stress are share-weighted from each name's stress beta (else 1y beta, else 1.0). Cash beta is 0. Not a covariance recomputation. ETF and non-ETF groupings describe instrument types, not long-term and swing roles."}
    return {"trades": rows, "post_trade": after, "ending_cash": round(cash, 2),
            "ending_cash_pct": round(cash_pct, 1), "warnings": warnings, "breaches": breaches,
            "sleeves": sleeves, "post_trade_risk": post_trade_risk}


def validate_trades(decision: dict, stats: dict) -> dict:
    """Use the deterministic fee/account validator, then retain legacy risk summaries."""
    hold_target_corrections = {}
    checked_decision = decision
    if decision.get("decision_contract_version") == 2:
        hold_target_corrections = validate_decision_contract(decision, stats)
        if hold_target_corrections:
            trades = list(decision["trades"])
            for index, correction in hold_target_corrections.items():
                trades[index] = {**trades[index], "target_shares": correction["target_shares"]}
            checked_decision = {**decision, "trades": trades}
    effective = validate_account_trades(checked_decision, stats, policy=stats.get("trade_policy"))
    holding_info = {p.get("ticker"): p for p in stats.get("positions", [])}
    candidate_info = {p.get("ticker"): p for p in stats.get("watchlist", [])}
    for row in effective.get("trades", []):
        info = holding_info.get(row.get("ticker")) or candidate_info.get(row.get("ticker")) or {}
        row["is_holding"] = row.get("ticker") in holding_info
        row["sleeve"] = trading_sleeve(row.get("ticker"), info)
        row.setdefault("investment_role", "unassigned")
    by_ticker: dict[str, float] = {}
    for row in effective.get("trades", []):
        if row.get("status") not in {"accepted", "adjusted"} or row.get("action") not in {"BUY", "SELL"}:
            continue
        tk = row.get("ticker")
        if not tk:
            continue
        q = float(row.get("effective_shares", row.get("shares", 0)) or 0)
        by_ticker[tk] = by_ticker.get(tk, 0.0) + (q if row["action"] == "BUY" else -q)
    legacy_trades = []
    for tk, signed in by_ticker.items():
        if abs(signed) < 1e-10:
            continue
        legacy_trades.append({"ticker": tk, "action": "BUY" if signed > 0 else "SELL",
                              "shares": abs(signed), "decision": "add" if signed > 0 else "trim"})
    current_cash = (stats.get("account") or {}).get("cash")
    current_total = (stats.get("account") or {}).get("total_value")
    fees = effective.get("fees_usd", 0.0)
    if isinstance(current_cash, (int, float)) and not isinstance(current_cash, bool) and current_total is not None:
        risk_stats = {**stats, "account": {**stats["account"], "total_value": max(current_total - fees, 0)}}
        risk_check = _legacy_validate_trades({**decision, "trades": legacy_trades}, risk_stats)
    else:
        risk_check = {"post_trade": [], "post_trade_risk": {}, "breaches": [], "sleeves": {},
                      "ending_cash_pct": None}
    ending_cash = effective.get("ending_cash")
    ending_pct = (ending_cash / (current_total - fees) * 100
                  if ending_cash is not None and isinstance(current_total, (int, float))
                  and current_total > fees else None)
    if ending_cash is not None:
        risk_check["ending_cash"] = ending_cash
        risk_check["ending_cash_pct"] = round(ending_pct, 1) if ending_pct is not None else None
        # The risk simulation is marked at current quotes; charge order fees against its denominator.
        if risk_check.get("post_trade"):
            cash_row = next((p for p in risk_check["post_trade"] if p.get("ticker") == "cash"), None)
            if cash_row:
                cash_row["value_after"] = ending_cash
                cash_row["weight_after_pct"] = risk_check["ending_cash_pct"]
    else:
        risk_check["ending_cash"] = None
        risk_check["ending_cash_pct"] = None
    risk_check.update({
        "trades": effective.get("trades", []),
        "warnings": list(dict.fromkeys((risk_check.get("warnings") or []) + (effective.get("warnings") or []))),
        "fees_usd": fees,
        "trade_policy": effective.get("trade_policy", stats.get("trade_policy") or parse_trade_policy({})),
        "accounts_after": effective.get("accounts_after", []),
        "validated": True,
        "execution_assumption": effective.get("execution_assumption"),
    })
    if hold_target_corrections:
        decision["trades"] = checked_decision["trades"]
        risk_check["hold_target_corrections"] = list(hold_target_corrections.values())
    return risk_check


def diff_plans(draft: dict | None, final: dict | None) -> list[dict]:
    if not draft or not final:
        return []

    def m(p):
        rows = p.get("trades")
        if not isinstance(rows, list):
            return {}
        out = {}
        for i, trade in enumerate(rows):
            if not isinstance(trade, dict):
                continue
            raw_ticker = str(trade.get("ticker") or "").strip().upper()
            ticker = raw_ticker or f"<missing ticker row {i + 1}>"
            raw_account_id = trade.get("account_id")
            if raw_account_id is None:
                account_id = None
            elif isinstance(raw_account_id, (str, int, float)) and not isinstance(raw_account_id, bool):
                account_id = str(raw_account_id)
            else:
                account_id = f"<invalid account row {i + 1}>"
            action = str(trade.get("action") or "<missing action>").strip().upper()
            raw_shares = trade.get("shares")
            if isinstance(raw_shares, bool) or raw_shares is None:
                shares = f"invalid({'missing' if raw_shares is None else raw_shares})"
            else:
                try:
                    qty = float(raw_shares)
                except (TypeError, ValueError, OverflowError):
                    qty = math.nan
                if not math.isfinite(qty):
                    shares = f"invalid({html.escape(_cell(raw_shares, 40))})"
                else:
                    shares = str(int(qty)) if qty.is_integer() else repr(qty)
            out[(account_id, ticker)] = (action, shares)
        return out
    a, b = m(draft), m(final)
    out = []
    for key in dict.fromkeys(list(a) + list(b)):
        da, fa = a.get(key, ("HOLD", 0)), b.get(key, ("HOLD", 0))
        if da != fa:
            account_id, ticker = key
            out.append({"ticker": ticker, "account_id": account_id,
                        "draft": f"{_cell(da[0], 40)} {_cell(da[1], 60)}",
                        "final": f"{_cell(fa[0], 40)} {_cell(fa[1], 60)}"})
    dc = (draft.get("cash_decision") or {}).get("target_cash_pct")
    fc = (final.get("cash_decision") or {}).get("target_cash_pct")
    if dc != fc:
        out.append({"ticker": "target cash %", "draft": str(dc), "final": str(fc)})
    return out


# --------------------------------------------------------------------------- render
def fmt_money(x):
    return "n/a" if x is None else f"${x:,.0f}"


def fmt_number(x, places=2):
    return "n/a" if x is None else f"{x:,.{places}f}"


def fmt_quantity(x):
    if x is None:
        return "n/a"
    try:
        value = float(x)
    except (TypeError, ValueError, OverflowError):
        return html.escape(_cell(x, 40), quote=True) or "n/a"
    if not math.isfinite(value):
        return "n/a"
    return str(int(value)) if value.is_integer() else repr(value)


def _cell(x, n=220):
    return _clip(str(x) if x is not None else "", n)


def render_plan_trades(L, plan, check, targets, sleeve=None):
    order = {tk: i for i, tk in enumerate(plan.get("priority_order", []))}
    position_results = {(str(row.get("account_id") or ""), str(row.get("ticker") or "").upper()): row
                        for row in plan.get("position_results", []) if isinstance(row, dict)}
    trades = sorted(check["trades"], key=lambda t: order.get(t["ticker"], 99))
    L.append("| # | Account | Ticker | Decision | Action | Intent | Observed | Target | After | Gap | Position status | Proposed | Effective | Review horizon | Condition | Value | Fee | Validation | Change reason | Sizing rationale | Decision rationale |")
    L.append("|---|---|---|---|---|---|---:|---:|---:|---:|---|---:|---:|---|---|---:|---:|---|---|---|---|")
    for i, t in enumerate(trades, 1):
        result = position_results.get((str(t.get("account_id") or ""), str(t.get("ticker") or "").upper()), {})
        L.append(f"| {i} | {_cell(t.get('account_id'), 80)} | {t['ticker']}{'' if t.get('is_holding', True) else ' (new)'} | {t.get('decision', '')} | "
                 f"{t['action']} | {t.get('execution_intent', 'legacy')} | {fmt_quantity(result.get('observed_shares'))} | "
                 f"{fmt_quantity(t.get('target_shares'))} | {fmt_quantity(result.get('hypothetical_after_shares'))} | "
                 f"{fmt_quantity(result.get('target_gap_shares'))} | {result.get('position_status', 'unknown')} | "
                 f"{fmt_quantity(t.get('proposed_shares', t.get('shares')))} | {fmt_quantity(t.get('effective_shares', t.get('shares')))} | "
                 f"{_cell(t.get('review_horizon'), 100)} | {_cell(t.get('condition'), 180)} | "
                 f"{fmt_money(t.get('value_usd'))} | {fmt_money(t.get('fee_usd'))} | {t.get('status', 'accepted')} | "
                 f"{_cell(t.get('change_reason'), 180)} | {_cell(t.get('sizing_rationale'), 240)} | {_cell(t.get('rationale'), 300)} |")
    L.append(f"\nPriority order: {' -> '.join(plan.get('priority_order', []))}\n")
    L.append("### Post-trade check (computed by the add-on, not the model)")
    policy = check.get("trade_policy") or {}
    L.append("Trade policy: "
             f"${fmt_number(policy.get('fee_per_order_usd'), 2)} per order; "
             f"${fmt_number(policy.get('min_buy_notional_usd'), 2)} minimum buy; "
             f"${fmt_number(policy.get('min_residual_notional_usd'), 2)} residual guideline.")
    L.append(f"Order fees: **{fmt_money(check.get('fees_usd', 0))}**")
    L.append(f"Ending cash: **{fmt_money(check.get('ending_cash'))} ({fmt_number(check.get('ending_cash_pct'), 1)}%)**")
    risk = check.get("post_trade_risk") or {}
    if risk:
        L.append(f"Post-trade beta (code): **{risk.get('beta_spy')}** | AI look-through **{risk.get('ai_lookthrough_pct')}%** "
                 f"({sleeve_label(sleeve)}) | top 3 **{risk.get('top3_pct')}%** | "
                 f"ETF instrument grouping **{risk.get('core_etf_pct')}%** | "
                 f"non-ETF instrument grouping **{risk.get('non_etf_analysis_pct')}%**")
        L.append("Post-trade stress (code, beta-scaled): " + "; ".join(
            f"{k}: {fmt_money(v['pnl_usd'])} ({v['pnl_pct_of_account']}%)" for k, v in (risk.get("stress") or {}).items()))
        if risk.get("note"):
            L.append(risk["note"])
    stops = [a for a in check.get("post_trade", []) if a.get("downside")]
    if stops:
        L.append("Downside levels: " + "; ".join(
            f"{a['ticker']} ${a['downside']} ({a.get('downside_source')})" for a in stops))
    if check["warnings"]:
        L.append("\nWarnings:\n" + "\n".join(f"- {w}" for w in check["warnings"]))
    tw = approved_target_weights(targets)
    L.append("\n| Ticker | Shares after | Value after | Weight after | Owner-approved target |\n|---|---|---|---|---|")
    for a in check["post_trade"]:
        sh = "" if a["shares_after"] is None else f"{a['shares_after']:g}"
        tg = "dynamic" if a["ticker"] == "cash" else (f"{tw[a['ticker']]}%" if a["ticker"] in tw else "")
        L.append(f"| {a['ticker']}{' (new)' if a['is_new'] else ''} | {sh} | {fmt_money(a['value_after'])} | {a['weight_after_pct']}% | {tg} |")


def render_markdown(as_of, models, stats, reports, macro, calls, draft, debate, final, check_d, check_f, targets,
                    no_llm: bool | None = None) -> str:
    L = []
    acct = stats["account"]
    pol = stats["cash_policy"]
    plan = final or draft
    check = check_f or check_d
    L.append(f"# Fund Manager portfolio report - {as_of}")
    L.append(f"_Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC | fund manager `{models['fm']}` | "
             f"risk team: aggressive `{models['aggressive']}`, conservative `{models['conservative']}`, neutral "
             f"`{models['neutral']}` | prices as of {stats['as_of_prices']} | decision support, not financial advice._\n")
    if models.get("note"):
        L.append(f"_{models['note']}_\n")
    requested_snapshot = (not calls) if no_llm is None else no_llm
    if not plan and requested_snapshot:
        L.append("_LLM step skipped (--no-llm). Quantitative snapshot only._\n")
    elif not plan:
        L.append("_Fund manager response did not produce a schema-valid plan; this run is incomplete._\n")
    else:
        stage = "FINAL (after risk-committee debate)" if final else "DRAFT (no debate run)"
        L.append(f"## Verdict - {stage}\n**{plan.get('headline', '')}**  (confidence: {plan.get('confidence', 'n/a')})\n")
        cd = plan.get("cash_decision") or {}
        L.append("## Cash decision")
        L.append(f"> **Proposed cash: {cd.get('target_cash_pct')}%** (configured safeguard range {pol['min_pct']}-{pol['max_pct']}%, not an owner-approved target; soft default "
                 f"{pol['soft_default_pct']}%) | regime: **{cd.get('regime')}** | post-trade cash: "
                 f"**{fmt_money(check.get('ending_cash'))} ({fmt_number(check.get('ending_cash_pct'), 1)}%)** | current {fmt_number(acct.get('cash_pct'), 1)}%")
        if final and draft:
            L.append(f"> Draft target was {(draft.get('cash_decision') or {}).get('target_cash_pct')}%; risk team views: "
                     + ", ".join(f"{t['role']} {((t['parsed'] or {}).get('cash_view') or {}).get('target_cash_pct')}%"
                                 for t in debate if t.get("round") == max(x['round'] for x in debate)))
        L.append(f"\n{cd.get('rationale', '')}\n")
        if cd.get("regime_signals"):
            L.append("Regime signals: " + "; ".join(cd["regime_signals"]))
        L.append("\n**Deploy cash when:**\n" + "\n".join(f"- {x}" for x in cd.get("deploy_conditions", [])))
        L.append("\n**Raise cash when:**\n" + "\n".join(f"- {x}" for x in cd.get("raise_conditions", [])) + "\n")
        L.append(f"## Diagnosis\n{plan.get('diagnosis', '')}\n")
        L.append(f"## Decision\n{plan.get('decision_summary', '')}\n")
        context = plan.get("decision_context") or {}
        L.append("## Previous review and observed changes")
        if context.get("baseline_status") != "available":
            L.append(f"No eligible completed review baseline is available ({context.get('baseline_status', 'unknown')}).")
        else:
            L.append(f"Prior review: {context.get('prior_report_date')} / {context.get('prior_run_id')}. "
                     "Observed quantity changes do not prove fills.")
            L.append(f"Chronology basis: {context.get('selection_basis', 'unknown')}"
                     + (f" ({context['time_order_uncertainty']})" if context.get("time_order_uncertainty") else "."))
            if context.get("prior_decision_summary"):
                L.append("Prior decision summary: " + _cell(context["prior_decision_summary"], 1500))
            if context.get("prior_objections"):
                L.append("Prior risk committee objections and manager responses:")
                L += [f"- [{row.get('analyst')}] {row.get('accepted')}: {_cell(row.get('point'), 300)} "
                      f"Manager: {_cell(row.get('response'), 300)}" for row in context["prior_objections"]]
            comparisons = context.get("comparisons") or []
            if comparisons:
                L.append("| Account | Ticker | Prior observed | Current observed | Change | Prior advice | Prior intent | Prior validation | Comparison |\n|---|---|---:|---:|---:|---|---|---|---|")
                for row in comparisons:
                    L.append(f"| {row.get('account_id')} | {row.get('ticker')} | {fmt_quantity(row.get('prior_observed_shares'))} | "
                             f"{fmt_quantity(row.get('observed_shares'))} | {fmt_quantity(row.get('quantity_change'))} | "
                             f"{row.get('prior_decision') or 'unknown'} {fmt_quantity(row.get('prior_proposed_shares'))} | "
                             f"{row.get('prior_intent') or 'unknown'} | {row.get('prior_validation_status') or 'unknown'} | "
                             f"{row.get('comparison_status')} |")
        if plan.get("candidate_coverage"):
            L.append("\n## Watchlist candidate coverage")
            L.append("| Ticker | Disposition | Evidence profile | Research freshness | Evidence date | Rationale |\n|---|---|---|---|---|---|")
            for row in plan["candidate_coverage"]:
                L.append(f"| {row.get('ticker')} | {row.get('disposition')} | {row.get('source_profile')} | "
                         f"{row.get('research_status')} | {row.get('evidence_date') or 'unknown'} | {_cell(row.get('rationale'), 250)} |")
        if final:
            L.append("## What changed vs the draft")
            dd = diff_plans(draft, final)
            if dd:
                L.append("| Item | Draft | Final |\n|---|---|---|")
                L += [f"| {x['ticker']} | {x['draft']} | {x['final']} |" for x in dd]
            else:
                L.append("_No change to trades or cash target._")
            if final.get("changes_vs_draft"):
                L.append("\nManager's explanation:")
                L += [f"- **{c['item']}**: {c['draft']} -> {c['final']}. {c['reason']}" for c in final["changes_vs_draft"]]
            if final.get("debate_takeaways"):
                L.append("\nDebate points and the manager's response:")
                L += [f"- [{t['analyst']}] {t['point']} - **{t['accepted']}**: {t['response']}" for t in final["debate_takeaways"]]
            L.append("")
        L.append("## Final trades (account-scoped)" if final else "## Trades (account-scoped)")
        render_plan_trades(L, plan, check, targets, (stats.get("risk_policy") or {}).get("ai_sleeve"))
        if plan.get("swaps_considered"):
            L.append("\n## Swaps considered (holdings -> watchlist)")
            L.append("| From | To | Verdict | Reason |\n|---|---|---|---|")
            L += [f"| {s['from']} | {s['to']} | {s['verdict']} | {_cell(s['reason'], 300)} |" for s in plan["swaps_considered"]]
        cp = plan.get("cash_plan", {})
        L.append(f"\n## Where the freed cash goes\n{cp.get('summary', '')}")
        for dep in cp.get("deployments", []):
            L.append(f"- {fmt_money(dep.get('amount_usd'))} -> {dep.get('use')} (when: {dep.get('condition')})")
        L.append("\n## Key risks")
        L += [f"- **[{r.get('severity')}] {r.get('risk')}** - {r.get('detail')}" for r in plan.get("key_risks", [])]
        L.append("\n## Correlation clusters (manager view)")
        L += [f"- **{c.get('name')}**: {', '.join(c.get('tickers', []))} - {c.get('comment')}" for c in plan.get("correlation_clusters", [])]
        L.append("\n## Stops and levels\n| Ticker | Stop / reassess | Add / reclaim | Note |\n|---|---|---|---|")
        L += [f"| {lv.get('ticker')} | {lv.get('stop_or_reassess') or ''} | {lv.get('add_or_reclaim') or ''} | {_cell(lv.get('note'), 300)} |"
              for lv in plan.get("levels", [])]
        L.append("\n## What would change my mind")
        L += [f"- {x}" for x in plan.get("what_would_change_my_mind", [])]
        if plan.get("data_gaps"):
            L.append("\n## Data gaps")
            L += [f"- {x}" for x in plan["data_gaps"]]

    if debate:
        L.append("\n---\n## Portfolio risk committee debate")
        for t in debate:
            p = t.get("parsed") or {}
            L.append(f"\n### Round {t['round']} - {t['role'].capitalize()} (`{t['model']}`)")
            if not p:
                L.append(t.get("content") or "")
                continue
            L.append(f"**Stance:** {p.get('stance_summary', '')}\n")
            cv = p.get("cash_view") or {}
            L.append(f"**Cash view:** {cv.get('target_cash_pct')}% - {cv.get('rationale', '')}\n")
            L += [f"- {k}" for k in p.get("key_points", [])]
            ch = [c for c in p.get("proposed_changes", []) if c.get("action") != "NO_CHANGE"]
            if ch:
                L.append("\nProposed changes: " + "; ".join(f"{c['action']} {c['shares']} {c['ticker']} ({_cell(c['reason'], 160)})" for c in ch))
            if p.get("rebuttals"):
                L.append("\nRebuttals: " + " / ".join(p["rebuttals"]))
        if draft and final:
            L.append("\n### Draft plan trades (before debate)")
            L.append("| Ticker | Action | Shares | Decision |\n|---|---|---|---|")
            L += [f"| {t['ticker']} | {t['action']} | {t['shares']} | {t.get('decision', '')} |" for t in check_d["trades"]]
            L.append(f"\nDraft headline: {draft.get('headline', '')} | draft ending cash {fmt_money(check_d['ending_cash'])} ({check_d['ending_cash_pct']}%)")

    # Compact instrument research provenance, without old portfolio-aware sizing advice.
    L.append("\n---\n## Instrument research coverage")
    fin_map = {t["ticker"]: t for t in (check["trades"] if check else [])}
    L.append("| Ticker | Profile | Outlook | Evidence date | Thesis / evidence summary | Fund manager decision |")
    L.append("|---|---|---|---|---|---|")
    for tk, r in reports.items():
        brief = r.get("research_brief") or {}
        legacy = r.get("legacy_evidence") or {}
        fm = fin_map.get(tk)
        fm_txt = f"{fm['action']} {fmt_quantity(fm.get('effective_shares'))} ({fm.get('execution_intent', 'legacy')})" if fm else "No proposal"
        summary = brief.get("thesis") or "Legacy instrument evidence only; downstream sizing advice excluded."
        if not brief and legacy:
            summary = "Bull: " + _gist_debater(legacy.get("bull", "")) + "; Bear: " + _gist_debater(legacy.get("bear", ""))
        L.append(f"| {tk} | {r.get('source_status', 'unknown')} | {brief.get('outlook', 'legacy / unknown')} | "
                 f"{r.get('analysis_date') or 'unknown'} | {_cell(summary, 500)} | {fm_txt} |")

    # quant appendix
    L.append("\n---\n## Appendix A - Portfolio snapshot")
    L.append(f"Total {fmt_money(acct['total_value'])} | invested {fmt_money(acct['invested'])} | cash "
             f"{fmt_money(acct['cash'])} ({acct['cash_pct']}%) | unrealized P&L {fmt_money(acct['unrealized_pnl'])}\n")
    if stats.get("accounts"):
        L.append("Accounts: " + "; ".join(
            f"{_cell(a.get('label') or a.get('account_id'), 100)} ({_cell(a.get('broker'), 40)}): "
            f"cash {fmt_money(a.get('cash'))}; "
            + ", ".join(f"{p.get('ticker')} {p.get('quantity', 0):g} shares"
                          f" at avg cost {fmt_number(p.get('average_price'))}"
                          for p in a.get("positions", []))
            for a in stats["accounts"]))
    L.append("| Ticker | Shares | Avg cost | Price | Value | Weight | P&L % | 1m % | 3m % | vs SMA200 | Vol % | Beta 1y / 2y | Corr SPY 1y / 2y | Theme | Agent rating |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(stats["positions"], key=lambda r: -(r["weight_pct"] or 0)):
        L.append(f"| {r['ticker']} | {r['quantity']:g} | {fmt_number(r['avg_cost'])} | {fmt_number(r['price'])} | "
                 f"{fmt_money(r['market_value'])} | {fmt_number(r['weight_pct'], 1)}% | {fmt_number(r['unrealized_pnl_pct'], 1)} | "
                 f"{r.get('ret_1m_pct', '')} | {r.get('ret_3m_pct', '')} | {r.get('vs_sma200_pct', '')}% | {r.get('ann_vol_pct', '')} | "
                 f"{r.get('beta_1y', '')} / {r.get('beta_2y', '')}{' ⚠' if r.get('beta_unstable') else ''} | "
                 f"{r.get('corr_spy_1y', '')} / {r.get('corr_spy_2y', '')} | {r['theme']} | "
                 f"{reports.get(r['ticker'], {}).get('pm_rating', 'n/a')} |")
    rk = stats["risk"]
    if stats["account"].get("whole_book_available"):
        L.append(f"\n**Risk:** portfolio vol {rk['portfolio_ann_vol_pct']}%/yr (SPY {rk['spy_ann_vol_pct']}%), beta "
                 f"{rk['portfolio_beta_spy_1y']} (1y) / {rk['portfolio_beta_spy_2y']} (2y), 1y max drawdown at current weights "
                 f"{rk['max_drawdown_1y_current_weights_pct']}%, 1-day 95% VaR {fmt_money(rk['var95_1d_usd'])}.")
        L.append("Risk contribution: " + ", ".join(f"{k} {v}%" for k, v in rk["risk_contribution_pct"].items()))
        L.append("\n**Stress** (beta-scaled uses the higher of 1y/2y beta): " + "; ".join(
            f"{k}: {fmt_money(v['pnl_usd'])} ({v['pnl_pct_of_account']}%)" + (f" [{v['window']}, SPY {v['spy_move_pct']}%]" if 'window' in v else "")
            for k, v in stats["stress"].items()))
    else:
        L.append("\n**Risk:** cash-inclusive whole-book weights, volatility, VaR and stress are unavailable because USD cash or a holding quote is unknown.")
    c = stats["concentration"]
    L.append(f"\n**Concentration ({c.get('basis', 'whole book')}):** effective positions {c['effective_positions']}, top 3 "
             + ", ".join(f"{t['ticker']} {t['weight_pct']}%" for t in c["top3"])
             + ". Buckets: " + ", ".join(f"{k} {v}%" for k, v in c["by_bucket_pct"].items()))
    L.append(f"\n**Correlation clusters (stocks linked by pairwise corr >= {stats['correlation_threshold']}, SPY excluded):** " + (
        "; ".join(f"{', '.join(g['tickers'])} (avg {g['avg_pairwise_corr']})" for g in stats["correlation_clusters"]) or "none"))
    def _fmt_regime(k, v):
        if isinstance(v, dict) and "value" in v:
            flag = " STALE" if v.get("stale") else ""
            yoy = f", YoY {v['yoy_pct']}%" if v.get("yoy_pct") is not None else ""
            return f"{k} {v['value']} ({v.get('date')}, age {v.get('age_days')}d{yoy}{flag})"
        return f"{k} {v}"
    L.append("\n**Market regime:** " + ", ".join(
        _fmt_regime(k, v) for k, v in stats["regime"].items() if k != "agent_ratings"))
    L.append("Agent ratings: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in stats["regime"].get("agent_ratings", {}).items()))
    if stats.get("data_checks"):
        L.append("\n**Data checks:**\n" + "\n".join(f"- {x}" for x in stats["data_checks"]))
    corr = pd.DataFrame(stats["correlation_matrix"])
    L.append("\n### Correlation matrix (1y daily returns)\n")
    L.append("| | " + " | ".join(corr.columns) + " |")
    L.append("|---" * (len(corr.columns) + 1) + "|")
    for idx, row in corr.iterrows():
        L.append(f"| {idx} | " + " | ".join(f"{v:.2f}" for v in row.values) + " |")
    if stats.get("target_drift"):
        L.append("\n### Drift vs guidance targets\n| Ticker | Current | Target | Drift | Shares to target |\n|---|---|---|---|---|")
        for x in stats["target_drift"]:
            L.append(f"| {x['ticker']} | {x['current_pct']}% | {x['target_pct']}{'%' if isinstance(x['target_pct'], (int, float)) else ''} | "
                     f"{x['drift_pct']:+}% | {x.get('shares_to_target', '')} |")
    if stats.get("watchlist"):
        L.append("\n### Watchlist candidates (not held)")
        L.append(f"| Ticker | Sector | Type | Price | 1m % | 3m % | 1y % | vs SMA200 | Vol % | Beta 1y | Corr to book | Avg corr to holdings | Vol change +3% from cash (pp) | Vol change swap 3% out of {stats.get('watchlist_swap_source')} (pp) | Agent rating |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for w in stats["watchlist"]:
            swap = next((v for k, v in w.items() if k.startswith("port_vol_change_pp_swap")), "")
            L.append(f"| {w['ticker']} | {w.get('sector') or ''} | {w.get('type') or ''} | {w.get('price') or 0:.2f} | "
                     f"{w.get('ret_1m_pct', '')} | {w.get('ret_3m_pct', '')} | {w.get('ret_1y_pct', '')} | {w.get('vs_sma200_pct', '')} | "
                     f"{w.get('ann_vol_pct', '')} | {w.get('beta_1y', '')} | {w.get('corr_to_book_1y', '')} | "
                     f"{w.get('avg_corr_to_holdings_1y', '')} | {w.get('port_vol_change_pp_add3pct_from_cash', '')} | {swap} | "
                     f"{w.get('agent_rating') or 'no report'} |")
    if macro:
        L.append("\n### Macro (FRED)")
        for k, v in macro.items():
            if not isinstance(v, dict) or "value" not in v:
                if k == "error":
                    L.append(f"- FRED unavailable: {v}")
                continue
            extra = f", 1y ago {v['value_1y_ago']}" if "value_1y_ago" in v else ""
            extra += f", YoY {v['yoy_pct']}%" if "yoy_pct" in v else ""
            extra += f", as_of {v['as_of']}" if v.get("as_of") else ""
            extra += f", vintage {v['vintage']}" if v.get("vintage") else ""
            extra += f", age {v['age_days']}d" if "age_days" in v else ""
            extra += " STALE" if v.get("stale") else ""
            L.append(f"- {k}: {v['value']} ({v['date']}{extra})")
    L.append("\n## Appendix B - Source agent reports")
    L.append("Ticker report freshness (seven calendar days or less is current/reused; older is stale):")
    for tk, source in stats.get("report_sources", {}).items():
        L.append(f"- {tk}: {source.get('status')} ({source.get('source_date') or 'date unavailable'}, "
                 f"age {source.get('age_days') if source.get('age_days') is not None else 'unknown'}d)")
    scout_source = stats.get("scout_source") or {"status": "missing"}
    L.append(f"Theme scout: {scout_source.get('status')} ({scout_source.get('date') or 'no dated report'}, "
             f"age {scout_source.get('age_days') if scout_source.get('age_days') is not None else 'unknown'}d)")
    for tk, r in reports.items():
        L.append(f"- {tk}: {r['pm_rating']} (trader {r['trader_action']}), analysis date {r['analysis_date']}, `logs/reports/{r['report_dir']}`")
    if calls:
        tot_cost = sum((c.get("usage") or {}).get("cost") or 0 for c in calls)
        tot_s = sum(c.get("seconds") or 0 for c in calls)
        L.append("\n## Appendix C - LLM calls")
        L.append("| Step | Model | Mode | Seconds | Tokens in / out | Cost (USD) |\n|---|---|---|---|---|---|")
        for c in calls:
            u = c.get("usage") or {}
            L.append(f"| {c['label']} | {c.get('model_req', c.get('model'))} | {c['mode']} | {c['seconds']} | "
                     f"{u.get('prompt_tokens')} / {u.get('completion_tokens')} | {u.get('cost', 'n/a')} |")
        L.append(f"| **Total** | | | {tot_s:.0f} | | {tot_cost:.4f} |")
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description="TradingAgents fund manager add-on")
    ap.add_argument("--date", default=datetime.now().strftime("%Y-%m-%d"), help="decision date (output folder)")
    ap.add_argument("--book", default=str(DATA_ROOT / "my_book.json"))
    ap.add_argument("--targets", default=str(DATA_ROOT / "targets.json"))
    ap.add_argument("--watchlist", default=str(DATA_ROOT / "watchlist.json"))
    ap.add_argument("--no-watchlist", action="store_true")
    ap.add_argument("--themes", default=str(ADDON_DIR / "themes.json"))
    ap.add_argument("--reports-dir", default=str(DATA_ROOT / "logs" / "reports"))
    ap.add_argument("--out-dir", default=str(DATA_ROOT / "fund_manager"))
    ap.add_argument("--since", default=None, help="only use reports generated on/after YYYY-MM-DD (UTC)")
    ap.add_argument("--model", default=None, help="fund manager model; omit to use addons/agent_config.json")
    ap.add_argument("--aggressive-model", default=None)
    ap.add_argument("--neutral-model", default=None,
                    help="must differ from the fund manager; omit to use agent_config.json")
    ap.add_argument("--conservative-model", default=None,
                    help="conservative risk model; omit to use addons/agent_config.json")
    ap.add_argument("--allow-opus", action="store_true",
                    help="also permit an Opus model on the fund manager, aggressive, or neutral seat")
    ap.add_argument("--risk-rounds", type=int, default=1, help="risk committee rounds (0 = no debate)")
    ap.add_argument("--reasoning-effort", default=None,
                    help="fund manager effort: low|medium|high|none; omit to use agent_config.json")
    ap.add_argument("--analyst-effort", default=None, help="risk analysts effort: low|medium|high|none")
    ap.add_argument("--cash-min", type=float, default=None)
    ap.add_argument("--cash-max", type=float, default=None)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--analyst-max-tokens", type=int, default=None)
    ap.add_argument("--max-report-chars", type=int, default=6000, help="per-section cap for agent text")
    ap.add_argument("--include-risk", action="store_true", help="also feed the per-stock risk-debate notes")
    ap.add_argument("--corr-threshold", type=float, default=0.5)
    ap.add_argument("--no-macro", action="store_true")
    ap.add_argument("--context-file", default="", help="markdown appended to the fund-manager prompt")
    ap.add_argument("--no-llm", action="store_true", help="quant snapshot only, no model call")
    args = ap.parse_args()

    raw_book = load_json(Path(args.book))
    if not raw_book:
        log(f"book not found: {args.book}")
        return 2
    try:
        book = normalize_book(raw_book)
    except PortfolioBookError as exc:
        log(f"invalid portfolio book: {exc}")
        return 2
    targets = load_json(Path(args.targets)) or {}
    try:
        trade_policy = parse_trade_policy(targets)
    except TradePolicyError as exc:
        log(f"invalid trade policy: {exc}")
        return 2
    themes = load_json(Path(args.themes), {"themes": {}, "buckets": {}})
    tickers = [p["ticker"] for p in book["positions"]]
    cp = targets.get("cash_policy") or {}
    guidance = approved_portfolio_guidance(targets)
    cash_policy = {"min_pct": 0 if guidance else (args.cash_min if args.cash_min is not None else cp.get("min_pct", 5)),
                   "max_pct": 100 if guidance else (args.cash_max if args.cash_max is not None else cp.get("max_pct", 35)),
                   "soft_default_pct": (guidance or {}).get("cash_reference_pct", cp.get("soft_default_pct", 12)),
                   "portfolio_guidance": guidance,
                   "note": (f"The approved {guidance['cash_reference_pct']:g}/{guidance['long_term_pct']:g}/"
                            f"{guidance['swing_pct']:g} mix is a flexible guideline. Cash below "
                            f"{guidance['cash_reference_pct']:g}%, including zero, is allowed.")
                   if guidance else "Configured operating safeguard, not an owner-approved allocation target. The fund manager proposes cash each run inside this range."}
    watchlist = [] if args.no_watchlist else load_watchlist(Path(args.watchlist), tickers)
    wl_tk = [c["ticker"] for c in watchlist]
    scout_report = load_scout_report(Path(args.watchlist).parent / "theme_scout", args.date)
    log(f"theme scout: {scout_report['status']}" +
        (f" ({scout_report.get('date')}, {scout_report.get('age_days')} days old)" if scout_report.get("date") else ""))

    found = find_latest_reports(Path(args.reports_dir), tickers, args.since)
    # candidates always use their latest existing report, however old (flagged with its analysis date)
    found.update(find_latest_reports(Path(args.reports_dir), wl_tk, None))
    missing = [t for t in tickers if t not in found]
    log(f"holdings: reports for {len(tickers) - len(missing)}/{len(tickers)}" + (f"; missing: {', '.join(missing)}" if missing else ""))
    if watchlist:
        have = [t for t in wl_tk if t in found]
        log(f"watchlist: {len(watchlist)} candidates, {len(have)} with agent reports" + (f" ({', '.join(have)})" if have else ""))
    reports = {tk: parse_report(tk, found[tk], args.include_risk, args.max_report_chars) for tk in tickers + wl_tk if tk in found}

    log("downloading ~2y daily prices from yfinance ...")
    close = fetch_prices_with_regime(tickers + wl_tk, args.date)
    quotes = live_quotes(tickers + wl_tk, close, args.date)
    meta = ticker_meta(tickers)
    macro = None
    if not args.no_macro:
        log("FRED macro snapshot ...")
        macro = fred_snapshot(args.date)
    stats = build_stats(book, close, quotes, themes, targets, meta, args.corr_threshold, watchlist, reports, macro, cash_policy, args.date)
    stats["trade_policy"] = trade_policy
    stats["scout_source"] = {key: scout_report.get(key) for key in
                             ("status", "date", "age_days", "generated_utc") if scout_report.get(key) is not None}
    if scout_report["status"] == "missing":
        stats["data_checks"].append("No dated theme scout report is available for this review")
    elif scout_report["status"] == "stale":
        stats["data_checks"].append(f"Theme scout report is stale: {scout_report['date']} ({scout_report['age_days']} days old)")
    elif scout_report["status"] == "reused":
        stats["data_checks"].append(f"Reusing theme scout report from {scout_report['date']} ({scout_report['age_days']} days old)")
    elif scout_report["status"] == "unavailable":
        stats["data_checks"].append(scout_report.get("error") or "Theme scout report is unavailable")
    acct = stats["account"]
    log(f"account {fmt_money(acct['total_value'])} (cash {fmt_number(acct['cash_pct'], 1)}%), vol {stats['risk']['portfolio_ann_vol_pct']}%, "
        f"beta {stats['risk']['portfolio_beta_spy_1y']} (1y) / {stats['risk']['portfolio_beta_spy_2y']} (2y)")
    for msg in stats["data_checks"]:
        log(f"  data check: {msg}")

    run_started_utc = datetime.now(timezone.utc)
    run_id = run_started_utc.astimezone(ZoneInfo("America/New_York")).strftime("%H%M%S") + "_" + uuid.uuid4().hex[:6]
    out_dir = Path(args.out_dir) / args.date / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    pre = "snapshot_" if args.no_llm else ""
    prior = previous_review(Path(args.out_dir), args.date, run_id, run_started_utc)
    prior_path, prior_report = prior if prior else (None, None)
    decision_context = build_decision_context(book, prior_path, prior_report, reports)
    context = build_context(book, targets, stats, reports, macro, args.date, scout_report, decision_context)
    if args.context_file:
        extra_path = Path(args.context_file)
        if not extra_path.is_file():
            log(f"context file missing: {extra_path}")
            return 2
        extra = extra_path.read_text(encoding="utf-8")
        context += ("\n\n## Theme scout ranking\n"
                    "This ranking covers the whole book and the names in scope. "
                    "Rank 1 is the strongest. A holding marked trim is a weak position. "
                    "Only the listed candidates are in scope for new buys.\n\n" + extra)
    plan = _apply_cli_overrides(agent_plan_from_config(), args)
    fm_spec = plan["fm_manager"]
    (out_dir / f"{pre}prompt.md").write_text(fm_spec["system"] + "\n\n" + context, encoding="utf-8")
    (out_dir / f"{pre}portfolio_stats.json").write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8")

    args.model = fm_spec["model"]
    args.aggressive_model = plan["fm_aggressive"]["model"]
    args.conservative_model = plan["fm_conservative"]["model"]
    args.neutral_model = plan["fm_neutral"]["model"]
    log("agent config: " + ", ".join(
        f"{name}={plan[key]['model']} effort={plan[key]['effort']} max_tokens={plan[key]['max_tokens']}"
        for name, key in (("fm", "fm_manager"), ("aggressive", "fm_aggressive"),
                          ("conservative", "fm_conservative"), ("neutral", "fm_neutral"))))
    models = {"fm": args.model, "aggressive": args.aggressive_model, "conservative": args.conservative_model,
              "neutral": args.neutral_model,
              "note": "Models, effort, and system prompts come from addons/agent_config.json. "
                      "Every seat uses the model saved in that file, including conservative. "
                      "Opus on a non-conservative seat is a warning, not a block. Neutral is kept different from the fund manager."}
    eff = lambda e: None if e in (None, "none") else e  # noqa: E731
    calls, draft, debate, final, check_d, check_f = [], None, [], None, None, None
    review_outcome = "snapshot" if args.no_llm else "complete"
    incomplete_stage = incomplete_error = None
    attempt_path = out_dir / "response_attempts.jsonl"
    if not args.no_llm:
        stage = "draft"
        try:
            log(f"[1/3] fund manager DRAFT ({fm_spec['model']}, prompt ~{len(context) // 4:,} tokens) ...")
            r = call_llm(fm_spec["model"], fm_spec["system"], context + "\n\n## Task\nWrite your DRAFT whole-portfolio plan. Every holding must "
                         "appear exactly once in `trades` (HOLD 0 if unchanged); add watchlist buys only if justified.",
                         DRAFT_SCHEMA, "fund_manager_draft_v2", fm_spec["max_tokens"], eff(fm_spec["effort"]), "fm/draft",
                         fm_spec.get("temperature"), attempt_path)
            r["model_req"] = args.model
            calls.append(r)
            candidate_draft = r["parsed"]
            if candidate_draft is None:
                raise RuntimeError("no response passed structured schema validation; raw response was preserved")
            candidate_draft["decision_context"] = decision_context
            try:
                candidate_check_d = validate_candidate(candidate_draft, stats, r["label"], attempt_path,
                                                       r.get("attempt_id"))
            except Exception as exc:
                raise RuntimeError(f"draft failed deterministic trade validation: {exc}") from exc
            candidate_draft["position_results"] = attach_position_results(candidate_draft, stats, candidate_check_d)
            draft, check_d = candidate_draft, candidate_check_d
            if args.risk_rounds > 0:
                stage = "risk_debate"
                log(f"[2/3] risk committee debate, {args.risk_rounds} round(s) ...")
                debate = []
                run_debate(context, {**draft, "_post_trade_check": check_d}, plan,
                            args.risk_rounds, args.date, attempt_path, debate)
                stage = "final"
                log("[3/3] fund manager FINAL ...")
                deb_txt = "\n\n".join(f"[Round {t['round']}] {t['role'].upper()} ({t['model']}):\n"
                                          + json.dumps(t["parsed"] or t["content"], indent=1) for t in debate)
                user = (context + "\n\n## Your DRAFT plan\n" + json.dumps(draft, indent=1)
                        + "\n\n## Post-trade check of the draft (computed)\n" + json.dumps(check_d, indent=1)
                        + "\n\n## Portfolio risk committee debate\n" + deb_txt
                        + "\n\n## Task\nIssue the FINAL whole-portfolio plan. Weigh each analyst's points on their merits "
                          "(do not just average), revisit the cash target, and list every change vs the draft with the reason "
                          "in `changes_vs_draft` (empty list if none). Summarise how you treated the key debate points in "
                          "`debate_takeaways`. Every holding must appear exactly once in `trades`.")
                r = call_llm(fm_spec["model"], fm_spec["system"], user, FINAL_SCHEMA, "fund_manager_final_v2",
                             fm_spec["max_tokens"], eff(fm_spec["effort"]), "fm/final", fm_spec.get("temperature"), attempt_path)
                r["model_req"] = args.model
                calls.append(r)
                candidate_final = r["parsed"]
                if candidate_final is None:
                    raise RuntimeError("final review returned no response passing structured schema validation; raw response was preserved")
                candidate_final["decision_context"] = decision_context
                try:
                    candidate_check_f = validate_candidate(candidate_final, stats, r["label"], attempt_path, r.get("attempt_id"))
                except Exception as exc:
                    raise RuntimeError(f"final plan failed deterministic trade validation: {exc}") from exc
                candidate_final["position_results"] = attach_position_results(candidate_final, stats, candidate_check_f)
                final, check_f = candidate_final, candidate_check_f
        except Exception as exc:  # Save all completed evidence, then fail the runner honestly.
            review_outcome = "incomplete"
            incomplete_stage = stage
            incomplete_error = str(exc)[:1000]
            log(f"fund manager review incomplete at {stage}: {incomplete_error}")

    md = render_markdown(args.date, models, stats, reports, macro, calls, draft, debate, final,
                         check_d, check_f, targets, no_llm=args.no_llm)
    if review_outcome == "incomplete":
        md += f"\n\n## Review status\n\n**INCOMPLETE** at `{incomplete_stage}`: {incomplete_error}\n"
        for output in _unvalidated_outputs(attempt_path):
            md += f"\n### Unvalidated model output — {output.get('label')} ({output.get('mode')})\n\n{output['content']}\n"
    elif review_outcome == "snapshot":
        pass  # render_markdown labels intentional --no-llm snapshots.
    stem = "portfolio_snapshot" if args.no_llm else "portfolio_report"
    (out_dir / f"{stem}.md").write_text(md, encoding="utf-8")
    payload = {"date": args.date, "run_id": run_id, "models": models,
               "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "reports": {tk: {k: r.get(k) for k in
                                ("ticker", "report_dir", "analysis_date", "generated_utc", "source_status",
                                 "research_brief", "legacy_evidence")}
                           for tk, r in reports.items()},
               "stats": stats, "macro": macro, "decision_context": decision_context,
               "candidate_coverage": (final or draft or {}).get("candidate_coverage", []),
               "position_results": (final or draft or {}).get("position_results", []),
               "draft": draft, "draft_check": check_d, "debate": debate,
               "final": final, "final_check": check_f, "diff_vs_draft": diff_plans(draft, final),
               "llm_calls": [{k: v for k, v in c.items() if k not in ("content", "parsed")} for c in calls],
               "raw_text_fallbacks": [c["content"] for c in calls if c.get("parsed") is None and c.get("content")],
               "review_outcome": review_outcome, "incomplete_stage": incomplete_stage,
               "incomplete_error": incomplete_error,
               "unvalidated_outputs": _unvalidated_outputs(attempt_path),
               "response_attempts": _attempt_summaries(attempt_path)}
    (out_dir / f"{stem}.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    latest = {"date": args.date, "run_id": run_id, "path": f"{args.date}/{run_id}",
              "kind": "snapshot" if args.no_llm else "report",
              "generated_utc": payload["generated_utc"]}
    (Path(args.out_dir) / "latest.json").write_text(json.dumps(latest, indent=2), encoding="utf-8")

    print("\n" + "=" * 70)
    print(f"FUND MANAGER - {args.date}   account {fmt_money(acct['total_value'])}")
    plan, chk = (final, check_f) if final else (draft, check_d)
    if plan and chk:
        print(("FINAL: " if final else "DRAFT: ") + plan.get("headline", ""))
        cd = plan.get("cash_decision") or {}
        print(f"  target cash {cd.get('target_cash_pct')}% ({cd.get('regime')}), post-trade cash ~{fmt_money(chk.get('ending_cash'))} ({fmt_number(chk.get('ending_cash_pct'), 1)}%)")
        order = {tk: i for i, tk in enumerate(plan.get("priority_order", []))}
        for t in sorted(chk["trades"], key=lambda t: order.get(t["ticker"], 99)):
            if t["action"] != "HOLD" and t["shares"]:
                print(f"  {t['action']:4s} {t['shares']:>6g} {t['ticker']:6s} ~{fmt_money(t.get('value_usd')):>9s}  ({t.get('decision', '')})")
        for d in diff_plans(draft, final):
            print(f"  changed vs draft: {d['ticker']}: {d['draft']} -> {d['final']}")
        risk = chk.get("post_trade_risk") or {}
        if risk:
            print(f"  post-trade beta {risk.get('beta_spy')} | AI look-through {risk.get('ai_lookthrough_pct')}% | top 3 {risk.get('top3_pct')}% | core ETF {risk.get('core_etf_pct')}% ({risk.get('core_etf_status')})")
        for w in chk["warnings"]:
            print(f"  ! {w}")
    if calls:
        print(f"  LLM calls {len(calls)}, ~{sum(c.get('seconds') or 0 for c in calls) / 60:.1f} min, "
              f"cost ~${sum((c.get('usage') or {}).get('cost') or 0 for c in calls):.2f}")
    print(f"report: {out_dir / (stem + '.md')}")
    print("=" * 70)
    return 1 if review_outcome == "incomplete" else 0


if __name__ == "__main__":
    sys.exit(main())
