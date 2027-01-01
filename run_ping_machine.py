#!/usr/bin/env python3
"""Ping Machine: public-web monitoring runner for GitHub Actions."""

from __future__ import annotations

import datetime as dt
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

from google import genai
from google.genai import types

PACIFIC = ZoneInfo("America/Los_Angeles")
# Verify the live model name in Google AI Studio if this default changes.
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
MAX_OUTPUT_TOKENS = 2048
REQUEST_TIMEOUT_SEC = 25
MAX_CHARS_PER_SOURCE = 8000

# Replace or add only public URLs you want to monitor.
# Use lang="es" or lang="ko" to flag Spanish/Korean sources for translation.
WATCHLIST: list[dict[str, str]] = [
    {
        "name": "FRED Effective Federal Funds Rate (CSV)",
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFF",
        "lang": "en",
        "notes": "Example public economic series. Swap in your own watchlist.",
    },
    # Example Spanish public source (replace with a real URL you monitor):
    # {
    #     "name": "Ejemplo listado publico (ES)",
    #     "url": "https://example.org/listado-es",
    #     "lang": "es",
    #     "notes": "Public Spanish-language listing to translate to English.",
    # },
    # Example Korean public source (replace with a real URL you monitor):
    # {
    #     "name": "예시 공개 목록 (KO)",
    #     "url": "https://example.org/list-ko",
    #     "lang": "ko",
    #     "notes": "Public Korean-language listing to translate to English.",
    # },
]


def detect_pass(now_pt: dt.datetime, event_name: str) -> str | None:
    """Return pass slug for this trigger, or None on duplicate DST hour."""
    if event_name == "workflow_dispatch":
        return "manual"
    # 11:00 a.m. Pacific daily run
    if now_pt.hour == 11 and now_pt.minute < 30:
        return "daily_1100"
    # 1:30 p.m. Pacific weekday close pass
    if now_pt.weekday() < 5 and now_pt.hour == 13 and 15 <= now_pt.minute < 55:
        return "close_1330"
    return None


def fetch_watchlist(items: list[dict[str, str]]) -> tuple[list[dict], dict[str, int]]:
    """Fetch public URLs and separate HTTP/network errors from empty data."""
    results: list[dict] = []
    health = {
        "total": len(items),
        "ok": 0,
        "empty": 0,
        "http_403": 0,
        "http_429": 0,
        "http_error": 0,
        "timeout": 0,
        "network_error": 0,
    }
    headers = {"User-Agent": "PingMachine/1.0 (+public-web-monitor)"}

    for item in items:
        url = item["url"]
        entry = {
            "name": item["name"],
            "url": url,
            "lang": item.get("lang", "en"),
            "notes": item.get("notes", ""),
            "status": "unknown",
            "http_code": None,
            "error": None,
            "chars": 0,
            "excerpt": "",
        }
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SEC) as resp:
                code = getattr(resp, "status", 200)
                body = resp.read().decode("utf-8", errors="replace").strip()
                entry["http_code"] = code
                non_empty_lines = [ln for ln in body.splitlines() if ln.strip()]
                if not body or (url.lower().endswith(".csv") and len(non_empty_lines) <= 1):
                    entry["status"] = "empty"
                    health["empty"] += 1
                else:
                    entry["status"] = "ok"
                    entry["chars"] = len(body)
                    entry["excerpt"] = body[:MAX_CHARS_PER_SOURCE]
                    health["ok"] += 1
        except urllib.error.HTTPError as exc:
            entry["http_code"] = exc.code
            entry["error"] = f"HTTP {exc.code}: {exc.reason}"
            if exc.code == 403:
                entry["status"] = "http_403"
                health["http_403"] += 1
            elif exc.code == 429:
                entry["status"] = "http_429"
                health["http_429"] += 1
            else:
                entry["status"] = "http_error"
                health["http_error"] += 1
        except TimeoutError:
            entry["status"] = "timeout"
            entry["error"] = f"Timed out after {REQUEST_TIMEOUT_SEC}s"
            health["timeout"] += 1
        except urllib.error.URLError as exc:
            reason_text = str(exc.reason).lower()
            if "timed out" in reason_text:
                entry["status"] = "timeout"
                health["timeout"] += 1
            else:
                entry["status"] = "network_error"
                health["network_error"] += 1
            entry["error"] = str(exc.reason)
        results.append(entry)

    return results, health


def _is_retryable(err: Exception) -> bool:
    text = str(err).lower()
    return any(tok in text for tok in ("429", "500", "502", "503", "504", "resource_exhausted", "unavailable", "rate limit"))


def run_stage1_gemini(
    api_key: str,
    model: str,
    pass_name: str,
    now_pt: dt.datetime,
    results: list[dict],
    health: dict[str, int],
) -> str:
    """Draft flagged pings in Markdown with English translations upfront."""
    client = genai.Client(api_key=api_key)
    prompt = (
        "You are drafting a read-only Ping Machine monitoring report.\n"
        "Definitions:\n"
        "- A 'ping' is a flagged report item for human/agent review, NOT a push notification.\n"
        "Rules:\n"
        "1. Translate any Spanish (lang=es) or Korean (lang=ko) listing into clear English first, "
        "tagging it upfront as `[Source: <name> | Lang: es->en]` or `[Source: <name> | Lang: ko->en]`.\n"
        "2. For every flagged ping, include the direct source URL from the data below.\n"
        "3. Report fetch errors (403, 429, timeout, network) separately from empty/zero-result responses. "
        "Never invent missing values.\n"
        "4. Keep the report concise and scannable in Markdown with a '## Flagged pings' section.\n\n"
        f"Timestamp (Pacific): {now_pt.strftime('%Y-%m-%d %H:%M %Z')}\n"
        f"Pass: {pass_name}\n"
        f"Source Health: {json.dumps(health)}\n\n"
        f"Fetched Sources:\n{json.dumps(results, ensure_ascii=False)}"
    )

    config = types.GenerateContentConfig(
        max_output_tokens=MAX_OUTPUT_TOKENS,
    )
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=prompt,
                config=config,
            )
            return (resp.text or "").strip() or "_Gemini returned an empty response._"
        except Exception as exc:
            last_err = exc
            if attempt < 2 and _is_retryable(exc):
                wait = 2 ** (attempt + 1)
                print(f"Stage 1 retry {attempt + 1} in {wait}s: {exc}")
                time.sleep(wait)
                continue
            raise
    raise RuntimeError(f"Stage 1 failed: {last_err}")


def run_stage2_reviewer(draft_md: str, api_key: str, api_url: str, model: str) -> str:
    """Optional Stage 2 review using an OpenAI-compatible HTTP endpoint."""
    payload = json.dumps(
        {
            "model": model,
            "max_tokens": 1200,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Review this monitoring report for missing source links, "
                        "untranslated Spanish/Korean items, and conflated HTTP errors vs. empty results. "
                        "Return concise bulleted corrections or 'No issues found.'"
                    ),
                },
                {"role": "user", "content": draft_md},
            ],
        }
    ).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    for attempt in range(3):
        req = urllib.request.Request(api_url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SEC) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as exc:
            if attempt < 2 and exc.code in (429, 500, 502, 503, 504):
                time.sleep(2 ** (attempt + 1))
                continue
            return f"_Stage 2 reviewer error (HTTP {exc.code}): {exc.reason}_"
        except Exception as exc:
            if attempt < 2 and _is_retryable(exc):
                time.sleep(2 ** (attempt + 1))
                continue
            return f"_Stage 2 reviewer error: {exc}_"
    return "_Stage 2 reviewer failed after retries._"


def main() -> int:
    now_pt = dt.datetime.now(PACIFIC)
    event_name = os.environ.get("GITHUB_EVENT_NAME", "local")
    pass_name = detect_pass(now_pt, event_name)

    if pass_name is None:
        print(
            f"Skipping off-hour duplicate DST trigger at "
            f"{now_pt.strftime('%Y-%m-%d %H:%M %Z')} (event={event_name})."
        )
        return 0

    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not gemini_key:
        print("ERROR: GEMINI_API_KEY secret is missing.", file=sys.stderr)
        return 1

    gemini_model = os.environ.get("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
    out_dir = Path("reports") / now_pt.strftime("%Y-%m-%d") / pass_name
    out_dir.mkdir(parents=True, exist_ok=True)

    results, health = fetch_watchlist(WATCHLIST)
    raw_payload = {
        "timestamp_pacific": now_pt.isoformat(),
        "pass_name": pass_name,
        "event_name": event_name,
        "gemini_model": gemini_model,
        "source_health": health,
        "results": results,
    }
    (out_dir / "raw.json").write_text(
        json.dumps(raw_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    draft_md = run_stage1_gemini(gemini_key, gemini_model, pass_name, now_pt, results, health)
    (out_dir / "draft_gemini.md").write_text(draft_md + "\n", encoding="utf-8")

    rev_key = os.environ.get("REVIEWER_API_KEY", "").strip()
    rev_url = os.environ.get("REVIEWER_API_URL", "").strip()
    rev_model = os.environ.get("REVIEWER_MODEL", "").strip()

    if rev_key and rev_url and rev_model:
        review_note = run_stage2_reviewer(draft_md, rev_key, rev_url, rev_model)
        stage2_status = f"Completed ({rev_model})"
    else:
        review_note = (
            "Skipped: set REVIEWER_API_KEY, REVIEWER_API_URL, and REVIEWER_MODEL "
            "in Repository Secrets to enable Stage 2 review."
        )
        stage2_status = "Skipped (optional secrets not configured)"

    health_line = (
        f"total={health['total']} | ok={health['ok']} | empty={health['empty']} | "
        f"http_403={health['http_403']} | http_429={health['http_429']} | "
        f"http_error={health['http_error']} | timeout={health['timeout']} | "
        f"network_error={health['network_error']}"
    )
    report_md = (
        f"# Ping Machine Report\n\n"
        f"- **Timestamp (Pacific):** {now_pt.strftime('%Y-%m-%d %H:%M %Z')}\n"
        f"- **Pass:** `{pass_name}`\n"
        f"- **Stage 1 model:** `{gemini_model}`\n"
        f"- **Stage 2 reviewer:** {stage2_status}\n"
        f"- **Source Health:** `{health_line}`\n\n"
        f"{draft_md}\n\n"
        f"## Stage 2 review notes\n\n"
        f"{review_note}\n"
    )
    (out_dir / "report.md").write_text(report_md, encoding="utf-8")
    print(f"Wrote reports to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
