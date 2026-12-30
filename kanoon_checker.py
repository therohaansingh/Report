import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

from dotenv import load_dotenv
import requests

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env", override=True)

DATA_DIR = BASE_DIR / "data"
CACHE_PATH = DATA_DIR / "kanoon_cache.json"

KANOON_API_TOKEN = (
    os.getenv("INDIAN_KANOON_API_TOKEN")
    or os.getenv("INDIAN_KANOON_API_KEY")
    or ""
).strip()
KANOON_SEARCH_URL = "https://api.indiankanoon.org/search/"

OFFENSE_QUERY_TERMS: dict[str, str] = {
    "plate_tampering": '"Motor Vehicles Act" "registration mark" OR "number plate" OR "section 177" OR "section 182A"',
    "tinted_glass": '"tinted glass" OR "black film" "Motor Vehicles Act" "Supreme Court"',
    "modified_exhaust": '"silencer" OR "exhaust" "Motor Vehicles Act" "section 190" noise',
    "unauthorized_beacon": '"red light" OR "beacon" OR "hooter" "Motor Vehicles Act"',
    "rash_driving": '"rash and negligent driving" "section 281" OR "section 279" "Motor Vehicles Act"',
    "hit_and_run": '"hit and run" "section 106" OR "section 304A" "section 134" "Motor Vehicles Act"',
    "signal_violation": '"traffic signal" "section 119" "section 177" "Motor Vehicles Act"',
    "overspeeding": '"speed limit" "section 183" "Motor Vehicles Act"',
    "wrong_way": '"wrong side" OR "one way" "section 184" "Motor Vehicles Act"',
    "illegal_parking": '"parking" "section 122" OR "section 177" "Motor Vehicles Act"',
    "no_helmet": '"helmet" "section 129" "section 194D" "Motor Vehicles Act"',
}


def build_media_legal_query(
    plate: str = "",
    media_notes: str = "",
    offense_tags: list[str] | None = None,
) -> str:
    parts: list[str] = []
    for tag in offense_tags or []:
        key = str(tag or "").strip().lower()
        term = OFFENSE_QUERY_TERMS.get(key)
        if term and term not in parts:
            parts.append(term)

    notes = re.sub(r"\s+", " ", (media_notes or "").strip())
    if not parts and notes:
        parts.append(f'"Motor Vehicles Act" {notes[:120]}')

    clean_plate = re.sub(r"[^A-Z0-9-]", "", (plate or "").upper())
    if clean_plate and not parts:
        parts.append(f'"Motor Vehicles Act" {clean_plate}')

    if not parts:
        return '"Motor Vehicles Act" challan OR violation India'

    return " ".join(parts[:2])


def _load_cache() -> dict[str, Any]:
    if not CACHE_PATH.exists():
        return {}
    try:
        data = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_cache(cache: dict[str, Any]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")


def _strip_html(text: str) -> str:
    cleaned = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", cleaned).strip()


def _resolve_kanoon_token() -> str:
    load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)
    return (
        os.getenv("INDIAN_KANOON_API_TOKEN")
        or os.getenv("INDIAN_KANOON_API_KEY")
        or KANOON_API_TOKEN
        or ""
    ).strip()


def search_indian_kanoon(
    query: str,
    pagenum: int = 0,
    ttl_seconds: int = 86400,
) -> dict[str, Any]:
    q = (query or "").strip()
    if not q:
        return {"query": "", "docs": [], "found": 0, "error": "Empty legal query"}

    cache_key = hashlib.sha256(f"post:{pagenum}:{q}".encode("utf-8")).hexdigest()
    cache = _load_cache()
    cached = cache.get(cache_key)
    if isinstance(cached, dict):
        ts = float(cached.get("cached_at") or 0)
        payload = cached.get("payload")
        if (time.time() - ts) < ttl_seconds and isinstance(payload, dict):
            return {**payload, "cached": True}

    token = _resolve_kanoon_token()
    if not token:
        return {
            "query": q,
            "docs": [],
            "found": 0,
            "cached": False,
            "error": "INDIAN_KANOON_API_TOKEN is not set in .env",
        }

    headers = {
        "Authorization": f"Token {token}",
        "Accept": "application/json",
    }
    data_payload = {
        "formInput": q,
        "pagenum": str(max(0, int(pagenum))),
    }

    try:
        resp = requests.post(KANOON_SEARCH_URL, headers=headers, data=data_payload, timeout=20)
    except Exception as exc:
        return {
            "query": q,
            "docs": [],
            "found": 0,
            "cached": False,
            "error": f"Indian Kanoon request failed: {exc}",
        }

    if resp.status_code >= 400:
        return {
            "query": q,
            "docs": [],
            "found": 0,
            "cached": False,
            "error": f"Indian Kanoon HTTP {resp.status_code}: {resp.text[:240]}",
        }

    try:
        data = resp.json()
    except Exception as exc:
        return {
            "query": q,
            "docs": [],
            "found": 0,
            "cached": False,
            "error": f"Invalid JSON from Indian Kanoon: {exc}",
        }

    if not isinstance(data, dict):
        data = {}

    raw_docs = data.get("docs")
    if not isinstance(raw_docs, list):
        raw_docs = []

    docs: list[dict[str, Any]] = []
    for d in raw_docs[:10]:
        if not isinstance(d, dict):
            continue
        tid = d.get("tid")
        title = _strip_html(str(d.get("title") or ""))
        docsource = _strip_html(str(d.get("docsource") or ""))
        publishdate = _strip_html(str(d.get("publishdate") or ""))
        headline = _strip_html(str(d.get("headline") or ""))
        url = f"https://indiankanoon.org/doc/{tid}/" if tid is not None else ""
        docs.append({
            "tid": tid,
            "title": title or (f"Document {tid}" if tid is not None else "Untitled"),
            "docsource": docsource,
            "publishdate": publishdate,
            "headline": headline,
            "url": url,
        })

    found_raw = data.get("found")
    if isinstance(found_raw, (int, float)):
        found: int | str = int(found_raw)
    elif isinstance(found_raw, str) and found_raw.strip():
        found = found_raw.strip()
    else:
        found = len(docs)

    payload = {
        "query": q,
        "search_url": f"https://indiankanoon.org/search/?formInput={quote_plus(q)}",
        "found": found,
        "docs": docs,
        "cached": False,
    }

    cache[cache_key] = {"cached_at": time.time(), "payload": payload}
    _save_cache(cache)
    return payload