import base64
import json
import os
import re
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, send_from_directory

from media_auditor import (
    MEDIA_AUDIT_PROMPT,
    map_applicable_sections,
    parse_media_audit,
)

load_dotenv()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload limit

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SCANS_DIR = DATA_DIR / "scans"
DATA_JSON_PATH = DATA_DIR / "data.json"
KANOON_CACHE_PATH = DATA_DIR / "kanoon_cache.json"

DATA_DIR.mkdir(parents=True, exist_ok=True)
SCANS_DIR.mkdir(parents=True, exist_ok=True)

DATA_LOCK = threading.Lock()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "qwen/qwen2.5-vl-72b-instruct").strip()
INDIAN_KANOON_API_TOKEN = os.getenv("INDIAN_KANOON_API_TOKEN", "").strip()
INDIAN_KANOON_ENABLE_AUTO = os.getenv("INDIAN_KANOON_ENABLE_AUTO", "0").strip() == "1"
DASHBOARD_RESET_PASSWORD = os.getenv("DASHBOARD_RESET_PASSWORD", "admin123").strip()
ENABLE_MULTI_CROP = os.getenv("ENABLE_MULTI_CROP", "1").strip() == "1"
SAVE_DEBUG_IMAGE = os.getenv("SAVE_DEBUG_IMAGE", "0").strip() == "1"

INDIAN_STATE_CODES = {
    "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN",
    "GA", "GJ", "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD",
    "MH", "ML", "MN", "MP", "MZ", "NL", "OD", "OR", "PB", "PY",
    "RJ", "SK", "TN", "TR", "TS", "UK", "UP", "WB", "BH",
}

ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_json_file(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _save_json_file(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)


def _load_scans_doc() -> dict[str, Any]:
    doc = _load_json_file(DATA_JSON_PATH, {"updated_at": _utc_now_iso(), "scans": []})
    if not isinstance(doc, dict):
        doc = {"updated_at": _utc_now_iso(), "scans": []}
    if not isinstance(doc.get("scans"), list):
        doc["scans"] = []
    return doc


def _save_scans_doc(doc: dict[str, Any]) -> None:
    doc["updated_at"] = _utc_now_iso()
    _save_json_file(DATA_JSON_PATH, doc)


def _format_plate(raw: str) -> str:
    compact = re.sub(r"[^A-Z0-9]", "", (raw or "").upper())
    m = re.match(r"^([A-Z]{2})(\d{2})([A-Z]{1,3})(\d{4})$", compact)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}-{m.group(4)}"
    return (raw or "").strip().upper()


def _normalize_other_plates(candidates: list[Any], primary_plate: str = "") -> list[str]:
    out: list[str] = []
    primary_compact = re.sub(r"[^A-Z0-9]", "", (primary_plate or "").upper())
    seen = {primary_compact} if primary_compact else set()

    for item in candidates:
        formatted = _format_plate(str(item or ""))
        compact = re.sub(r"[^A-Z0-9]", "", formatted)
        if len(compact) < 4 or compact in seen:
            continue
        seen.add(compact)
        out.append(formatted)
    return out


def _generate_b8_matches(plate: str) -> list[dict[str, str]]:
    compact = re.sub(r"[^A-Z0-9]", "", (plate or "").upper())
    matches: list[dict[str, str]] = []
    if len(compact) < 6:
        return matches
    if "B" in compact:
        alt = _format_plate(compact.replace("B", "8", 1))
        if alt != plate:
            matches.append({"plate": alt, "reason": "B/8 confusion match"})
    elif "8" in compact[4:]:
        idx = compact.find("8", 4)
        alt = _format_plate(compact[:idx] + "B" + compact[idx + 1 :])
        if alt != plate:
            matches.append({"plate": alt, "reason": "B/8 confusion match"})
    return matches


def _image_bytes_to_data_url(image_bytes: bytes, mime: str = "image/jpeg") -> str:
    b64 = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _enhance_image_bytes(image_bytes: bytes) -> bytes:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return image_bytes
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    ok, buf = cv2.imencode(".jpg", enhanced, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return buf.tobytes() if ok else image_bytes


def _call_openrouter_vision(image_bytes: bytes, prompt: str, mime: str = "image/jpeg") -> str:
    api_key = os.getenv("OPENROUTER_API_KEY", OPENROUTER_API_KEY).strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not configured.")

    model = os.getenv("OPENROUTER_MODEL", OPENROUTER_MODEL).strip()
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "temperature": 0.1,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": _image_bytes_to_data_url(image_bytes, mime)},
                    },
                ],
            }
        ],
    }
    resp = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers=headers,
        json=payload,
        timeout=90,
    )
    resp.raise_for_status()
    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("OpenRouter returned no choices.")
    content = choices[0].get("message", {}).get("content", "")
    return content if isinstance(content, str) else json.dumps(content)


def _extract_plate_json(raw_text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw_text or "").strip(), flags=re.IGNORECASE).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass
    return {"primary_plate": "", "other_plates": [], "alphanumerics_found": [], "box_2d": None}


def _search_indian_kanoon(query: str, max_docs: int = 5) -> dict[str, Any]:
    token = os.getenv("INDIAN_KANOON_API_TOKEN", INDIAN_KANOON_API_TOKEN).strip()
    if not token:
        return {"query": query, "docs": [], "error": "INDIAN_KANOON_API_TOKEN is not configured."}

    query = (query or "").strip()
    if not query:
        return {"query": "", "docs": [], "error": "Empty legal search query."}

    cache = _load_json_file(KANOON_CACHE_PATH, {})
    if isinstance(cache, dict) and query in cache:
        return cache[query]

    try:
        resp = requests.post(
            "https://api.indiankanoon.org/search/",
            headers={"Authorization": f"Token {token}"},
            data={"formInput": query, "pagenum": 0},
            timeout=25,
        )
        resp.raise_for_status()
        raw = resp.json()
    except Exception as exc:
        return {"query": query, "docs": [], "error": f"Indian Kanoon lookup failed: {exc}"}

    docs_out: list[dict[str, Any]] = []
    for doc in (raw.get("docs") or [])[:max_docs]:
        tid = doc.get("tid")
        docs_out.append({
            "tid": tid,
            "title": re.sub(r"<[^>]+>", "", str(doc.get("title") or "")),
            "docsource": doc.get("docsource") or "",
            "publishdate": doc.get("publishdate") or "",
            "headline": re.sub(r"<[^>]+>", "", str(doc.get("headline") or "")),
            "url": f"https://indiankanoon.org/doc/{tid}/" if tid else "",
        })

    result = {
        "query": query,
        "found": raw.get("found") or len(docs_out),
        "docs": docs_out,
    }
    if isinstance(cache, dict):
        cache[query] = result
        _save_json_file(KANOON_CACHE_PATH, cache)
    return result


def _build_legal_query(offense_tags: list[str], media_notes: str = "") -> str:
    tag_terms = {
        "plate_tampering": "number plate tampering HSRP Motor Vehicles Act 177",
        "tinted_glass": "black film tinted glass CMVR Rule 100 Motor Vehicles Act",
        "modified_exhaust": "modified silencer exhaust noise pollution Motor Vehicles Act 190",
        "unauthorized_beacon": "unauthorized red beacon siren Motor Vehicles Act 177",
        "rash_driving": "rash driving Motor Vehicles Act 184 BNS 281",
        "hit_and_run": "hit and run Motor Vehicles Act 134 187",
        "signal_violation": "traffic signal disobedience Motor Vehicles Act 119 177",
        "overspeeding": "overspeeding Motor Vehicles Act 183",
        "wrong_way": "wrong side driving Motor Vehicles Act 184",
        "illegal_parking": "illegal parking obstruction Motor Vehicles Act 177",
        "no_helmet": "without helmet Motor Vehicles Act 129 194D",
        "triple_riding": "triple riding excess passengers two wheeler Motor Vehicles Act 128 194C",
    }
    parts = [tag_terms.get(t, t.replace("_", " ")) for t in offense_tags if t]
    if media_notes:
        parts.append(media_notes.strip())
    return " ".join(parts).strip() or "Motor Vehicles Act traffic violation India"


def _attach_media_audit(scan: dict[str, Any], raw_audit_text: str) -> dict[str, Any]:
    primary_plate = str(scan.get("best_match") or scan.get("result") or "").strip().upper()
    audit = parse_media_audit(raw_audit_text)
    merged_other = _normalize_other_plates(
        [*(scan.get("other_plates") or []), *(audit.get("other_plates") or [])],
        primary_plate=primary_plate,
    )
    sections = map_applicable_sections(audit.get("suspected_offenses"))

    scan["media_audit"] = audit
    scan["other_plates"] = merged_other
    scan["applicable_sections"] = sections
    return scan


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/dashboard", methods=["GET"])
def dashboard():
    return render_template("dashboard.html")


@app.route("/data/scans/<scan_id>/<path:filename>", methods=["GET"])
def serve_scan_image(scan_id: str, filename: str):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", scan_id):
        return jsonify({"error": "Invalid scan ID"}), 400
    target_dir = (SCANS_DIR / scan_id).resolve()
    if not str(target_dir).startswith(str(SCANS_DIR.resolve())) or not target_dir.exists():
        return jsonify({"error": "Scan not found"}), 404
    return send_from_directory(target_dir, filename)


@app.route("/analyze", methods=["POST"])
def analyze():
    file = request.files.get("image") or request.files.get("file")
    if not file or not file.filename:
        return jsonify({"error": "No image file provided."}), 400

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTS:
        ext = ".jpg"

    image_bytes = file.read()
    if not image_bytes:
        return jsonify({"error": "Uploaded file is empty."}), 400

    scan_id = f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    scan_dir = SCANS_DIR / scan_id
    scan_dir.mkdir(parents=True, exist_ok=True)
    orig_name = f"original{ext}"
    (scan_dir / orig_name).write_bytes(image_bytes)

    if SAVE_DEBUG_IMAGE:
        (scan_dir / "full_enhanced.jpg").write_bytes(_enhance_image_bytes(image_bytes))

    mime = file.mimetype if (file.mimetype or "").startswith("image/") else "image/jpeg"
    ocr_prompt = (
        "Read all visible Indian vehicle number plates in this image. "
        "Return STRICT JSON only (no markdown fences) with keys:\n"
        '{"primary_plate":"uppercase plate or empty string","other_plates":["other plates"],'
        '"alphanumerics_found":["raw tokens"],"box_2d":[ymin,xmin,ymax,xmax] or null}'
    )

    try:
        raw_resp = _call_openrouter_vision(image_bytes, ocr_prompt, mime=mime)
        parsed = _extract_plate_json(raw_resp)
        primary_plate = _format_plate(str(parsed.get("primary_plate") or ""))
        if not primary_plate and ENABLE_MULTI_CROP:
            enhanced = _enhance_image_bytes(image_bytes)
            raw_enh = _call_openrouter_vision(enhanced, ocr_prompt, mime="image/jpeg")
            parsed_enh = _extract_plate_json(raw_enh)
            primary_plate = _format_plate(str(parsed_enh.get("primary_plate") or ""))
            parsed = parsed_enh if primary_plate else parsed

        other_plates = _normalize_other_plates(parsed.get("other_plates") or [], primary_plate=primary_plate)
        tokens = [str(t).strip().upper() for t in (parsed.get("alphanumerics_found") or []) if str(t).strip()]
        box_2d = parsed.get("box_2d")
        if not (isinstance(box_2d, list) and len(box_2d) == 4):
            box_2d = None

        b8_matches = _generate_b8_matches(primary_plate)
        state_prefix = primary_plate[:2] if len(primary_plate) >= 2 else ""
        valid_state = state_prefix in INDIAN_STATE_CODES

        scan_record: dict[str, Any] = {
            "scan_id": scan_id,
            "timestamp": _utc_now_iso(),
            "filename": file.filename,
            "status": "ok" if primary_plate else "error",
            "result": primary_plate,
            "best_match": primary_plate,
            "raw_result": primary_plate,
            "best_matches": b8_matches,
            "other_plates": other_plates,
            "applicable_sections": [],
            "model": os.getenv("OPENROUTER_MODEL", OPENROUTER_MODEL),
            "crop_method": "ai_box_2d" if box_2d else "full_frame",
            "crop_stage": "original",
            "crop_verified": bool(valid_state and primary_plate),
            "ai_box_2d": box_2d,
            "image_url": f"/data/scans/{scan_id}/{orig_name}",
            "files": {"original": f"data/scans/{scan_id}/{orig_name}"},
            "pipeline": {"alphanumerics_found": tokens},
            "notes": "",
            "manual_edit": False,
        }

        if not primary_plate:
            scan_record["error"] = "No legible number plate detected."

        if INDIAN_KANOON_ENABLE_AUTO and scan_record["status"] == "ok":
            scan_record["legal_check"] = _search_indian_kanoon(f"{primary_plate} Motor Vehicles Act")

    except Exception as exc:
        scan_record = {
            "scan_id": scan_id,
            "timestamp": _utc_now_iso(),
            "filename": file.filename,
            "status": "error",
            "result": "",
            "best_match": "",
            "error": str(exc),
            "other_plates": [],
            "applicable_sections": [],
            "image_url": f"/data/scans/{scan_id}/{orig_name}",
            "files": {"original": f"data/scans/{scan_id}/{orig_name}"},
        }

    with DATA_LOCK:
        doc = _load_scans_doc()
        doc["scans"].insert(0, scan_record)
        _save_scans_doc(doc)

    return jsonify(scan_record), 200 if scan_record["status"] == "ok" else 422


@app.route("/api/scans", methods=["GET"])
def api_get_scans():
    with DATA_LOCK:
        doc = _load_scans_doc()
    return jsonify(doc), 200


@app.route("/api/scans/<scan_id>", methods=["PATCH"])
def api_update_scan(scan_id: str):
    payload = request.get_json(silent=True) or {}
    with DATA_LOCK:
        doc = _load_scans_doc()
        scan = next((s for s in doc["scans"] if s.get("scan_id") == scan_id), None)
        if not scan:
            return jsonify({"error": "Scan not found"}), 404

        if "plate" in payload:
            plate = _format_plate(str(payload.get("plate") or ""))
            scan["best_match"] = plate
            scan["result"] = plate
        if "status" in payload and payload["status"] in {"ok", "error"}:
            scan["status"] = payload["status"]
        if "notes" in payload:
            scan["notes"] = str(payload.get("notes") or "").strip()

        scan["manual_edit"] = True
        _save_scans_doc(doc)

    return jsonify({"scan": scan}), 200


@app.route("/api/scans/<scan_id>/audit-media", methods=["POST"])
def api_audit_media(scan_id: str):
    payload = request.get_json(silent=True) or {}
    include_legal = bool(payload.get("include_legal", True))

    with DATA_LOCK:
        doc = _load_scans_doc()
        scan = next((s for s in doc["scans"] if s.get("scan_id") == scan_id), None)
        if not scan:
            return jsonify({"error": "Scan not found"}), 404

        orig_rel = (scan.get("files") or {}).get("original", "")
        orig_path = (BASE_DIR / orig_rel) if orig_rel else None
        if not orig_path or not orig_path.exists():
            return jsonify({"error": "Original scan image not found on disk."}), 404
        image_bytes = orig_path.read_bytes()

    try:
        raw_audit_text = _call_openrouter_vision(image_bytes, MEDIA_AUDIT_PROMPT)
    except Exception as exc:
        return jsonify({"error": f"AI triage failed: {exc}"}), 502

    with DATA_LOCK:
        doc = _load_scans_doc()
        scan = next((s for s in doc["scans"] if s.get("scan_id") == scan_id), None)
        if not scan:
            return jsonify({"error": "Scan not found"}), 404

        _attach_media_audit(scan, raw_audit_text)

        if include_legal:
            offense_tags = [
                o.get("tag") for o in (scan["media_audit"].get("suspected_offenses") or []) if o.get("tag")
            ]
            query = _build_legal_query(offense_tags, scan["media_audit"].get("scene_summary", ""))
            scan["legal_check"] = _search_indian_kanoon(query)

        _save_scans_doc(doc)

    return jsonify({
        "scan_id": scan_id,
        "media_audit": scan["media_audit"],
        "other_plates": scan["other_plates"],
        "applicable_sections": scan["applicable_sections"],
        "legal_check": scan.get("legal_check"),
    }), 200


@app.route("/api/legal-check", methods=["POST"])
def api_legal_check():
    payload = request.get_json(silent=True) or {}
    scan_id = str(payload.get("scan_id") or "").strip()
    media_notes = str(payload.get("media_notes") or "").strip()
    offense_tags = payload.get("offense_tags") if isinstance(payload.get("offense_tags"), list) else []

    query = _build_legal_query([str(t) for t in offense_tags], media_notes)
    result = _search_indian_kanoon(query)

    if scan_id:
        with DATA_LOCK:
            doc = _load_scans_doc()
            scan = next((s for s in doc["scans"] if s.get("scan_id") == scan_id), None)
            if scan is not None:
                scan["legal_check"] = result
                _save_scans_doc(doc)

    return jsonify(result), 200 if not result.get("error") else 502


@app.route("/api/reset-data", methods=["POST"])
def api_reset_data():
    payload = request.get_json(silent=True) or {}
    password = str(payload.get("password") or "")
    expected = os.getenv("DASHBOARD_RESET_PASSWORD", DASHBOARD_RESET_PASSWORD).strip()
    if not expected or password != expected:
        return jsonify({"error": "Invalid password."}), 403

    backup_name = ""
    with DATA_LOCK:
        if DATA_JSON_PATH.exists():
            backup_name = f"data.backup_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json"
            shutil.copy2(DATA_JSON_PATH, DATA_DIR / backup_name)
        _save_scans_doc({"updated_at": _utc_now_iso(), "scans": []})
        if SCANS_DIR.exists():
            shutil.rmtree(SCANS_DIR, ignore_errors=True)
        SCANS_DIR.mkdir(parents=True, exist_ok=True)

    return jsonify({"status": "reset", "backup_file": backup_name}), 200


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
