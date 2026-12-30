import base64
import hmac
import json
import os
import re
import shutil
import threading
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import cv2
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, send_from_directory
import numpy as np
from PIL import Image, ImageOps
import requests

from kanoon_checker import build_media_legal_query, search_indian_kanoon
from media_auditor import (
    MEDIA_AUDIT_PROMPT,
    map_applicable_sections,
    parse_media_audit,
)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env", override=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

OPENROUTER_API_KEY = (os.getenv("OPENROUTER_API_KEY") or "").strip()
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

PRIMARY_MODEL = (os.getenv("OPENROUTER_MODEL") or "google/gemma-4-26b-a4b-it:free").strip()
DEFAULT_FREE_FALLBACKS = [
    "google/gemma-4-26b-a4b-it:free",
    "google/gemma-4-31b-it:free",
    "openrouter/free",
]

env_fallbacks = [
    m.strip()
    for m in (os.getenv("OPENROUTER_FALLBACK_MODELS") or "").split(",")
    if m.strip()
]
MODELS: list[str] = []
for m in [PRIMARY_MODEL, *(env_fallbacks or DEFAULT_FREE_FALLBACKS)]:
    if m and m not in MODELS:
        MODELS.append(m)

DASHBOARD_RESET_PASSWORD = (os.getenv("DASHBOARD_RESET_PASSWORD") or "admin123").strip()
INDIAN_KANOON_ENABLE_AUTO = (os.getenv("INDIAN_KANOON_ENABLE_AUTO") or "0").strip() == "1"

SAVE_DEBUG_IMAGE = os.getenv("SAVE_DEBUG_IMAGE", "0").strip() == "1"
ENABLE_MULTI_CROP = os.getenv("ENABLE_MULTI_CROP", "0").strip() == "1"
ENABLE_BOX_LOCATE = os.getenv("ENABLE_BOX_LOCATE", "0").strip() == "1"
ENABLE_AUTO_AUDIT = os.getenv("ENABLE_AUTO_AUDIT", "0").strip() == "1"
FAST_ANALYZE = os.getenv("FAST_ANALYZE", "1").strip() == "1"

CONNECT_TIMEOUT = float(os.getenv("OPENROUTER_CONNECT_TIMEOUT", "5"))
READ_TIMEOUT = float(os.getenv("OPENROUTER_READ_TIMEOUT", "22"))
MAX_FALLBACK_MODELS = int(os.getenv("OPENROUTER_MAX_MODELS", "2"))

DATA_DIR = BASE_DIR / "data"
SCANS_DIR = DATA_DIR / "scans"
DATA_JSON_PATH = DATA_DIR / "data.json"
DATA_LOCK = threading.Lock()

INDIAN_STATE_CODES = {
    "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN", "GA", "GJ",
    "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD", "MH", "ML", "MN", "MP",
    "MZ", "NL", "OD", "OR", "PB", "PY", "RJ", "SK", "TN", "TR", "TS", "UK",
    "UP", "WB",
}

INDIAN_PLATE_RE = re.compile(r"^([A-Z?]{2})([0-9?]{2})([A-Z?]{1,2})([0-9?]{4})$")

FAST_OCR_PROMPT = (
    "Read all visible Indian vehicle number plates in this image. "
    "Return STRICT JSON only (no markdown fences) with keys:\n"
    '{"primary_plate":"uppercase plate without spaces or empty string",'
    '"other_plates":["other plates"],'
    '"alphanumerics_found":["raw tokens"]}'
)

ALPHANUM_SCAN_PROMPT = (
    "List ALL visible letters and numbers in this image, grouped by text region "
    "(for example: TN09BJ40?4, GJ18DB4969). Use uppercase. "
    "Do NOT guess blurry or occluded characters; use '?' for unclear ones. "
    "If no alphanumeric text is visible, reply NONE."
)

PLATE_CHECK_PROMPT = (
    "Given the image and these detected alphanumeric strings: {detected}\n"
    "Identify the single MOST prominent/closest Indian vehicle registration plate. "
    "Indian formats are XX00X0000 (1-letter series, e.g. AP28R8104) or "
    "XX00XX0000 (2-letter series, e.g. MP07CF7595, GJ18DB4969). "
    "Ignore secondary/background vehicles. "
    "Apply positional disambiguation: state (2 letters), RTO (2 digits), "
    "series (1-2 letters, B vs 8 in series is usually B), number (4 digits). "
    "Map O->0 and I->1 in digit slots only. "
    "Return ONLY the plate characters with no spaces, using '?' for unreadable slots."
)

PLATE_BOX_PROMPT = (
    "Return ONLY the 4 normalized coordinates (0-1000) of the number plate {plate} "
    "as ymin,xmin,ymax,xmax with no extra words."
)


def _encode_jpeg(bgr: np.ndarray, quality: int = 80) -> bytes:
    ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode JPEG")
    return encoded.tobytes()


def _enhance_bgr(bgr: np.ndarray, clip_limit: float = 1.6) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_chan)
    enhanced = cv2.cvtColor(cv2.merge((l_eq, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
    blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.0)
    return cv2.addWeighted(enhanced, 1.25, blurred, -0.25, 0)


def _decode_resized_bgr(image_bytes: bytes, max_width: int = 1024) -> np.ndarray:
    pil_img = Image.open(BytesIO(image_bytes))
    pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    w, h = pil_img.size
    if w > max_width:
        scale = max_width / w
        pil_img = pil_img.resize((max_width, max(1, int(h * scale))), Image.Resampling.LANCZOS)
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def _expand_and_upscale_crop(
    bgr: np.ndarray,
    box: tuple[int, int, int, int],
    pad_x_ratio: float = 0.25,
    pad_y_ratio: float = 0.45,
    min_width: int = 520,
) -> np.ndarray | None:
    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = box
    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)
    px = max(10, int(bw * pad_x_ratio))
    py = max(8, int(bh * pad_y_ratio))

    xx0 = max(0, x0 - px)
    yy0 = max(0, y0 - py)
    xx1 = min(w, x1 + px)
    yy1 = min(h, y1 + py)

    crop = bgr[yy0:yy1, xx0:xx1]
    if crop.size == 0:
        return None
    if crop.shape[1] < min_width:
        scale = min_width / float(crop.shape[1])
        crop = cv2.resize(
            crop,
            (min_width, max(1, int(crop.shape[0] * scale))),
            interpolation=cv2.INTER_CUBIC,
        )
    return crop


def _find_text_line_plate_crop(bgr: np.ndarray) -> tuple[np.ndarray | None, str]:
    h, w = bgr.shape[:2]
    if w < 120 or h < 80:
        return None, "none"

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    y_start = int(h * 0.42)
    roi = gray[y_start:h, 0:w]
    rh, rw = roi.shape[:2]

    k_rect = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
    bh = cv2.morphologyEx(roi, cv2.MORPH_BLACKHAT, k_rect)
    th = cv2.morphologyEx(roi, cv2.MORPH_TOPHAT, k_rect)
    combined = cv2.max(bh, th)

    _, bw = cv2.threshold(combined, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    line_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (23, 5))
    merged = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, line_kernel)

    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_score = -1.0

    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        if ch < 7 or cw < 28:
            continue
        aspect = cw / float(ch)
        area_ratio = (cw * ch) / float(rw * rh)
        if not (1.6 <= aspect <= 8.0 and 0.001 <= area_ratio <= 0.22):
            continue

        strip = bw[y : y + ch, x : x + cw]
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(strip)
        glyph_count = 0
        for i in range(1, num_labels):
            gw, gh, ga = (
                stats[i, cv2.CC_STAT_WIDTH],
                stats[i, cv2.CC_STAT_HEIGHT],
                stats[i, cv2.CC_STAT_AREA],
            )
            if gh >= max(4, int(ch * 0.35)) and 0.15 <= (gw / max(1, gh)) <= 1.3 and ga >= 6:
                glyph_count += 1

        if glyph_count < 3:
            continue

        center_x = (x + cw * 0.5) / float(rw)
        center_bias = 1.0 - abs(center_x - 0.5) * 0.5
        score = glyph_count * 2.0 + min(aspect, 5.0) * 0.4 + center_bias
        if score > best_score:
            best_score = score
            best = (x, y_start + y, x + cw, y_start + y + ch)

    if best:
        crop = _expand_and_upscale_crop(bgr, best, pad_x_ratio=0.22, pad_y_ratio=0.55)
        if crop is not None:
            return crop, "glyph_band"

    tight_box = (int(w * 0.38), int(h * 0.54), int(w * 0.62), int(h * 0.69))
    return _expand_and_upscale_crop(bgr, tight_box, pad_x_ratio=0.05, pad_y_ratio=0.1), "tight_plate_zone"


def step1_build_views(full_bgr: np.ndarray) -> tuple[list[tuple[str, bytes]], str, bool]:
    candidates: list[tuple[str, bytes]] = [
        ("full_raw", _encode_jpeg(full_bgr, 80)),
    ]

    crop_method = "none"
    is_verified = False
    if ENABLE_MULTI_CROP:
        candidates.append(("full_enhanced", _encode_jpeg(_enhance_bgr(full_bgr, 1.3), 80)))
        crop, crop_method = _find_text_line_plate_crop(full_bgr)
        if crop is not None and crop.size > 0 and crop_method == "glyph_band":
            candidates.append(("crop_raw", _encode_jpeg(crop, 85)))
            is_verified = True

    if SAVE_DEBUG_IMAGE:
        for label, blob in candidates:
            (BASE_DIR / f"debug_{label}.jpg").write_bytes(blob)

    return candidates, crop_method, is_verified


def extract_text_from_response(data: dict) -> tuple[str, str]:
    choices = data.get("choices") or []
    if not choices:
        return "", "missing_choices"
    choice = choices[0] or {}
    reason = choice.get("finish_reason") or ""
    msg = choice.get("message") or {}
    content = msg.get("content")
    if isinstance(content, list):
        content = "".join(
            p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
        )
    text = (content or "").strip()
    if text:
        return text, reason
    reasoning = (msg.get("reasoning") or msg.get("reasoning_content") or "").strip()
    return reasoning, reason or "empty_content"


def query_openrouter(
    model: str, image_bytes: bytes, prompt: str, referer: str
) -> tuple[str | None, str | None, int, str]:
    api_key = (os.getenv("OPENROUTER_API_KEY") or OPENROUTER_API_KEY).strip()
    if not api_key:
        return None, "OPENROUTER_API_KEY is missing in environment", 500, model

    candidate_models: list[str] = []
    for m in [model, *MODELS]:
        if m and m not in candidate_models:
            candidate_models.append(m)
    candidate_models = candidate_models[: max(1, MAX_FALLBACK_MODELS)]

    data_url = f"data:image/jpeg;base64,{base64.b64encode(image_bytes).decode('utf-8')}"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": referer,
        "X-Title": "Number Plate AI Scanner",
    }

    last_err, last_status, used_model = "Provider returned error", 502, candidate_models[0]

    for idx, current_model in enumerate(candidate_models):
        used_model = current_model
        payload: dict = {
            "model": current_model,
            "temperature": 0,
            "max_tokens": 256,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
        }
        fallbacks = [m for m in candidate_models[idx + 1 :] if m != current_model]
        if fallbacks:
            payload["models"] = fallbacks

        try:
            resp = requests.post(
                OPENROUTER_URL,
                json=payload,
                headers=headers,
                timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
            )
            data = resp.json() if resp.text else {}
        except requests.Timeout as exc:
            last_status = 504
            last_err = f"{current_model}: read timed out ({exc})"
            continue
        except Exception as exc:
            last_status = 502
            last_err = f"{current_model}: {exc}"
            continue

        if resp.status_code < 400:
            text, reason = extract_text_from_response(data)
            if text:
                return text, None, 200, (data.get("model") or current_model)
            last_status = 502
            last_err = f"{current_model}: empty response (finish_reason={reason})"
            continue

        err = data.get("error", {}) if isinstance(data, dict) else {}
        msg = err.get("message") or resp.text[:300]
        last_status = resp.status_code
        last_err = f"{current_model}: {msg}"

        if last_status in (401, 402, 403):
            break

    return None, last_err, last_status, used_model


def _parse_fast_ocr_json(raw_text: str) -> dict:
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
    return {"primary_plate": "", "other_plates": [], "alphanumerics_found": []}


def _parse_box_coords(text: str) -> list[float] | None:
    arr_match = re.search(r"\[([^\]]+)\]", text)
    if arr_match:
        nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", arr_match.group(1))]
        if len(nums) == 4:
            return nums
    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text)]
    if len(nums) == 4:
        return nums
    return None


def locate_plate_box_with_ai(
    model: str, full_jpg_bytes: bytes, plate: str, referer: str
) -> list[float] | None:
    prompt = PLATE_BOX_PROMPT.format(plate=plate)
    text, err, _, _ = query_openrouter(model, full_jpg_bytes, prompt, referer)
    if err or not text:
        return None
    coords = _parse_box_coords(text)
    if not coords:
        return None
    ymin, xmin, ymax, xmax = coords
    if xmax <= xmin or ymax <= ymin:
        return None
    if (xmax - xmin) > 920 and (ymax - ymin) > 850:
        return None
    return [
        max(0.0, min(1000.0, ymin)),
        max(0.0, min(1000.0, xmin)),
        max(0.0, min(1000.0, ymax)),
        max(0.0, min(1000.0, xmax)),
    ]


def step2_extract_alphanumerics(raw_texts: list[str]) -> list[str]:
    found: list[str] = []
    for txt in raw_texts:
        upper = (txt or "").upper()
        if "NONE" in upper and len(upper.strip()) <= 6:
            continue
        tokens = re.findall(r"[A-Z0-9?]{3,12}", re.sub(r"[^A-Z0-9?]", " ", upper))
        for tok in tokens:
            if tok not in found:
                found.append(tok)
    return found


def normalize_indian_plate(token: str) -> tuple[str, bool]:
    cleaned = re.sub(r"[^A-Z0-9?]", "", (token or "").upper())
    m = INDIAN_PLATE_RE.match(cleaned)
    if not m:
        return cleaned, False

    state, rto, series, num = m.groups()
    state = state.replace("0", "O").replace("1", "I")
    rto = rto.replace("O", "0").replace("I", "1")
    series = series.replace("8", "B").replace("0", "O").replace("1", "I")
    num = num.replace("O", "0").replace("I", "1")

    state_valid = state in INDIAN_STATE_CODES or "?" in state
    return f"{state}{rto}{series}{num}", state_valid


def format_plate_output(token: str) -> str:
    if not token:
        return ""
    cleaned = re.sub(r"[^A-Z0-9?]", "", token.upper())
    m = INDIAN_PLATE_RE.match(cleaned)
    if m:
        return "-".join(m.groups())
    return "-".join(cleaned[i : i + 2] for i in range(0, len(cleaned), 2))


def build_b8_variants(token: str, limit: int = 4) -> list[dict[str, str]]:
    cleaned = re.sub(r"[^A-Z0-9?]", "", (token or "").upper())
    if not cleaned:
        return []

    positions = [i for i, ch in enumerate(cleaned) if ch in ("B", "8")]
    if not positions:
        return []

    target_positions = positions[:4]
    variants: set[str] = set()
    chars = list(cleaned)

    def dfs(idx: int) -> None:
        if len(variants) >= 16:
            return
        if idx == len(target_positions):
            cand = "".join(chars)
            if cand != cleaned:
                variants.add(cand)
            return
        pos = target_positions[idx]
        orig = chars[pos]
        swap = "8" if orig == "B" else "B"
        chars[pos] = orig
        dfs(idx + 1)
        chars[pos] = swap
        dfs(idx + 1)
        chars[pos] = orig

    dfs(0)

    scored: list[tuple[int, str]] = []
    for cand in variants:
        m = INDIAN_PLATE_RE.match(cand)
        if m:
            state, rto, series, num = m.groups()
            state_valid = state in INDIAN_STATE_CODES or "?" in state
            fmt_ok = True
            norm = f"{state}{rto}{series}{num}"
        else:
            state_valid = False
            fmt_ok = False
            norm = cand
        score = (2 if (state_valid and fmt_ok) else (1 if fmt_ok else 0)) - norm.count("?")
        scored.append((score, norm))

    scored.sort(key=lambda x: (-x[0], x[1]))
    results: list[dict[str, str]] = []
    for _, tok in scored[:limit]:
        m = INDIAN_PLATE_RE.match(tok)
        valid_state = bool(m and (m.group(1) in INDIAN_STATE_CODES or "?" in m.group(1)))
        results.append({
            "plate": format_plate_output(tok),
            "raw": tok,
            "reason": "B/8 confusion match",
            "valid_state": str(valid_state).lower(),
        })
    return results


def pick_best_plate(candidates: list[tuple[str, str, bool]]) -> str:
    priority = {"crop_enhanced": 4, "crop_raw": 3, "full_enhanced": 2, "full_raw": 1}
    counts = Counter(tok for _, tok, _ in candidates if tok)
    if not counts:
        return ""

    def score(item: tuple[str, int]) -> tuple[int, int, int, int, int]:
        tok, count = item
        is_valid = int(any(v for _, t, v in candidates if t == tok))
        matches_format = int(bool(INDIAN_PLATE_RE.match(tok)))
        q_penalty = -tok.count("?")
        src_prio = max((priority.get(src, 0) for src, t, _ in candidates if t == tok), default=0)
        return (is_valid, matches_format, count, q_penalty, src_prio)

    return max(counts.items(), key=score)[0]


def _load_data_json_unlocked() -> dict:
    if not DATA_JSON_PATH.exists():
        return {"scans": []}
    try:
        payload = json.loads(DATA_JSON_PATH.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and isinstance(payload.get("scans"), list):
            return payload
    except Exception:
        pass
    return {"scans": []}


def save_scan_to_data_json(record: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with DATA_LOCK:
        payload = _load_data_json_unlocked()
        payload["updated_at"] = datetime.now(timezone.utc).isoformat()
        payload["scans"].append(record)
        payload["total_scans"] = len(payload["scans"])
        DATA_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _find_original_file_bytes(scan: dict) -> bytes | None:
    scan_id = re.sub(r"[^A-Za-z0-9_-]", "", str(scan.get("scan_id") or ""))
    if not scan_id:
        return None
    scan_dir = SCANS_DIR / scan_id
    files = scan.get("files") if isinstance(scan.get("files"), dict) else {}
    orig_ref = files.get("original")
    if orig_ref:
        candidate = Path(orig_ref)
        if not candidate.is_absolute():
            candidate = BASE_DIR / candidate
        if candidate.exists() and candidate.is_file():
            return candidate.read_bytes()
    if scan_dir.exists():
        for p in sorted(scan_dir.glob("original.*")):
            if p.is_file():
                return p.read_bytes()
    return None


@app.route("/health")
def health():
    return jsonify({"status": "ok"}), 200


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/favicon.ico")
def favicon():
    return ("", 204)


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@app.route("/api/scans")
def api_scans():
    if not DATA_JSON_PATH.exists():
        return jsonify({"updated_at": None, "total_scans": 0, "scans": []})
    with DATA_LOCK:
        payload = _load_data_json_unlocked()
    scans = payload.get("scans") or []
    ordered = list(reversed(scans))
    return jsonify({
        "updated_at": payload.get("updated_at"),
        "total_scans": len(ordered),
        "scans": ordered,
    })


@app.route("/api/scans/<scan_id>", methods=["PATCH"])
def api_update_scan(scan_id: str):
    safe_scan_id = re.sub(r"[^A-Za-z0-9_-]", "", scan_id)
    if not safe_scan_id:
        return jsonify({"error": "Invalid scan_id"}), 400

    body = request.get_json(silent=True) or {}
    raw_plate = body.get("plate")
    status = body.get("status")
    notes = body.get("notes")

    if status is not None and status not in ("ok", "error"):
        return jsonify({"error": "status must be 'ok' or 'error'"}), 400

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with DATA_LOCK:
        payload = _load_data_json_unlocked()
        target = next(
            (r for r in payload["scans"] if isinstance(r, dict) and r.get("scan_id") == safe_scan_id),
            None,
        )
        if target is None:
            return jsonify({"error": "Scan not found"}), 404

        if raw_plate is not None:
            norm, _ = normalize_indian_plate(str(raw_plate))
            cleaned = norm or re.sub(r"[^A-Z0-9?-]", "", str(raw_plate).upper()).strip()
            formatted = format_plate_output(cleaned) if cleaned else ""
            target["raw_result"] = cleaned.replace("-", "")
            target["result"] = formatted
            target["best_match"] = formatted
            target["manual_edit"] = True

            existing_matches = (
                target.get("best_matches") if isinstance(target.get("best_matches"), list) else []
            )
            b8_only = [
                m for m in existing_matches
                if isinstance(m, dict) and m.get("reason") == "B/8 confusion match"
            ]
            target["best_matches"] = [
                {"plate": formatted, "raw": target["raw_result"], "reason": "manual_edit"},
                *b8_only,
            ]

        if status is not None:
            target["status"] = status
            if status == "ok":
                target.pop("error", None)

        if notes is not None:
            target["notes"] = str(notes).strip()

        target["edited_at"] = datetime.now(timezone.utc).isoformat()
        payload["updated_at"] = target["edited_at"]
        DATA_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return jsonify({"status": "updated", "scan": target})


@app.route("/api/scans/<scan_id>/audit-media", methods=["POST"])
def api_audit_scan_media(scan_id: str):
    if not OPENROUTER_API_KEY:
        return jsonify({"error": "OPENROUTER_API_KEY is missing in environment"}), 500

    safe_scan_id = re.sub(r"[^A-Za-z0-9_-]", "", scan_id)
    if not safe_scan_id:
        return jsonify({"error": "Invalid scan_id"}), 400

    body = request.get_json(silent=True) or {}
    include_legal = bool(body.get("include_legal", True))

    with DATA_LOCK:
        payload = _load_data_json_unlocked()
        target = next(
            (r for r in payload["scans"] if isinstance(r, dict) and r.get("scan_id") == safe_scan_id),
            None,
        )
        if target is None:
            return jsonify({"error": "Scan not found"}), 404
        scan_copy = dict(target)

    img_bytes = _find_original_file_bytes(scan_copy)
    if not img_bytes:
        return jsonify({"error": "Original image file not found on disk"}), 404

    model = scan_copy.get("model") or MODELS[0]
    audit_raw, audit_err, audit_status, _ = query_openrouter(
        model, img_bytes, MEDIA_AUDIT_PROMPT, request.host_url
    )
    if audit_err or not audit_raw:
        return jsonify({"error": audit_err or "Media audit failed"}), audit_status

    media_audit = parse_media_audit(audit_raw)
    plate = scan_copy.get("best_match") or scan_copy.get("result") or ""
    if not media_audit.get("plate_candidate") and plate:
        media_audit["plate_candidate"] = plate

    applicable_sections = map_applicable_sections(media_audit.get("suspected_offenses"))

    legal_check = scan_copy.get("legal_check")
    if include_legal:
        tags = [
            o.get("tag") for o in (media_audit.get("suspected_offenses") or [])
            if isinstance(o, dict) and o.get("tag") and o.get("tag") != "other"
        ]
        if tags or plate or media_audit.get("scene_summary"):
            query = build_media_legal_query(
                plate=plate,
                media_notes=media_audit.get("scene_summary") or "",
                offense_tags=tags,
            )
            try:
                legal_check = search_indian_kanoon(query)
            except Exception as exc:
                legal_check = {"query": query, "docs": [], "error": f"Kanoon lookup failed: {exc}"}

    with DATA_LOCK:
        payload = _load_data_json_unlocked()
        target = next(
            (r for r in payload["scans"] if isinstance(r, dict) and r.get("scan_id") == safe_scan_id),
            None,
        )
        if target is not None:
            target["media_audit"] = media_audit
            target["applicable_sections"] = applicable_sections
            if legal_check is not None:
                target["legal_check"] = legal_check
            target["audited_at"] = datetime.now(timezone.utc).isoformat()
            payload["updated_at"] = target["audited_at"]
            DATA_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return jsonify({
        "scan_id": safe_scan_id,
        "media_audit": media_audit,
        "applicable_sections": applicable_sections,
        "legal_check": legal_check,
    })


@app.route("/api/legal-check", methods=["POST"])
def api_legal_check():
    body = request.get_json(silent=True) or {}
    scan_id = re.sub(r"[^A-Za-z0-9_-]", "", str(body.get("scan_id") or ""))
    plate = str(body.get("plate") or "").strip()
    media_notes = str(body.get("media_notes") or "").strip()
    offense_tags = body.get("offense_tags") if isinstance(body.get("offense_tags"), list) else []
    custom_query = str(body.get("query") or "").strip()

    if scan_id and not plate and DATA_JSON_PATH.exists():
        with DATA_LOCK:
            payload = _load_data_json_unlocked()
            rec = next(
                (r for r in payload["scans"] if isinstance(r, dict) and r.get("scan_id") == scan_id),
                None,
            )
            if rec:
                plate = rec.get("best_match") or rec.get("result") or ""

    query = custom_query or build_media_legal_query(
        plate=plate,
        media_notes=media_notes,
        offense_tags=offense_tags,
    )
    try:
        result = search_indian_kanoon(query)
    except Exception as exc:
        return jsonify({"query": query, "docs": [], "error": f"Kanoon lookup failed: {exc}"}), 502

    if result.get("error"):
        return jsonify(result), 502

    if scan_id and DATA_JSON_PATH.exists():
        with DATA_LOCK:
            payload = _load_data_json_unlocked()
            rec = next(
                (r for r in payload["scans"] if isinstance(r, dict) and r.get("scan_id") == scan_id),
                None,
            )
            if rec is not None:
                rec["legal_check"] = result
                payload["updated_at"] = datetime.now(timezone.utc).isoformat()
                DATA_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return jsonify(result)


@app.route("/api/reset-data", methods=["POST"])
def api_reset_data():
    body = request.get_json(silent=True) or {}
    password = (body.get("password") or "").strip()

    if not password or not hmac.compare_digest(password, DASHBOARD_RESET_PASSWORD):
        return jsonify({"error": "Invalid password"}), 401

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with DATA_LOCK:
        backup_name = None
        if DATA_JSON_PATH.exists():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            backup_path = DATA_DIR / f"data.backup_{stamp}.json"
            shutil.copy2(DATA_JSON_PATH, backup_path)
            backup_name = backup_path.name

        empty_payload = {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "total_scans": 0,
            "scans": [],
        }
        DATA_JSON_PATH.write_text(json.dumps(empty_payload, indent=2), encoding="utf-8")

        if SCANS_DIR.exists():
            for child in SCANS_DIR.iterdir():
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
        SCANS_DIR.mkdir(parents=True, exist_ok=True)

    return jsonify({
        "status": "reset",
        "backup_file": backup_name,
        "total_scans": 0,
    })


@app.route("/data/scans/<scan_id>/<filename>")
def serve_scan_file(scan_id: str, filename: str):
    safe_scan_id = re.sub(r"[^A-Za-z0-9_-]", "", scan_id)
    safe_filename = re.sub(r"[^A-Za-z0-9._-]", "", filename)
    scans_root = SCANS_DIR.resolve()
    scan_dir = (scans_root / safe_scan_id).resolve()
    if not str(scan_dir).startswith(str(scans_root)):
        return jsonify({"error": "Invalid path"}), 400
    target = scan_dir / safe_filename
    if not target.exists():
        return jsonify({"error": "File not found"}), 404
    return send_from_directory(scan_dir, safe_filename)


@app.route("/analyze", methods=["POST"])
def analyze():
    if not OPENROUTER_API_KEY:
        return jsonify({"error": "OPENROUTER_API_KEY is missing in environment"}), 500

    file = request.files.get("image")
    if not file or not file.filename:
        return jsonify({"error": "No image uploaded"}), 400

    t0 = time.monotonic()
    raw_bytes = file.read()
    scan_id = f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"

    scan_dir = SCANS_DIR / scan_id
    scan_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(file.filename).suffix.lower()
    if ext not in (".jpg", ".jpeg", ".png", ".webp"):
        ext = ".jpg"
    original_filename = f"original{ext}"
    original_path = scan_dir / original_filename
    original_path.write_bytes(raw_bytes)
    saved_files = {"original": str(original_path.as_posix())}
    original_url = f"/data/scans/{scan_id}/{original_filename}"

    try:
        full_bgr = _decode_resized_bgr(raw_bytes, max_width=1024)
        enhanced_views, crop_method, is_verified_crop = step1_build_views(full_bgr)
    except Exception as exc:
        return jsonify({"error": f"Image decode failed: {exc}"}), 400

    active_model = MODELS[0]
    alpha_raw_responses: list[str] = []
    plate_candidates: list[tuple[str, str, bool]] = []
    parsed_other_plates: list[str] = []
    last_error, last_status = "No readable text found", 502

    if FAST_ANALYZE:
        label, img_bytes = enhanced_views[0]
        raw_json, err, status, used_model = query_openrouter(
            active_model, img_bytes, FAST_OCR_PROMPT, request.host_url
        )
        active_model = used_model
        if err or not raw_json:
            last_error, last_status = err or last_error, status
        else:
            alpha_raw_responses.append(raw_json)
            parsed = _parse_fast_ocr_json(raw_json)
            primary_raw = str(parsed.get("primary_plate") or "").strip()
            if primary_raw:
                norm, valid = normalize_indian_plate(primary_raw)
                if norm:
                    plate_candidates.append((label, norm, valid))
            for tok in (parsed.get("alphanumerics_found") or []):
                norm, valid = normalize_indian_plate(str(tok))
                if norm:
                    plate_candidates.append((label, norm, valid))
            for p in (parsed.get("other_plates") or []):
                fmt = format_plate_output(str(p))
                if fmt:
                    parsed_other_plates.append(fmt)
    else:
        for label, img_bytes in enhanced_views:
            text, err, status, used_model = query_openrouter(
                active_model, img_bytes, ALPHANUM_SCAN_PROMPT, request.host_url
            )
            active_model = used_model
            if err or not text:
                last_error, last_status = err or last_error, status
                continue
            alpha_raw_responses.append(text)

        detected_tokens = step2_extract_alphanumerics(alpha_raw_responses)
        if not detected_tokens:
            save_scan_to_data_json({
                "scan_id": scan_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "filename": file.filename,
                "model": active_model,
                "status": "error",
                "error": last_error,
                "crop_method": crop_method,
                "crop_verified": is_verified_crop,
                "image_url": original_url,
                "files": saved_files,
            })
            return jsonify({"error": last_error}), last_status

        plate_prompt = PLATE_CHECK_PROMPT.format(detected=", ".join(detected_tokens))
        for label, img_bytes in enhanced_views:
            text, err, _, used_model = query_openrouter(
                active_model, img_bytes, plate_prompt, request.host_url
            )
            active_model = used_model
            if err or not text:
                continue
            norm, is_valid = normalize_indian_plate(text)
            if norm:
                plate_candidates.append((label, norm, is_valid))

    detected_tokens = step2_extract_alphanumerics(alpha_raw_responses)
    if not plate_candidates and not detected_tokens:
        save_scan_to_data_json({
            "scan_id": scan_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "filename": file.filename,
            "model": active_model,
            "status": "error",
            "error": last_error,
            "crop_method": crop_method,
            "crop_verified": is_verified_crop,
            "image_url": original_url,
            "files": saved_files,
        })
        return jsonify({"error": last_error}), last_status

    winner_raw = pick_best_plate(plate_candidates) or (detected_tokens[0] if detected_tokens else "")
    winner, _ = normalize_indian_plate(winner_raw)
    winner = winner or winner_raw
    formatted = format_plate_output(winner)
    b8_matches = build_b8_variants(winner)

    ai_box = None
    if ENABLE_BOX_LOCATE and formatted:
        ai_box = locate_plate_box_with_ai(active_model, enhanced_views[0][1], formatted, request.host_url)
        if ai_box:
            crop_method = "ai_box_2d"
            is_verified_crop = True

    other_candidates = [
        {"plate": format_plate_output(tok), "raw": tok, "source": lbl, "valid_state": ok}
        for lbl, tok, ok in plate_candidates
        if tok and tok != winner
    ]

    best_matches = [
        {"plate": formatted, "raw": winner, "reason": "primary_consensus"},
        *b8_matches,
    ]

    verified_tag = "verified" if is_verified_crop else "fallback"
    crop_label = f"original ({crop_method}, {verified_tag})"

    media_audit = None
    applicable_sections: list[str] = []
    if ENABLE_AUTO_AUDIT:
        audit_raw, audit_err, _, used_model = query_openrouter(
            active_model, enhanced_views[0][1], MEDIA_AUDIT_PROMPT, request.host_url
        )
        active_model = used_model
        if not audit_err and audit_raw:
            media_audit = parse_media_audit(audit_raw)
            if not media_audit.get("plate_candidate") and formatted:
                media_audit["plate_candidate"] = formatted
            applicable_sections = map_applicable_sections(media_audit.get("suspected_offenses"))

    other_plates: list[str] = []
    seen_plates = {formatted, winner}
    for m in b8_matches:
        p = (m.get("plate") or "").strip()
        if p:
            seen_plates.add(p)
    for p in parsed_other_plates:
        if p and p not in seen_plates:
            seen_plates.add(p)
            other_plates.append(p)
    for item in other_candidates:
        p = (item.get("plate") or "").strip()
        if p and p not in seen_plates:
            seen_plates.add(p)
            other_plates.append(p)

    legal_check = None
    auto_legal = (request.form.get("auto_legal") or "0").strip() == "1" or INDIAN_KANOON_ENABLE_AUTO
    if auto_legal and media_audit:
        tags = [
            o.get("tag") for o in (media_audit.get("suspected_offenses") or [])
            if isinstance(o, dict) and o.get("tag") and o.get("tag") != "other"
        ]
        if tags or formatted or media_audit.get("scene_summary"):
            query = build_media_legal_query(
                plate=formatted,
                media_notes=media_audit.get("scene_summary") or "",
                offense_tags=tags,
            )
            try:
                legal_check = search_indian_kanoon(query)
            except Exception as exc:
                legal_check = {"query": query, "docs": [], "error": f"Kanoon lookup failed: {exc}"}

    elapsed_ms = int((time.monotonic() - t0) * 1000)
    record = {
        "scan_id": scan_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "filename": file.filename,
        "model": active_model,
        "status": "ok",
        "elapsed_ms": elapsed_ms,
        "result": formatted,
        "raw_result": winner,
        "best_match": formatted,
        "best_matches": best_matches,
        "other_candidates": other_candidates,
        "other_plates": other_plates,
        "image_url": original_url,
        "crop_url": original_url,
        "crop_stage": crop_label,
        "crop_method": crop_method,
        "crop_verified": is_verified_crop,
        "ai_box_2d": ai_box,
        "media_audit": media_audit,
        "applicable_sections": applicable_sections,
        "legal_check": legal_check,
        "pipeline": {
            "fast_analyze": FAST_ANALYZE,
            "enhanced_views": [lbl for lbl, _ in enhanced_views],
            "alphanumerics_raw": alpha_raw_responses,
            "alphanumerics_found": detected_tokens,
        },
        "files": saved_files,
    }
    save_scan_to_data_json(record)

    print(
        f"[Final] scan_id={scan_id} model={active_model} elapsed_ms={elapsed_ms} "
        f"winner={formatted!r} other={other_plates}"
    )

    return jsonify({
        "scan_id": scan_id,
        "elapsed_ms": elapsed_ms,
        "result": formatted,
        "raw_result": winner,
        "best_match": formatted,
        "best_matches": best_matches,
        "other_candidates": other_candidates,
        "other_plates": other_plates,
        "image_url": original_url,
        "crop_url": original_url,
        "crop_stage": crop_label,
        "crop_method": crop_method,
        "crop_verified": is_verified_crop,
        "ai_box_2d": ai_box,
        "media_audit": media_audit,
        "applicable_sections": applicable_sections,
        "legal_check": legal_check,
        "saved_to": str(DATA_JSON_PATH.as_posix()),
        "pipeline": record["pipeline"],
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
