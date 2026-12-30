import json
import re
from typing import Any

MEDIA_AUDIT_PROMPT = """Inspect this image for potential Indian road/media/public-order violations.
Be careful with occlusion: two overlapping two-wheelers can look like three riders on one bike.
Do NOT report triple-riding/overloading unless you can clearly count 3+ distinct people seated on the SAME single vehicle.
Return STRICT JSON only (no markdown fences) with keys:
{
  "scene_summary": "1-2 sentence factual description",
  "severity": "none|low|medium|high",
  "plate_candidate": "uppercase plate or empty string",
  "other_plates": ["any other visible plates in the frame"],
  "suspected_offenses": [
    {
      "tag": "plate_tampering|tinted_glass|modified_exhaust|unauthorized_beacon|signal_violation|no_helmet|triple_riding|rash_driving|wrong_way|illegal_parking|other",
      "label": "short human label",
      "confidence": 0.0,
      "evidence": "what in the pixels supports this"
    }
  ]
}
Rules: Only report offenses with visible evidence; never guess or fabricate."""

OFFENSE_SECTION_MAP: dict[str, list[str]] = {
    "plate_tampering": [
        "MV Act §50 / §177 (Registration mark rules)",
        "MV Act §182A (Alteration/sale violations)",
    ],
    "tinted_glass": [
        "MV Act §177 / CMVR Rule 100 (Visibility & film rules)",
    ],
    "modified_exhaust": [
        "MV Act §190(2) (Noise / air pollution standards)",
    ],
    "unauthorized_beacon": [
        "MV Act §177 (Unauthorized lamp/beacon use)",
    ],
    "rash_driving": [
        "MV Act §184 (Dangerous driving)",
        "BNS §281 (Rash driving on public way)",
    ],
    "hit_and_run": [
        "MV Act §134 / §187 (Accident duty)",
        "BNS §106(1) (Causing death by negligence)",
    ],
    "signal_violation": [
        "MV Act §177 / §119 (Traffic signal disobedience)",
    ],
    "overspeeding": [
        "MV Act §183 (Excessive speed)",
    ],
    "wrong_way": [
        "MV Act §184 / §177 (Contravention of traffic flow)",
    ],
    "illegal_parking": [
        "MV Act §177 (Obstruction / improper parking)",
    ],
    "no_helmet": [
        "MV Act §129 / §194D (Protective headgear)",
    ],
    "triple_riding": [
        "MV Act §128 / §194C (Carriage of excess persons on two-wheeler)",
    ],
}


def _normalize_plate_list(raw_list: Any, primary_plate: str = "") -> list[str]:
    if not isinstance(raw_list, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    primary_clean = re.sub(r"[^A-Z0-9?]", "", (primary_plate or "").upper())
    if primary_clean:
        seen.add(primary_clean)

    for item in raw_list:
        cleaned = re.sub(r"[^A-Z0-9?-]", "", str(item or "").upper()).strip()
        compact = cleaned.replace("-", "")
        if len(compact) < 4 or compact in seen:
            continue
        seen.add(compact)
        out.append(cleaned)
    return out


def parse_media_audit(raw_text: str) -> dict[str, Any]:
    cleaned = (raw_text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    data: dict[str, Any] | None = None

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            data = parsed
    except Exception:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict):
                    data = parsed
            except Exception:
                data = None

    if data is None:
        return {
            "scene_summary": cleaned[:300],
            "severity": "low",
            "plate_candidate": "",
            "other_plates": [],
            "suspected_offenses": [],
        }

    offenses = data.get("suspected_offenses")
    if not isinstance(offenses, list):
        offenses = []

    normalized_offenses: list[dict[str, Any]] = []
    for item in offenses:
        if not isinstance(item, dict):
            continue
        tag = str(item.get("tag") or "other").strip().lower()
        if tag in {"overloading", "pillion_overload", "tripling"}:
            tag = "triple_riding"
        confidence = item.get("confidence", 0.0)
        try:
            conf_val = float(confidence)
        except (TypeError, ValueError):
            conf_val = 0.0
        conf_val = max(0.0, min(1.0, conf_val if conf_val <= 1.0 else conf_val / 100.0))
        normalized_offenses.append({
            "tag": tag,
            "label": str(item.get("label") or tag.replace("_", " ").title()).strip(),
            "confidence": round(conf_val, 3),
            "evidence": str(item.get("evidence") or "").strip(),
        })

    severity = str(data.get("severity") or "none").strip().lower()
    if severity not in {"none", "low", "medium", "high"}:
        severity = "low" if normalized_offenses else "none"

    plate_candidate = str(data.get("plate_candidate") or "").strip().upper()
    other_plates = _normalize_plate_list(data.get("other_plates"), primary_plate=plate_candidate)

    return {
        "scene_summary": str(data.get("scene_summary") or "").strip(),
        "severity": severity,
        "plate_candidate": plate_candidate,
        "other_plates": other_plates,
        "suspected_offenses": normalized_offenses,
    }


def map_applicable_sections(suspected_offenses: list[dict[str, Any]] | None) -> list[str]:
    sections: list[str] = []
    seen: set[str] = set()
    for item in suspected_offenses or []:
        if not isinstance(item, dict):
            continue
        tag = str(item.get("tag") or "").strip().lower()
        for sec in OFFENSE_SECTION_MAP.get(tag, []):
            if sec not in seen:
                seen.add(sec)
                sections.append(sec)
    return sections