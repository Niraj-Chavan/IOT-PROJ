from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List

from flask import Flask, jsonify, request
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Simple in-memory store (replace with DB later if needed)
_history: List[Dict[str, Any]] = []
_MAX_HISTORY = 500


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_payload(data: Dict[str, Any]) -> Dict[str, Any]:
    required = ["ear", "status", "lat", "lon"]
    missing = [k for k in required if k not in data]
    if missing:
        raise ValueError(f"Missing fields: {', '.join(missing)}")

    # Basic type checks / coercions
    try:
        ear = float(data["ear"])
        lat = float(data["lat"])
        lon = float(data["lon"])
    except (TypeError, ValueError) as exc:
        raise ValueError("ear, lat, lon must be numbers") from exc

    status = str(data["status"]).strip().upper()
    yawning = bool(data.get("yawning", False))

    timestamp = data.get("timestamp") or _utc_now_iso()

    return {
        "ear": ear,
        "status": status,
        "yawning": yawning,
        "lat": lat,
        "lon": lon,
        "timestamp": timestamp,
    }


@app.get("/health")
def health() -> Any:
    return jsonify({"ok": True, "time": _utc_now_iso()})


@app.post("/api/driver-data")
def driver_data() -> Any:
    payload = request.get_json(silent=True) or {}
    try:
        record = _validate_payload(payload)
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400

    _history.append(record)
    if len(_history) > _MAX_HISTORY:
        _history.pop(0)

    return jsonify({"ok": True, "stored": record})


@app.get("/api/driver-data/latest")
def latest() -> Any:
    if not _history:
        return jsonify({"ok": False, "error": "No data yet"}), 404
    return jsonify({"ok": True, "data": _history[-1]})


@app.get("/api/driver-data/history")
def history() -> Any:
    # Optional ?limit=50
    limit_raw = request.args.get("limit", "50")
    try:
        limit = max(1, min(int(limit_raw), _MAX_HISTORY))
    except ValueError:
        limit = 50
    return jsonify({"ok": True, "data": _history[-limit:]})


if __name__ == "__main__":
    # For local dev: python app.py
    app.run(host="0.0.0.0", port=5000, debug=True)
