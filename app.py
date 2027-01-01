import gc
import io
import os
import time
from collections import deque
from pathlib import Path
from typing import Dict, List

import torch
import uvicorn
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best.pt"
HTML_PATH = BASE_DIR / "index.html"

app = FastAPI(title="Industrial Potato Inspector - Phase 1")

# Lazy-loaded model instance so Render's port scan succeeds immediately
model = None


def get_model():
    global model
    if model is None:
        from ultralytics import YOLO
        model = YOLO(str(MODEL_PATH))
    return model


# 1. Stricter defect thresholds to stop natural potato eyes/spots from firing false defects
CLASS_CONF_THRESHOLDS = {
    "Potato": 0.40,
    "Damaged potato": 0.65,
    "Defected potato": 0.65,
    "Diseased-fungal potato": 0.78,  # Stricter so normal spots aren't flagged as fungal rot
    "Sprouted potato": 0.55,
}
DEFAULT_CONF = 0.60

# 2. Geometric Sanity Filters (Relative to frame dimensions)
MIN_BOX_AREA_RATIO = 0.0005  # Allows small tubers on wide/dense conveyor shots
MAX_BOX_AREA_RATIO = 0.40    # Ignore giant non-potato objects (> 40% of frame)
MIN_ASPECT_RATIO = 0.25
MAX_ASPECT_RATIO = 3.5

# 3. Conveyor Virtual Line & Belt Configuration
COUNT_LINE_Y = 0.55          # Normalized Y position (55% down the frame)
BELT_WIDTH_MM = 800.0        # Used to compute mock PLC lane_x_mm
OVERLOAD_THRESHOLD_PCT = 70.0

# 4. In-Memory Tracking, Locked Labels & PLC Event State
track_history: Dict[int, List[tuple]] = {}   # track_id -> [(label, conf), ...]
locked_labels: Dict[int, str] = {}           # track_id -> final locked label after crossing line
counted_ids = set()
total_counted = 0
good_counted = 0
bad_counted = 0
plc_events = deque(maxlen=200)               # Recent ejection triggers


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    with open(HTML_PATH, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/manifest.json")
async def serve_manifest():
    manifest_path = BASE_DIR / "manifest.json"
    if not manifest_path.exists():
        return Response(status_code=204)
    return FileResponse(manifest_path, media_type="application/manifest+json")


@app.get("/sw.js")
async def serve_sw():
    sw_path = BASE_DIR / "sw.js"
    if not sw_path.exists():
        return Response(status_code=204)
    return FileResponse(sw_path, media_type="application/javascript")


@app.get("/icon.png")
async def serve_icon():
    icon_path = BASE_DIR / "icon.png"
    if not icon_path.exists():
        return Response(status_code=204)
    return FileResponse(icon_path, media_type="image/png")


@app.get("/icon.svg")
async def serve_icon_svg():
    # Fallback so older cached PWA clients never trigger a 500 error
    icon_path = BASE_DIR / "icon.svg"
    if icon_path.exists():
        return FileResponse(icon_path, media_type="image/svg+xml")
    return Response(status_code=204)


@app.get("/favicon.ico")
async def serve_favicon():
    icon_path = BASE_DIR / "icon.png"
    if icon_path.exists():
        return FileResponse(icon_path, media_type="image/png")
    return Response(status_code=204)


@app.get("/events")
async def get_plc_events():
    """Mock PLC / Ejector JSON event stream endpoint."""
    return {
        "counted_total": total_counted,
        "counted_good": good_counted,
        "counted_bad": bad_counted,
        "recent_events": list(plc_events)[:25],
    }


@app.post("/reset")
async def reset_counters():
    """Resets tracking state, locked labels, batch counters, and PLC event log."""
    global total_counted, good_counted, bad_counted
    track_history.clear()
    locked_labels.clear()
    counted_ids.clear()
    plc_events.clear()
    total_counted = 0
    good_counted = 0
    bad_counted = 0
    gc.collect()
    return {"status": "reset_ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    global total_counted, good_counted, bad_counted

    image_bytes = await file.read()
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    w, h = img.size
    frame_area = w * h

    yolo_model = get_model()

    # Run inside torch.no_grad() with imgsz=416 and max_det=50 to stay within Render's 512 MB RAM
    with torch.no_grad():
        results = yolo_model.track(
            img,
            conf=min(CLASS_CONF_THRESHOLDS.values()),
            iou=0.50,
            imgsz=416,
            max_det=50,
            agnostic_nms=False,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False,
        )

    detections = []
    occupied_area = 0.0
    now_ms = int(time.time() * 1000)

    for r in results:
        if r.boxes is None or len(r.boxes) == 0:
            continue

        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = yolo_model.names[cls_id]
            conf = float(box.conf[0])

            # Filter 1: Per-class confidence threshold
            if conf < CLASS_CONF_THRESHOLDS.get(label, DEFAULT_CONF):
                continue

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            bw, bh = x2 - x1, y2 - y1
            area = bw * bh

            # Filter 2: Area sanity check
            area_ratio = area / frame_area
            if not (MIN_BOX_AREA_RATIO <= area_ratio <= MAX_BOX_AREA_RATIO):
                continue

            # Filter 3: Aspect ratio check
            aspect = bw / max(bh, 1e-5)
            if not (MIN_ASPECT_RATIO <= aspect <= MAX_ASPECT_RATIO):
                continue

            occupied_area += area
            cx_norm = ((x1 + x2) / 2.0) / w
            cy_norm = ((y1 + y2) / 2.0) / h

            # Extract ByteTrack ID (if assigned)
            track_id = int(box.id[0]) if box.id is not None else None
            final_label = label

            if track_id is not None:
                # If this potato was already counted, keep its locked label so UI matches counters
                if track_id in locked_labels:
                    final_label = locked_labels[track_id]
                else:
                    history = track_history.setdefault(track_id, [])
                    history.append((label, conf))
                    # 12-frame smoothing window for stable, flicker-free labels
                    if len(history) > 12:
                        history.pop(0)

                    # Confidence-weighted voting (more stable than raw frame count)
                    scores: Dict[str, float] = {}
                    for lbl, c in history:
                        scores[lbl] = scores.get(lbl, 0.0) + c
                    final_label = max(scores, key=scores.get)

                # Virtual line crossing check (count & lock once per track_id)
                if cy_norm >= COUNT_LINE_Y and track_id not in counted_ids:
                    counted_ids.add(track_id)
                    locked_labels[track_id] = final_label
                    total_counted += 1
                    is_good_final = (final_label == "Potato")
                    if is_good_final:
                        good_counted += 1
                    else:
                        bad_counted += 1
                        max_conf = max(c for lbl, c in track_history[track_id] if lbl == final_label)
                        plc_events.appendleft({
                            "track_id": track_id,
                            "lane_x_mm": round(cx_norm * BELT_WIDTH_MM, 1),
                            "class": final_label,
                            "max_conf": round(max_conf, 2),
                            "trigger_time_ms": now_ms,
                        })

            is_good = (final_label == "Potato")
            detections.append({
                "id": track_id,
                "label": final_label,
                "confidence": round(conf, 2),
                "is_good": is_good,
                "box": [x1 / w, y1 / h, bw / w, bh / h],
            })

    # Belt occupancy percentage (capped at 100%)
    occupancy_pct = round(min(100.0, (occupied_area / frame_area) * 100.0), 1)
    overload = occupancy_pct > OVERLOAD_THRESHOLD_PCT
    defect_rate = round((bad_counted / total_counted) * 100.0, 1) if total_counted > 0 else 0.0

    # Free temporary image & tensor buffers immediately after each frame
    del results, img
    gc.collect()

    return {
        "frame_count": len(detections),
        "total": total_counted,
        "good": good_counted,
        "bad": bad_counted,
        "defect_rate": defect_rate,
        "occupancy_pct": occupancy_pct,
        "overload": overload,
        "count_line_y": COUNT_LINE_Y,
        "detections": detections,
    }


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port, workers=1)