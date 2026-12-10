"""Minimal REST API.  uvicorn api:app --host 0.0.0.0 --port 8000

    curl -F file=@fundus.png "http://localhost:8000/segment?tta=true" -o mask.png
Response: PNG mask (0/255, same size as the upload); latency in the X-Inference-Seconds header.
"""
from __future__ import annotations

import os

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import Response

from infer import VesselSegmenter

provider = os.getenv("ORT_PROVIDER", "CPUExecutionProvider")
seg = VesselSegmenter(providers=[provider, "CPUExecutionProvider"] if provider != "CPUExecutionProvider" else None)
app = FastAPI(title="FIVES vessel segmentation (research demo)")


@app.get("/health")
def health():
    return {"status": "ok", "provider": seg.provider}


@app.post("/segment")
async def segment(file: UploadFile, tta: bool = True):
    buf = np.frombuffer(await file.read(), np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(status_code=400, detail="could not decode image")
    seg.use_tta = tta
    mask, _, sec = seg.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    ok, png = cv2.imencode(".png", mask * 255)
    return Response(png.tobytes(), media_type="image/png",
                    headers={"X-Inference-Seconds": f"{sec:.3f}", "X-Provider": seg.provider})
