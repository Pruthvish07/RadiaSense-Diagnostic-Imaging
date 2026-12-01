"""
RadiaSense FastAPI Diagnostic Microservice.

Endpoints:
- GET  /health    -> Service health, loaded models, device info, and KPI summary
- POST /diagnose  -> Dual-modality Chest X-Ray / Brain MRI triage inference returning
                     pathology probabilities, confidence scores, abnormality localization,
                     structured radiology findings, optional Grad-CAM overlay, and latency.
"""

from __future__ import annotations

import base64
import io
import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, Field
import torch

from src.data_loader import (
    MODALITY_CONFIG,
    detect_modality_from_image,
    preprocess_medical_image,
)
from src.explain import (
    generate_gradcam_heatmap,
    overlay_heatmap_and_localization,
)
from src.model import (
    extract_localization_metadata,
    generate_structured_report,
    get_device,
    load_trained_model,
    run_inference,
)


MODELS_DIR = Path("models")
DEVICE = get_device()
_MODEL_CACHE: Dict[Tuple[str, str], torch.nn.Module] = {}


def _get_model(modality: str, backbone: str) -> torch.nn.Module:
    key = (modality, backbone)
    if key not in _MODEL_CACHE:
        model, _ = load_trained_model(modality, backbone, models_dir=MODELS_DIR, device=DEVICE)
        _MODEL_CACHE[key] = model
    return _MODEL_CACHE[key]


def _encode_png_base64(rgb_uint8: np.ndarray) -> str:
    pil_img = Image.fromarray(rgb_uint8)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class LocalizationSummary(BaseModel):
    has_abnormality: bool
    bbox: Optional[List[int]] = Field(None, description="[x, y, width, height] in 224x224 pixel space")
    area_pct: float
    centroid_norm: Optional[List[float]] = None
    anatomical_region: str


class RadiologyReport(BaseModel):
    triage_priority: str
    findings: str
    impression: str
    recommendations: str
    anatomical_region: str
    full_text: str


class DiagnoseResponse(BaseModel):
    study_id: str
    modality: str
    modality_name: str
    backbone: str
    cam_method: str
    predicted_class: str
    confidence: float
    abnormality_probability: float
    probabilities: Dict[str, float]
    triage_priority: str
    localization: LocalizationSummary
    report: RadiologyReport
    latency_ms: float
    heatmap_overlay_base64: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    service: str
    device: str
    available_weights: List[str]
    modalities: Dict[str, List[str]]
    kpi_benchmarks: Optional[Dict[str, Any]] = None


app = FastAPI(
    title="RadiaSense Diagnostic Imaging API",
    description="Explainable Dual-Modality Medical Diagnostic Imaging & Radiology Triage Microservice",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Returns microservice health, available serialized models, and KPI benchmarks."""
    weights = sorted(p.name for p in MODELS_DIR.glob("radiasense_*.pt")) if MODELS_DIR.exists() else []
    kpi_file = MODELS_DIR / "benchmark_metrics.json"
    kpis = json.loads(kpi_file.read_text(encoding="utf-8")) if kpi_file.exists() else None
    return HealthResponse(
        status="healthy" if weights else "degraded_no_weights",
        service="RadiaSense Explainable Radiology Triage Microservice",
        device=str(DEVICE),
        available_weights=weights,
        modalities={k: list(v["classes"]) for k, v in MODALITY_CONFIG.items()},
        kpi_benchmarks=kpis,
    )


@app.post("/diagnose", response_model=DiagnoseResponse, tags=["Inference"])
def diagnose_scan(
    file: UploadFile = File(..., description="Chest X-Ray or Brain MRI image (PNG/JPG)"),
    modality: Literal["auto", "cxr", "mri"] = Query("auto", description="Imaging modality or auto-detect"),
    backbone: Literal["resnet50", "vit", "ensemble"] = Query("ensemble", description="Model backbone"),
    cam_method: Literal["gradcam", "gradcam++"] = Query("gradcam++", description="Explainability method"),
    threshold: float = Query(0.50, ge=0.05, le=0.95, description="Abnormality decision threshold"),
    include_heatmap: bool = Query(True, description="Include base64 Grad-CAM + localization PNG overlay"),
) -> DiagnoseResponse:
    """
    Runs end-to-end diagnostic inference on an uploaded Chest X-Ray or Brain MRI scan.
    """
    t_start = time.perf_counter()
    raw_bytes = file.file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    resolved_modality = detect_modality_from_image(pil_img) if modality == "auto" else modality
    tensor, clahe_rgb, _ = preprocess_medical_image(pil_img, use_clahe=True)
    classes = list(MODALITY_CONFIG[resolved_modality]["classes"])

    try:
        if backbone == "ensemble":
            res_model = _get_model(resolved_modality, "resnet50")
            vit_model = _get_model(resolved_modality, "vit")
            out_res = run_inference(res_model, tensor, resolved_modality, device=DEVICE, threshold=threshold)
            out_vit = run_inference(vit_model, tensor, resolved_modality, device=DEVICE, threshold=threshold)

            avg_probs = {
                cls_name: round(
                    0.5 * out_res["probabilities"][cls_name] + 0.5 * out_vit["probabilities"][cls_name],
                    4,
                )
                for cls_name in classes
            }
            prob_arr = np.array([avg_probs[c] for c in classes], dtype=np.float32)
            if len(classes) == 2:
                abnormal_prob = float(prob_arr[1])
                pred_idx = 1 if abnormal_prob >= threshold else 0
            else:
                abnormal_prob = float(1.0 - prob_arr[0])
                if abnormal_prob >= threshold and int(np.argmax(prob_arr)) == 0:
                    pred_idx = int(np.argmax(prob_arr[1:]) + 1)
                elif abnormal_prob < threshold:
                    pred_idx = 0
                else:
                    pred_idx = int(np.argmax(prob_arr))

            pred_class = classes[pred_idx]
            confidence = float(prob_arr[pred_idx])
            seg_prob = 0.15 * out_res["seg_prob_map"] + 0.85 * out_vit["seg_prob_map"]
            loc = extract_localization_metadata(seg_prob, resolved_modality, pred_class, threshold=0.38)
            report = generate_structured_report(resolved_modality, pred_class, confidence, avg_probs, loc)
            probabilities = avg_probs
        else:
            model = _get_model(resolved_modality, backbone)
            out = run_inference(model, tensor, resolved_modality, device=DEVICE, threshold=threshold)
            pred_idx = out["predicted_index"]
            pred_class = out["predicted_class"]
            confidence = out["confidence"]
            abnormal_prob = out["abnormality_probability"]
            probabilities = out["probabilities"]
            loc = out["localization"]
            report = out["report"]
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    heatmap_b64: Optional[str] = None
    if include_heatmap:
        if backbone == "ensemble":
            hm_res = generate_gradcam_heatmap(
                _get_model(resolved_modality, "resnet50"),
                tensor,
                "resnet50",
                target_class=pred_idx,
                method=cam_method,
                device=DEVICE,
            )
            hm_vit = generate_gradcam_heatmap(
                _get_model(resolved_modality, "vit"),
                tensor,
                "vit",
                target_class=pred_idx,
                method=cam_method,
                device=DEVICE,
            )
            heatmap = np.clip(0.55 * hm_res + 0.45 * hm_vit, 0.0, 1.0)
        else:
            heatmap = generate_gradcam_heatmap(
                _get_model(resolved_modality, backbone),
                tensor,
                backbone,
                target_class=pred_idx,
                method=cam_method,
                device=DEVICE,
            )
        overlay = overlay_heatmap_and_localization(clahe_rgb, heatmap, loc, alpha=0.45)
        heatmap_b64 = _encode_png_base64(overlay)

    total_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    return DiagnoseResponse(
        study_id=f"RS-{uuid.uuid4().hex[:10].upper()}",
        modality=resolved_modality,
        modality_name=str(MODALITY_CONFIG[resolved_modality]["name"]),
        backbone=backbone,
        cam_method=cam_method,
        predicted_class=pred_class,
        confidence=round(confidence, 4),
        abnormality_probability=round(abnormal_prob, 4),
        probabilities=probabilities,
        triage_priority=report["triage_priority"],
        localization=LocalizationSummary(
            has_abnormality=bool(loc["has_abnormality"]),
            bbox=loc["bbox"],
            area_pct=float(loc["area_pct"]),
            centroid_norm=loc["centroid_norm"],
            anatomical_region=str(loc["anatomical_region"]),
        ),
        report=RadiologyReport(**report),
        latency_ms=total_latency_ms,
        heatmap_overlay_base64=heatmap_b64,
    )
