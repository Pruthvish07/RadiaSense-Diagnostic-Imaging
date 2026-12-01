"""
RadiaSense — Clinical Radiology Command Center (Streamlit UI).

Features:
- One-click sample Chest X-Ray & Brain MRI selector + custom image upload
- Side-by-side Original/CLAHE Scan vs. Grad-CAM/Grad-CAM++ Heatmap + Abnormality Segmentation & BBox
- Dual-backbone support: ResNet50 (layer4), ViT (blocks), and Dual Ensemble
- Automated Structured Radiology Report (Findings, Impression, Recommended Next Steps)
- Simulated HIPAA-compliant Audit Trail with integrity hashes & CSV export
- Model KPI Benchmark cards & saved visual XAI comparison gallery
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image
import streamlit as st
import torch

from src.data_loader import (
    MODALITY_CONFIG,
    detect_modality_from_image,
    ensure_sample_images,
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
DATA_DIR = Path("data")
ASSETS_DIR = Path("assets")
DEVICE = get_device()


st.set_page_config(
    page_title="RadiaSense | Clinical Radiology Command Center",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .triage-stat {
        background: linear-gradient(90deg, rgba(220,38,38,0.22), rgba(127,29,29,0.18));
        border-left: 5px solid #EF4444;
        padding: 14px 18px;
        border-radius: 8px;
        margin-bottom: 14px;
    }
    .triage-urgent {
        background: linear-gradient(90deg, rgba(245,158,11,0.22), rgba(146,64,14,0.18));
        border-left: 5px solid #F59E0B;
        padding: 14px 18px;
        border-radius: 8px;
        margin-bottom: 14px;
    }
    .triage-routine {
        background: linear-gradient(90deg, rgba(16,185,129,0.20), rgba(6,78,59,0.18));
        border-left: 5px solid #10B981;
        padding: 14px 18px;
        border-radius: 8px;
        margin-bottom: 14px;
    }
    .report-card {
        background-color: rgba(30, 41, 59, 0.45);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def cached_load_model(modality: str, backbone: str) -> torch.nn.Module:
    model, _ = load_trained_model(modality, backbone, models_dir=MODELS_DIR, device=DEVICE)
    return model


@st.cache_data(show_spinner=False)
def load_sample_manifest() -> List[Dict[str, Any]]:
    manifest_path = DATA_DIR / "sample_images" / "manifest.json"
    if not manifest_path.exists():
        return ensure_sample_images(DATA_DIR)
    return json.loads(manifest_path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_benchmark_metrics() -> Optional[Dict[str, Any]]:
    metrics_path = MODELS_DIR / "benchmark_metrics.json"
    if metrics_path.exists():
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    return None


def _init_audit_log() -> None:
    if "hipaa_audit_log" not in st.session_state:
        st.session_state["hipaa_audit_log"] = []


def _append_audit_entry(
    study_id: str,
    clinician_id: str,
    modality_name: str,
    backbone_label: str,
    cam_method: str,
    predicted_class: str,
    confidence: float,
    triage_priority: str,
    latency_ms: float,
    source_label: str,
) -> None:
    _init_audit_log()
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    raw_sig = f"{ts}|{study_id}|{clinician_id}|{predicted_class}|{confidence:.4f}"
    checksum = hashlib.sha256(raw_sig.encode("utf-8")).hexdigest()[:16].upper()
    entry = {
        "Timestamp (UTC)": ts,
        "Study ID": study_id,
        "Clinician / Node": clinician_id,
        "Source": source_label,
        "Modality": modality_name,
        "Backbone + XAI": f"{backbone_label} ({cam_method})",
        "Diagnosis": predicted_class,
        "Confidence": f"{confidence * 100:.1f}%",
        "Triage Priority": triage_priority,
        "Latency (ms)": round(latency_ms, 2),
        "Integrity Hash": f"SHA256:{checksum}",
    }
    # Avoid duplicate consecutive entry on widget rerun for identical study
    last_key = st.session_state.get("last_logged_signature")
    cur_key = f"{source_label}|{modality_name}|{backbone_label}|{cam_method}|{predicted_class}"
    if last_key != cur_key:
        st.session_state["hipaa_audit_log"].insert(0, entry)
        st.session_state["last_logged_signature"] = cur_key


def _execute_diagnostic_pipeline(
    pil_img: Image.Image,
    modality_choice: str,
    backbone_choice: str,
    cam_choice: str,
    threshold: float,
    use_clahe: bool,
    heatmap_alpha: float,
    show_contours: bool,
    show_bbox: bool,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    resolved_modality = (
        detect_modality_from_image(pil_img) if modality_choice == "Auto-Detect" else (
            "cxr" if "Chest" in modality_choice else "mri"
        )
    )
    tensor, clahe_rgb, raw_rgb = preprocess_medical_image(pil_img, use_clahe=use_clahe)
    classes = list(MODALITY_CONFIG[resolved_modality]["classes"])

    backbone_key = (
        "ensemble" if "Ensemble" in backbone_choice else (
            "resnet50" if "ResNet50" in backbone_choice else "vit"
        )
    )
    cam_key = "gradcam++" if "++" in cam_choice else "gradcam"

    if backbone_key == "ensemble":
        res_model = cached_load_model(resolved_modality, "resnet50")
        vit_model = cached_load_model(resolved_modality, "vit")
        out_res = run_inference(res_model, tensor, resolved_modality, device=DEVICE, threshold=threshold)
        out_vit = run_inference(vit_model, tensor, resolved_modality, device=DEVICE, threshold=threshold)

        avg_probs = {
            c: round(0.5 * out_res["probabilities"][c] + 0.5 * out_vit["probabilities"][c], 4)
            for c in classes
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

        hm_res = generate_gradcam_heatmap(
            res_model, tensor, "resnet50", target_class=pred_idx, method=cam_key, device=DEVICE
        )
        hm_vit = generate_gradcam_heatmap(
            vit_model, tensor, "vit", target_class=pred_idx, method=cam_key, device=DEVICE
        )
        heatmap = np.clip(0.55 * hm_res + 0.45 * hm_vit, 0.0, 1.0)
    else:
        model = cached_load_model(resolved_modality, backbone_key)
        out = run_inference(model, tensor, resolved_modality, device=DEVICE, threshold=threshold)
        pred_idx = out["predicted_index"]
        pred_class = out["predicted_class"]
        confidence = out["confidence"]
        abnormal_prob = out["abnormality_probability"]
        probabilities = out["probabilities"]
        loc = out["localization"]
        report = out["report"]
        heatmap = generate_gradcam_heatmap(
            model, tensor, backbone_key, target_class=pred_idx, method=cam_key, device=DEVICE
        )

    overlay_rgb = overlay_heatmap_and_localization(
        clahe_rgb,
        heatmap,
        loc,
        alpha=heatmap_alpha,
        show_contours=show_contours,
        show_bbox=show_bbox,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "study_id": f"RS-{uuid.uuid4().hex[:10].upper()}",
        "modality": resolved_modality,
        "modality_name": str(MODALITY_CONFIG[resolved_modality]["name"]),
        "backbone_key": backbone_key,
        "cam_key": cam_key,
        "predicted_class": pred_class,
        "confidence": confidence,
        "abnormality_probability": abnormal_prob,
        "probabilities": probabilities,
        "localization": loc,
        "report": report,
        "raw_rgb": raw_rgb,
        "clahe_rgb": clahe_rgb,
        "overlay_rgb": overlay_rgb,
        "latency_ms": latency_ms,
    }


# ---------------------------------------------------------------------------
# Sidebar Configuration
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🩻 RadiaSense Controls")
    st.caption("Explainable Dual-Modality Radiology Triage")

    modality_choice = st.selectbox(
        "Imaging Modality",
        ["Auto-Detect", "Chest X-Ray (CXR)", "Brain MRI"],
        index=0,
    )
    backbone_choice = st.selectbox(
        "Diagnostic Backbone",
        ["Dual Ensemble (ResNet50 + ViT)", "ResNet50 (CNN - layer4)", "ViT (Transformer - blocks)"],
        index=0,
    )
    cam_choice = st.radio(
        "Explainability Engine",
        ["Grad-CAM++", "Grad-CAM"],
        horizontal=True,
    )
    threshold = st.slider(
        "Abnormality Triage Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
    )

    st.divider()
    st.subheader("Imaging & Overlay Options")
    use_clahe = st.checkbox("CLAHE Contrast Enhancement", value=True)
    heatmap_alpha = st.slider("Grad-CAM Heatmap Opacity", 0.15, 0.75, 0.45, 0.05)
    show_contours = st.checkbox("Show Segmentation Contours", value=True)
    show_bbox = st.checkbox("Show Abnormality Bounding Box", value=True)

    st.divider()
    clinician_id = st.text_input("Clinician / Workstation ID", value="RAD-WS04 / Dr. A. Nair")
    st.caption(f"Inference Device: `{DEVICE}`")


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🩻 RadiaSense — Clinical Radiology Command Center")
st.markdown(
    "Dual-modality AI triage for **Chest X-Ray** (`Normal` vs. `Pneumonia / Pathology`) and "
    "**Brain MRI** (`No Tumor`, `Glioma`, `Meningioma`, `Pituitary Tumor`) with "
    "**Grad-CAM / Grad-CAM++** localization and automated structured clinical reporting."
)

tab_diag, tab_kpi, tab_audit = st.tabs([
    "🩺 Diagnostic Command Center",
    "📊 Model KPI Benchmarks & XAI Gallery",
    "🔒 HIPAA Audit Log",
])

# ---------------------------------------------------------------------------
# TAB 1: Diagnostic Command Center
# ---------------------------------------------------------------------------
with tab_diag:
    manifest = load_sample_manifest()
    sample_titles = [m["title"] for m in manifest]

    col_sel, col_up = st.columns([1.2, 1.0])
    with col_sel:
        st.subheader("1. Select Pre-Loaded Clinical Sample")
        selected_title = st.selectbox(
            "One-Click Sample X-Ray / MRI Selector",
            options=sample_titles,
            index=2 if len(sample_titles) > 2 else 0,
        )
        # Quick preset buttons for one-click triage switching
        qcols = st.columns(4)
        quick_picks = [
            ("CXR Normal", 0),
            ("CXR Pneumonia", 2),
            ("MRI Glioma", 5),
            ("MRI Meningioma", 6),
        ]
        for qc, (label_btn, idx_pick) in zip(qcols, quick_picks):
            if idx_pick < len(sample_titles):
                if qc.button(label_btn, use_container_width=True):
                    st.session_state["quick_sample_idx"] = idx_pick
                    st.rerun()

        if "quick_sample_idx" in st.session_state:
            idx_q = st.session_state.pop("quick_sample_idx")
            if 0 <= idx_q < len(sample_titles):
                selected_title = sample_titles[idx_q]

    with col_up:
        st.subheader("2. Or Upload Custom Scan")
        uploaded = st.file_uploader(
            "Upload Chest X-Ray or Brain MRI (PNG / JPG)",
            type=["png", "jpg", "jpeg"],
        )

    active_sample = next((m for m in manifest if m["title"] == selected_title), manifest[0])
    if uploaded is not None:
        pil_input = Image.open(uploaded).convert("RGB")
        source_desc = f"Uploaded: {uploaded.name}"
        gt_caption = "Custom Clinician Upload"
    else:
        pil_input = Image.open(active_sample["path"]).convert("RGB")
        source_desc = f"Sample: {active_sample['filename']}"
        gt_caption = f"Reference Label: {active_sample['ground_truth_class']} ({active_sample['region']})"

    weights_exist = (MODELS_DIR / "radiasense_resnet50_cxr.pt").exists()
    if not weights_exist:
        st.error("Trained weights not found in `models/`. Run `python -m src.model` to initialize models.")
    else:
        with st.spinner("Running dual-backbone radiology inference & Grad-CAM localization..."):
            result = _execute_diagnostic_pipeline(
                pil_img=pil_input,
                modality_choice=modality_choice,
                backbone_choice=backbone_choice,
                cam_choice=cam_choice,
                threshold=threshold,
                use_clahe=use_clahe,
                heatmap_alpha=heatmap_alpha,
                show_contours=show_contours,
                show_bbox=show_bbox,
            )

        _append_audit_entry(
            study_id=result["study_id"],
            clinician_id=clinician_id,
            modality_name=result["modality_name"],
            backbone_label=result["backbone_key"].upper(),
            cam_method=result["cam_key"].upper(),
            predicted_class=result["predicted_class"],
            confidence=result["confidence"],
            triage_priority=result["report"]["triage_priority"],
            latency_ms=result["latency_ms"],
            source_label=source_desc,
        )

        # Triage Status Banner
        triage_str = result["report"]["triage_priority"]
        banner_cls = (
            "triage-stat" if "STAT" in triage_str else (
                "triage-urgent" if "URGENT" in triage_str else "triage-routine"
            )
        )
        st.markdown(
            f"""
            <div class="{banner_cls}">
                <strong>TRIAGE PRIORITY: {triage_str}</strong> &nbsp;|&nbsp;
                Study ID: <code>{result['study_id']}</code> &nbsp;|&nbsp;
                Modality: <strong>{result['modality_name']}</strong> &nbsp;|&nbsp;
                Prediction: <strong>{result['predicted_class']}</strong> ({result['confidence']*100:.1f}% confidence) &nbsp;|&nbsp;
                Latency: <strong>{result['latency_ms']} ms</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Side-by-Side Visual Viewer
        vcol1, vcol2, vcol3 = st.columns([1.0, 1.0, 1.05])
        with vcol1:
            st.markdown("##### Original / Preprocessed Scan")
            scan_to_show = result["clahe_rgb"] if use_clahe else result["raw_rgb"]
            st.image(
                scan_to_show,
                caption=f"{'CLAHE Enhanced (224x224)' if use_clahe else 'Raw Resized (224x224)'} — {gt_caption}",
                use_container_width=True,
            )

        with vcol2:
            st.markdown(f"##### {cam_choice} + Abnormality Localization")
            loc = result["localization"]
            loc_caption = (
                f"Region: {loc['anatomical_region']} | Area: {loc['area_pct']:.1f}% | BBox: {loc['bbox']}"
                if loc["has_abnormality"]
                else "No focal abnormality detected above localization threshold"
            )
            st.image(
                result["overlay_rgb"],
                caption=loc_caption,
                use_container_width=True,
            )

        with vcol3:
            st.markdown("##### Pathology Probability Distribution")
            prob_items = list(result["probabilities"].items())
            fig_prob = go.Figure(
                go.Bar(
                    x=[v * 100.0 for _, v in prob_items],
                    y=[k for k, _ in prob_items],
                    orientation="h",
                    marker_color=[
                        "#10B981" if k.lower() in {"normal", "no tumor"} else "#EF4444"
                        for k, _ in prob_items
                    ],
                    text=[f"{v * 100:.1f}%" for _, v in prob_items],
                    textposition="auto",
                )
            )
            fig_prob.update_layout(
                height=260,
                margin=dict(l=10, r=15, t=10, b=20),
                xaxis=dict(range=[0, 105], title="Probability (%)"),
                yaxis=dict(autorange="reversed"),
                template="plotly_dark",
            )
            st.plotly_chart(fig_prob, use_container_width=True)

            m1, m2 = st.columns(2)
            m1.metric("Abnormality Risk", f"{result['abnormality_probability']*100:.1f}%")
            m2.metric("Lesion Footprint", f"{loc['area_pct']:.1f}%")

        # Structured Radiology Report
        st.divider()
        st.subheader("📋 Automated Structured Radiology Report")
        rep = result["report"]
        rc1, rc2, rc3 = st.columns(3)
        with rc1:
            st.markdown(
                f"<div class='report-card'><strong>FINDINGS</strong><br><br>{rep['findings']}</div>",
                unsafe_allow_html=True,
            )
        with rc2:
            st.markdown(
                f"<div class='report-card'><strong>IMPRESSION</strong><br><br>{rep['impression']}</div>",
                unsafe_allow_html=True,
            )
        with rc3:
            st.markdown(
                f"<div class='report-card'><strong>RECOMMENDED NEXT STEPS</strong><br><br>{rep['recommendations']}</div>",
                unsafe_allow_html=True,
            )

        dl1, dl2 = st.columns(2)
        report_txt = (
            f"RADIASENSE STRUCTURED RADIOLOGY REPORT\n"
            f"Study ID: {result['study_id']}\n"
            f"Modality: {result['modality_name']}\n"
            f"Backbone / XAI: {result['backbone_key']} / {result['cam_key']}\n"
            f"Triage Priority: {rep['triage_priority']}\n"
            f"Predicted Class: {result['predicted_class']} ({result['confidence']*100:.2f}%)\n"
            f"Anatomical Region: {rep['anatomical_region']}\n\n"
            f"FINDINGS:\n{rep['findings']}\n\n"
            f"IMPRESSION:\n{rep['impression']}\n\n"
            f"RECOMMENDED NEXT STEPS:\n{rep['recommendations']}\n"
        )
        dl1.download_button(
            "⬇️ Download Clinical Report (.txt)",
            data=report_txt,
            file_name=f"{result['study_id']}_report.txt",
            mime="text/plain",
            use_container_width=True,
        )
        payload_json = json.dumps(
            {
                "study_id": result["study_id"],
                "modality": result["modality"],
                "predicted_class": result["predicted_class"],
                "confidence": result["confidence"],
                "probabilities": result["probabilities"],
                "localization": {k: v for k, v in loc.items() if k != "binary_mask"},
                "report": rep,
                "latency_ms": result["latency_ms"],
            },
            indent=2,
        )
        dl2.download_button(
            "⬇️ Export Diagnostic JSON",
            data=payload_json,
            file_name=f"{result['study_id']}_diagnosis.json",
            mime="application/json",
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# TAB 2: Model KPI Benchmarks & XAI Gallery
# ---------------------------------------------------------------------------
with tab_kpi:
    st.subheader("Holdout Validation KPIs vs. Production Specification Targets")
    metrics_data = load_benchmark_metrics()
    if metrics_data is None:
        st.info("Run `python -m src.model` to populate `models/benchmark_metrics.json`.")
    else:
        rows = []
        for mod_key, mod_label in (("cxr", "Chest X-Ray"), ("mri", "Brain MRI")):
            for bb_key, bb_label in (("resnet50", "ResNet50 (CNN)"), ("vit", "ViT-Tiny (timm)")):
                info = metrics_data.get("models", {}).get(mod_key, {}).get(bb_key)
                if not info:
                    continue
                vm = info["val_metrics"]
                tm = info["test_metrics"]
                rows.append({
                    "Modality": mod_label,
                    "Backbone": bb_label,
                    "Val Acc": vm["accuracy"],
                    "Test Acc": tm["accuracy"],
                    "Val ROC-AUC": vm["roc_auc"],
                    "Test ROC-AUC": tm["roc_auc"],
                    "Dice Score": vm["dice_score"],
                    "BLEU-4 Score": vm["bleu4_score"],
                    "Latency (ms)": vm["avg_latency_ms"],
                    "Weights (MB)": info["weight_size_mb"],
                })
        df_kpi = pd.DataFrame(rows)

        if not df_kpi.empty:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric(
                "Mean Validation Accuracy",
                f"{df_kpi['Val Acc'].mean()*100:.1f}%",
                f"+{(df_kpi['Val Acc'].mean()-0.88)*100:.1f}% vs 88% target",
            )
            k2.metric(
                "Mean Validation ROC-AUC",
                f"{df_kpi['Val ROC-AUC'].mean():.3f}",
                f"+{(df_kpi['Val ROC-AUC'].mean()-0.92):.3f} vs 0.92 target",
            )
            k3.metric(
                "Mean Dice Localization",
                f"{df_kpi['Dice Score'].mean():.3f}",
                "Mask vs Ground Truth",
            )
            k4.metric(
                "Mean BLEU-4 Clinical Report",
                f"{df_kpi['BLEU-4 Score'].mean():.3f}",
                "Automated NLG Score",
            )

            st.dataframe(df_kpi, use_container_width=True, hide_index=True)

            fig_kpi = go.Figure()
            model_labels = [f"{r['Modality']} — {r['Backbone']}" for r in rows]
            for metric_col, color in [
                ("Val Acc", "#38BDF8"),
                ("Val ROC-AUC", "#34D399"),
                ("Dice Score", "#A78BFA"),
                ("BLEU-4 Score", "#FBBF24"),
            ]:
                fig_kpi.add_trace(
                    go.Bar(
                        name=metric_col,
                        x=model_labels,
                        y=[r[metric_col] for r in rows],
                        marker_color=color,
                    )
                )
            fig_kpi.update_layout(
                barmode="group",
                yaxis=dict(range=[0, 1.08], title="Score"),
                template="plotly_dark",
                height=380,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_kpi, use_container_width=True)

    st.divider()
    st.subheader("Saved Grad-CAM & Grad-CAM++ Benchmark Comparisons (`assets/`)")
    for asset_name, caption in [
        ("cxr_gradcam_benchmark.png", "Chest X-Ray Benchmark: Original vs CLAHE vs ResNet50 GradCAM/GradCAM++ vs ViT GradCAM++ vs Segmentation"),
        ("mri_gradcam_benchmark.png", "Brain MRI Benchmark: Glioma, Meningioma & Pituitary Tumor Localization Comparisons"),
        ("kpi_benchmark_chart.png", "Validation KPI Summary Chart"),
    ]:
        p = ASSETS_DIR / asset_name
        if p.exists():
            st.image(str(p), caption=caption, use_container_width=True)


# ---------------------------------------------------------------------------
# TAB 3: HIPAA Audit Log Simulation
# ---------------------------------------------------------------------------
with tab_audit:
    st.subheader("🔒 Simulated HIPAA-Compliant Diagnostic Audit Trail")
    st.markdown(
        "Every AI-assisted radiology inference is logged with an anonymized Study ID, "
        "clinician/workstation identifier, model provenance, triage priority, and SHA-256 integrity hash."
    )
    _init_audit_log()
    audit_rows = st.session_state["hipaa_audit_log"]
    if not audit_rows:
        st.info("No diagnostic events recorded yet in this session. Inspect a scan in the Command Center tab.")
    else:
        df_audit = pd.DataFrame(audit_rows)
        st.dataframe(df_audit, use_container_width=True, hide_index=True)
        a1, a2 = st.columns([1, 3])
        a1.download_button(
            "⬇️ Export HIPAA Audit Log (.csv)",
            data=df_audit.to_csv(index=False),
            file_name="radiasense_hipaa_audit_log.csv",
            mime="text/csv",
            use_container_width=True,
        )
        if a2.button("Clear Session Audit Trail"):
            st.session_state["hipaa_audit_log"] = []
            st.session_state.pop("last_logged_signature", None)
            st.rerun()
