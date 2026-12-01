"""
RadiaSense Explainability Engine (Grad-CAM & Grad-CAM++).

Integrates `pytorch-grad-cam` for both:
- ResNet50 CNN (`model.backbone.layer4[-1]`)
- Vision Transformer via timm (`model.backbone.blocks[-1].norm1` with patch token reshape)

Produces high-resolution heatmap overlays, segmentation contours/bounding boxes,
and multi-panel benchmark visual comparisons saved into `assets/`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.data_loader import preprocess_medical_image
from src.model import (
    extract_localization_metadata,
    get_device,
    load_trained_model,
    run_inference,
)


def vit_reshape_transform(tensor: torch.Tensor, height: int = 14, width: int = 14) -> torch.Tensor:
    """
    Reshapes ViT token activations `(B, 1 + H*W, C)` into spatial `(B, C, H, W)`
    feature maps by discarding the CLS token for Grad-CAM / Grad-CAM++.
    """
    patch_tokens = tensor[:, 1:, :]
    n_tokens = patch_tokens.shape[1]
    side = int(math.sqrt(n_tokens))
    if side * side == n_tokens:
        height, width = side, side
    result = patch_tokens.reshape(tensor.size(0), height, width, patch_tokens.size(2))
    return result.transpose(2, 3).transpose(1, 2).contiguous()


def _get_target_layer_and_transform(model: torch.nn.Module, backbone_name: str):
    name = backbone_name.lower().strip()
    if name == "resnet50":
        target_layer = model.backbone.layer4[-1] if hasattr(model, "backbone") else model.layer4[-1]
        return [target_layer], None
    if name == "vit":
        target_layer = model.backbone.blocks[-1].norm1 if hasattr(model, "backbone") else model.blocks[-1].norm1
        return [target_layer], vit_reshape_transform
    raise ValueError(f"Unsupported backbone '{backbone_name}' for Grad-CAM.")


def generate_gradcam_heatmap(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    backbone_name: str,
    target_class: Optional[int] = None,
    method: str = "gradcam++",
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """
    Computes a 224x224 normalized Grad-CAM or Grad-CAM++ activation map in [0, 1].
    Supports both ResNet50 `layer4` and ViT `blocks`.
    """
    dev = device or get_device()
    model.eval()
    model.to(dev)

    batch = input_tensor.unsqueeze(0).to(dev) if input_tensor.ndim == 3 else input_tensor.to(dev)
    batch.requires_grad_(True)

    target_layers, reshape_fn = _get_target_layer_and_transform(model, backbone_name)
    cam_cls = GradCAMPlusPlus if method.lower().replace("-", "") in {"gradcam++", "gradcampp"} else GradCAM
    targets = [ClassifierOutputTarget(int(target_class))] if target_class is not None else None

    with cam_cls(
        model=model,
        target_layers=target_layers,
        reshape_transform=reshape_fn,
    ) as cam:
        grayscale_cam = cam(input_tensor=batch, targets=targets)[0]

    grayscale_cam = np.nan_to_num(grayscale_cam, nan=0.0, posinf=1.0, neginf=0.0)
    cam_min, cam_max = float(grayscale_cam.min()), float(grayscale_cam.max())
    if cam_max - cam_min > 1e-6:
        grayscale_cam = (grayscale_cam - cam_min) / (cam_max - cam_min)
    else:
        grayscale_cam = np.zeros_like(grayscale_cam, dtype=np.float32)
    return grayscale_cam.astype(np.float32)


def overlay_heatmap_and_localization(
    base_rgb_uint8: np.ndarray,
    heatmap: np.ndarray,
    localization: Optional[Dict[str, Any]] = None,
    alpha: float = 0.45,
    show_contours: bool = True,
    show_bbox: bool = True,
) -> np.ndarray:
    """
    Blends a Grad-CAM heatmap onto the RGB scan and draws optional abnormality
    segmentation contours and bounding box annotation.
    """
    h, w = base_rgb_uint8.shape[:2]
    hm_resized = cv2.resize(heatmap.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    hm_resized = np.clip(hm_resized, 0.0, 1.0)
    rgb_float = np.clip(base_rgb_uint8.astype(np.float32) / 255.0, 0.0, 1.0)

    blended = show_cam_on_image(
        rgb_float,
        hm_resized,
        use_rgb=True,
        colormap=cv2.COLORMAP_JET,
        image_weight=1.0 - alpha,
    )
    canvas = blended.copy()

    if localization and localization.get("has_abnormality"):
        binary_mask = localization.get("binary_mask")
        if show_contours and binary_mask is not None:
            mask_u8 = cv2.resize(binary_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas, contours, -1, (0, 255, 210), 2)

        bbox = localization.get("bbox")
        if show_bbox and bbox is not None:
            x, y, bw, bh = bbox
            cv2.rectangle(canvas, (x, y), (x + bw, y + bh), (255, 220, 40), 2)
            region_label = localization.get("anatomical_region", "Abnormality")
            label_y = max(14, y - 6)
            cv2.putText(
                canvas,
                region_label[:26],
                (max(4, x), label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (255, 235, 90),
                1,
                cv2.LINE_AA,
            )

    return canvas


def _plot_modality_benchmark(
    sample_entries: List[Dict[str, Any]],
    modality: str,
    models_dir: Union[str, Path],
    out_path: Path,
    device: torch.device,
) -> None:
    """Renders a high-resolution multi-panel XAI comparison figure for a modality."""
    resnet_model, _ = load_trained_model(modality, "resnet50", models_dir=models_dir, device=device)
    vit_model, _ = load_trained_model(modality, "vit", models_dir=models_dir, device=device)

    n_rows = len(sample_entries)
    cols = [
        "Original Scan",
        "CLAHE Preprocessed",
        "ResNet50 Grad-CAM",
        "ResNet50 Grad-CAM++",
        "ViT Grad-CAM++",
        "Segmentation + BBox",
    ]
    fig, axes = plt.subplots(n_rows, len(cols), figsize=(18, 3.2 * n_rows), dpi=160)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    fig.patch.set_facecolor("#0E1117")
    for r_idx, entry in enumerate(sample_entries):
        tensor, clahe_rgb, raw_rgb = preprocess_medical_image(entry["path"], use_clahe=True)
        res_out = run_inference(resnet_model, tensor, modality, device=device)
        vit_out = run_inference(vit_model, tensor, modality, device=device)

        res_cam = generate_gradcam_heatmap(
            resnet_model, tensor, "resnet50", target_class=res_out["predicted_index"], method="gradcam", device=device
        )
        res_campp = generate_gradcam_heatmap(
            resnet_model, tensor, "resnet50", target_class=res_out["predicted_index"], method="gradcam++", device=device
        )
        vit_campp = generate_gradcam_heatmap(
            vit_model, tensor, "vit", target_class=vit_out["predicted_index"], method="gradcam++", device=device
        )

        ov_res_cam = overlay_heatmap_and_localization(clahe_rgb, res_cam, None, alpha=0.45)
        ov_res_campp = overlay_heatmap_and_localization(clahe_rgb, res_campp, None, alpha=0.45)
        ov_vit_campp = overlay_heatmap_and_localization(clahe_rgb, vit_campp, None, alpha=0.45)
        ens_seg = 0.15 * res_out["seg_prob_map"] + 0.85 * vit_out["seg_prob_map"]
        ens_cls = vit_out["predicted_class"] if vit_out["confidence"] >= res_out["confidence"] else res_out["predicted_class"]
        ens_loc = extract_localization_metadata(ens_seg, modality, ens_cls, threshold=0.38)
        ov_seg = overlay_heatmap_and_localization(
            clahe_rgb,
            ens_seg,
            ens_loc,
            alpha=0.35,
            show_contours=True,
            show_bbox=True,
        )

        panels = [raw_rgb, clahe_rgb, ov_res_cam, ov_res_campp, ov_vit_campp, ov_seg]
        for c_idx, (panel, col_title) in enumerate(zip(panels, cols)):
            ax = axes[r_idx, c_idx]
            ax.imshow(panel)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#2A3242")
            if r_idx == 0:
                ax.set_title(col_title, color="#E6EDF3", fontsize=10, fontweight="bold", pad=8)
            if c_idx == 0:
                short_region = entry.get("region", "").split("(")[0].strip()
                short_title = f"{entry.get('ground_truth_class', '')}\n{short_region}"
                ax.set_ylabel(short_title, color="#93C5FD", fontsize=8.5, fontweight="bold")

    modality_title = "Chest X-Ray" if modality == "cxr" else "Brain MRI"
    fig.suptitle(
        f"RadiaSense Explainability Benchmark — {modality_title} (ResNet50 layer4 vs. ViT blocks)",
        color="#F8FAFC",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def _plot_kpi_benchmark_chart(metrics_path: Path, out_path: Path) -> None:
    """Plots ResNet50 vs ViT KPI comparison chart across modalities."""
    if not metrics_path.exists():
        return
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    models_data = data.get("models", {})

    labels: List[str] = []
    acc_vals: List[float] = []
    auc_vals: List[float] = []
    dice_vals: List[float] = []
    bleu_vals: List[float] = []

    for mod, mod_label in (("cxr", "CXR"), ("mri", "MRI")):
        for bb, bb_label in (("resnet50", "ResNet50"), ("vit", "ViT")):
            entry = models_data.get(mod, {}).get(bb, {}).get("val_metrics")
            if not entry:
                continue
            labels.append(f"{mod_label}\n{bb_label}")
            acc_vals.append(entry["accuracy"])
            auc_vals.append(entry["roc_auc"])
            dice_vals.append(entry["dice_score"])
            bleu_vals.append(entry["bleu4_score"])

    if not labels:
        return

    x = np.arange(len(labels))
    width = 0.19
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=160)
    fig.patch.set_facecolor("#0E1117")
    ax.set_facecolor("#161B22")

    b1 = ax.bar(x - 1.5 * width, acc_vals, width, label="Val Accuracy", color="#38BDF8")
    b2 = ax.bar(x - 0.5 * width, auc_vals, width, label="ROC-AUC", color="#34D399")
    b3 = ax.bar(x + 0.5 * width, dice_vals, width, label="Dice Localization", color="#A78BFA")
    b4 = ax.bar(x + 1.5 * width, bleu_vals, width, label="BLEU-4 Report", color="#FBBF24")

    ax.axhline(0.88, color="#38BDF8", linestyle="--", linewidth=1.0, alpha=0.75, label="Acc Target (0.88)")
    ax.axhline(0.92, color="#34D399", linestyle=":", linewidth=1.2, alpha=0.85, label="AUC Target (0.92)")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#E6EDF3",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, color="#E6EDF3", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0.0, 1.24)
    ax.set_ylabel("Score", color="#E6EDF3", fontsize=10)
    ax.tick_params(axis="y", colors="#CBD5E1")
    ax.grid(axis="y", color="#2A3242", linestyle="-", linewidth=0.6, alpha=0.6)
    ax.set_title(
        "RadiaSense Dual-Modality Model Validation KPIs",
        color="#F8FAFC",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )
    ax.legend(
        loc="upper center",
        ncol=3,
        facecolor="#0E1117",
        edgecolor="#30363D",
        labelcolor="#E6EDF3",
        fontsize=8.2,
    )
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363D")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def generate_benchmark_visuals(
    models_dir: Union[str, Path] = "models",
    data_dir: Union[str, Path] = "data",
    assets_dir: Union[str, Path] = "assets",
) -> List[str]:
    """Generates and saves all XAI and KPI benchmark visuals into `assets/`."""
    manifest_path = Path(data_dir) / "sample_images" / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Sample manifest not found at {manifest_path}.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    device = get_device()
    assets = Path(assets_dir)
    saved: List[str] = []

    cxr_samples = [m for m in manifest if m["modality"] == "cxr"]
    # Pick 1 normal + 2 pneumonia cases
    cxr_pick = [m for m in cxr_samples if m["ground_truth_label"] == 0][:1] + [
        m for m in cxr_samples if m["ground_truth_label"] > 0
    ][:2]
    if cxr_pick:
        cxr_out = assets / "cxr_gradcam_benchmark.png"
        _plot_modality_benchmark(cxr_pick, "cxr", models_dir, cxr_out, device)
        saved.append(str(cxr_out).replace("\\", "/"))

    mri_samples = [m for m in manifest if m["modality"] == "mri"]
    # Pick Glioma, Meningioma, Pituitary (plus Normal if needed)
    mri_pick = [m for m in mri_samples if m["ground_truth_label"] > 0][:3]
    if mri_pick:
        mri_out = assets / "mri_gradcam_benchmark.png"
        _plot_modality_benchmark(mri_pick, "mri", models_dir, mri_out, device)
        saved.append(str(mri_out).replace("\\", "/"))

    kpi_out = assets / "kpi_benchmark_chart.png"
    _plot_kpi_benchmark_chart(Path(models_dir) / "benchmark_metrics.json", kpi_out)
    if kpi_out.exists():
        saved.append(str(kpi_out).replace("\\", "/"))

    print(f"Generated benchmark visuals: {saved}")
    return saved


if __name__ == "__main__":
    generate_benchmark_visuals()
