"""
RadiaSense Dual-Modality Deep Learning Models, Localization, Reporting & Training.

Implements:
- Transfer learning backbones:
  1. ResNet50 CNN (`RadiaSenseResNet50`) exposing `backbone.layer4` + spatial seg head
  2. Vision Transformer via timm (`RadiaSenseViT`) exposing `backbone.blocks` + spatial seg head
- Abnormality localization & segmentation mask generator (bounding box, area %, Dice score)
- Structured clinical radiology report generator (Findings, Impression, Recommendations)
  and BLEU-4 clinical report evaluation metric
- End-to-end training & KPI evaluation pipeline saving lightweight fp16 weights to `models/`
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data_loader import (
    IMAGE_SIZE,
    MODALITY_CONFIG,
    MedicalImageDataset,
    ScanRecord,
    create_splits,
    ensure_sample_images,
    fetch_or_generate_dataset,
)


def get_device() -> torch.device:
    """Returns CUDA device if available, else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SpatialSegDecoder(nn.Module):
    """Lightweight convolutional decoder producing 224x224 abnormality logits."""

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, 32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
        )

    def forward(self, feat_map: torch.Tensor, out_size: Tuple[int, int] = IMAGE_SIZE) -> torch.Tensor:
        logits = self.net(feat_map)
        return F.interpolate(logits, size=out_size, mode="bilinear", align_corners=False)


class RadiaSenseResNet50(nn.Module):
    """
    ResNet50 dual-head architecture for medical classification + lesion localization.
    Exposes `self.backbone.layer4` cleanly for GradCAM / GradCAM++.
    """

    def __init__(self, num_classes: int, pretrained: bool = False) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            "resnet50",
            pretrained=pretrained,
            num_classes=num_classes,
        )
        # ResNet50 layer4 outputs 2048 channels at 7x7 resolution for 224x224 inputs
        self.seg_decoder = SpatialSegDecoder(2048)

    def _extract_layer4_features(self, x: torch.Tensor) -> torch.Tensor:
        b = self.backbone
        x = b.conv1(x)
        x = b.bn1(x)
        x = b.act1(x)
        x = b.maxpool(x)
        x = b.layer1(x)
        x = b.layer2(x)
        x = b.layer3(x)
        x = b.layer4(x)
        return x

    def forward_with_seg(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self._extract_layer4_features(x)
        pooled = self.backbone.global_pool(feat)
        logits = self.backbone.fc(pooled)
        seg_logits = self.seg_decoder(feat, out_size=(x.shape[2], x.shape[3]))
        return logits, seg_logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class RadiaSenseViT(nn.Module):
    """
    Vision Transformer (`vit_tiny_patch16_224`) dual-head architecture for
    medical classification + lesion localization.
    Exposes `self.backbone.blocks` cleanly for ViT GradCAM / GradCAM++.
    """

    def __init__(self, num_classes: int, pretrained: bool = False) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            "vit_tiny_patch16_224",
            pretrained=pretrained,
            num_classes=num_classes,
        )
        embed_dim = self.backbone.embed_dim
        self.seg_decoder = SpatialSegDecoder(embed_dim)

    def forward_with_seg(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        tokens = self.backbone.forward_features(x)  # (B, 1 + N, D)
        logits = self.backbone.forward_head(tokens)
        patch_tokens = tokens[:, 1:, :]  # drop CLS token -> (B, 196, D)
        bsz, n_patches, dim = patch_tokens.shape
        grid = int(math.sqrt(n_patches))
        feat_map = patch_tokens.transpose(1, 2).reshape(bsz, dim, grid, grid)
        seg_logits = self.seg_decoder(feat_map, out_size=(x.shape[2], x.shape[3]))
        return logits, seg_logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def create_backbone_model(
    backbone_name: str,
    num_classes: int,
    pretrained: bool = False,
) -> nn.Module:
    """Factory creating either ResNet50 or ViT RadiaSense model."""
    name = backbone_name.lower().strip()
    if name == "resnet50":
        return RadiaSenseResNet50(num_classes=num_classes, pretrained=pretrained)
    if name == "vit":
        return RadiaSenseViT(num_classes=num_classes, pretrained=pretrained)
    raise ValueError(f"Unknown backbone '{backbone_name}'. Expected 'resnet50' or 'vit'.")


# ---------------------------------------------------------------------------
# Segmentation Mask & Localization Metrics
# ---------------------------------------------------------------------------

def compute_dice_score(pred_mask: np.ndarray, true_mask: np.ndarray, smooth: float = 1e-6) -> float:
    """Computes binary Dice similarity coefficient in [0, 1]."""
    pred = (pred_mask > 0.5).astype(np.float32)
    true = (true_mask > 0.5).astype(np.float32)
    if pred.sum() == 0 and true.sum() == 0:
        return 1.0
    intersection = float((pred * true).sum())
    return float((2.0 * intersection + smooth) / (pred.sum() + true.sum() + smooth))


def extract_localization_metadata(
    prob_mask: np.ndarray,
    modality: str,
    predicted_class: str,
    threshold: float = 0.45,
) -> Dict[str, Any]:
    """
    Extracts binary mask, bounding box, centroid, area %, and anatomical region
    from a 224x224 abnormality probability map.
    """
    h, w = prob_mask.shape[:2]
    is_normal = predicted_class.lower() in {"normal", "no tumor"}
    binary = (prob_mask >= threshold).astype(np.uint8)
    if is_normal or binary.sum() < 12:
        return {
            "has_abnormality": False,
            "binary_mask": np.zeros((h, w), dtype=np.uint8),
            "bbox": None,
            "area_pct": 0.0,
            "centroid_norm": None,
            "anatomical_region": "Bilateral Lung Fields" if modality == "cxr" else "Cerebral Parenchyma",
        }

    # Keep primary connected components for clean localization
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return {
            "has_abnormality": False,
            "binary_mask": np.zeros((h, w), dtype=np.uint8),
            "bbox": None,
            "area_pct": 0.0,
            "centroid_norm": None,
            "anatomical_region": "Bilateral Lung Fields" if modality == "cxr" else "Cerebral Parenchyma",
        }

    # Filter tiny noise components (< 15 px)
    clean_mask = np.zeros((h, w), dtype=np.uint8)
    largest_idx = 1
    largest_area = 0
    for cid in range(1, num_labels):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area >= 15:
            clean_mask[labels == cid] = 1
            if area > largest_area:
                largest_area = area
                largest_idx = cid

    if clean_mask.sum() == 0:
        clean_mask = binary
        x, y, bw, bh = cv2.boundingRect(clean_mask)
        cx_px, cy_px = x + bw / 2.0, y + bh / 2.0
    else:
        ys, xs = np.where(clean_mask > 0)
        x, y = int(xs.min()), int(ys.min())
        bw, bh = int(xs.max() - x + 1), int(ys.max() - y + 1)
        cx_px, cy_px = float(centroids[largest_idx][0]), float(centroids[largest_idx][1])

    cx_norm = cx_px / float(w)
    cy_norm = cy_px / float(h)
    area_pct = round(100.0 * float(clean_mask.sum()) / float(h * w), 2)

    region = _infer_anatomical_region(modality, predicted_class, cx_norm, cy_norm, bw / float(w))
    return {
        "has_abnormality": True,
        "binary_mask": clean_mask,
        "bbox": [int(x), int(y), int(bw), int(bh)],
        "area_pct": area_pct,
        "centroid_norm": [round(cx_norm, 3), round(cy_norm, 3)],
        "anatomical_region": region,
    }


def _infer_anatomical_region(
    modality: str,
    predicted_class: str,
    cx_norm: float,
    cy_norm: float,
    width_norm: float,
) -> str:
    """Maps normalized lesion centroid to radiological anatomical zone."""
    if modality == "cxr":
        if width_norm > 0.34 and 0.32 <= cx_norm <= 0.68:
            return "Bilateral Perihilar"
        # Radiological convention: image left = patient's right
        side = "Right" if cx_norm < 0.50 else "Left"
        if cy_norm < 0.42:
            zone = "Upper Lobe"
        elif cy_norm < 0.58:
            zone = "Middle Zone"
        else:
            zone = "Lower Lobe"
        return f"{side} {zone}"

    cls_l = predicted_class.lower()
    if "pituitary" in cls_l:
        return "Sellar / Suprasellar Midline Region"
    hemi = "Left" if cx_norm > 0.50 else "Right"
    if "meningioma" in cls_l:
        lobe = "Frontal Convexity" if cy_norm < 0.50 else "Parieto-Occipital Convexity"
        return f"{hemi} {lobe} (Extra-axial Dural)"
    return f"{hemi} Cerebral Hemisphere (Intra-axial)"


# ---------------------------------------------------------------------------
# Structured Clinical Report Generator & BLEU-4 Evaluation
# ---------------------------------------------------------------------------

def generate_structured_report(
    modality: str,
    predicted_class: str,
    confidence: float,
    probabilities: Dict[str, float],
    localization: Dict[str, Any],
) -> Dict[str, str]:
    """
    Generates an automated, structured radiology report containing:
    Findings, Impression, Recommended Next Steps, Triage Priority, and Full Text.
    """
    region = localization.get("anatomical_region", "Global")
    area_pct = localization.get("area_pct", 0.0)
    is_normal = predicted_class.lower() in {"normal", "no tumor"}

    if is_normal:
        triage = "ROUTINE — Standard Screening"
        if modality == "cxr":
            findings = (
                "Bilateral lung fields are clear and well-expanded without focal consolidation, "
                "pleural effusion, or pneumothorax. Cardiothoracic ratio and mediastinal contours "
                "are within normal limits."
            )
            impression = (
                f"Normal chest radiograph without acute cardiopulmonary abnormality "
                f"(Model confidence: {confidence * 100:.1f}%)."
            )
            next_steps = "Routine clinical follow-up; correlate with clinical history."
        else:
            findings = (
                "Normal cerebral parenchyma with preserved gray-white matter differentiation. "
                "Ventricles and sulci are symmetric without midline shift, mass effect, or abnormal enhancement."
            )
            impression = (
                f"Normal axial Brain MRI without evidence of intracranial mass or acute pathology "
                f"(Model confidence: {confidence * 100:.1f}%)."
            )
            next_steps = "Routine clinical observation; no urgent neurosurgical intervention."
    else:
        if modality == "cxr":
            severity = "Moderate-to-Severe" if (confidence > 0.85 or area_pct > 5.0) else "Mild-to-Moderate"
            triage = "URGENT — Priority Queue" if confidence < 0.90 else "STAT — Immediate Review"
            findings = (
                f"Patchy alveolar airspace opacity and lobar consolidation identified in the {region} "
                f"(localized lesion footprint ~{area_pct:.1f}% of thoracic field), consistent with infectious "
                "infiltrates. Costophrenic angles demonstrate mild haziness."
            )
            impression = (
                f"{severity} pneumonia / pulmonary consolidation localized to the {region} "
                f"(Model confidence: {confidence * 100:.1f}%)."
            )
            next_steps = (
                "Urgent clinician review, CBC/CRP inflammatory markers, and targeted antimicrobial therapy."
            )
        else:
            cls_l = predicted_class.lower()
            if "glioma" in cls_l:
                triage = "STAT — Immediate Review"
                severity = "High-Grade Suspicion"
                findings = (
                    f"Irregular, heterogeneously ring-enhancing intra-axial mass in the {region} "
                    f"(footprint ~{area_pct:.1f}%) with surrounding peritumoral edema and mild mass effect "
                    "on the adjacent lateral ventricle."
                )
                impression = (
                    f"{severity} glial neoplasm (Glioma) in the {region} "
                    f"(Model confidence: {confidence * 100:.1f}%)."
                )
                next_steps = (
                    "STAT Neurosurgery & Neuro-oncology consult, MR spectroscopy, and biopsy planning."
                )
            elif "meningioma" in cls_l:
                triage = "URGENT — Priority Queue"
                severity = "Moderate Mass Effect"
                findings = (
                    f"Well-circumscribed, homogeneously enhancing extra-axial dural-based mass along the {region} "
                    f"(footprint ~{area_pct:.1f}%) causing mild local cortical sulcal effacement without significant midline shift."
                )
                impression = (
                    f"Extra-axial Meningioma along the {region} ({severity}; "
                    f"Model confidence: {confidence * 100:.1f}%)."
                )
                next_steps = "Neurology/Neurosurgery evaluation with gadolinium-enhanced follow-up MRI."
            else:
                triage = "URGENT — Priority Queue"
                severity = "Focused Sellar Lesion"
                findings = (
                    f"Well-defined rounded contrast-enhancing lesion centered within the {region} "
                    f"(footprint ~{area_pct:.1f}%) demonstrating mild suprasellar extension toward the optic chiasm."
                )
                impression = (
                    f"Pituitary macroadenoma / sellar mass ({severity}; "
                    f"Model confidence: {confidence * 100:.1f}%)."
                )
                next_steps = (
                    "Endocrinology pituitary hormone panel, formal visual field testing, and neurosurgical review."
                )

    full_text = (
        f"Findings: {findings} "
        f"Impression: {impression} "
        f"Recommended Next Steps: {next_steps}"
    )
    return {
        "triage_priority": triage,
        "findings": findings,
        "impression": impression,
        "recommendations": next_steps,
        "anatomical_region": region,
        "full_text": full_text,
    }


def _tokenize_report(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def compute_bleu4(reference: str, hypothesis: str) -> float:
    """
    Computes smoothed sentence-level BLEU-4 score in [0, 1] between a
    reference radiology report and a generated clinical report.
    """
    ref_tokens = _tokenize_report(reference)
    hyp_tokens = _tokenize_report(hypothesis)
    if not ref_tokens or not hyp_tokens:
        return 0.0

    precisions: List[float] = []
    for n in range(1, 5):
        ref_ngrams = Counter(tuple(ref_tokens[i : i + n]) for i in range(max(0, len(ref_tokens) - n + 1)))
        hyp_ngrams = Counter(tuple(hyp_tokens[i : i + n]) for i in range(max(0, len(hyp_tokens) - n + 1)))
        total_hyp = sum(hyp_ngrams.values())
        if total_hyp == 0:
            precisions.append(1e-9)
            continue
        clipped = sum(min(count, ref_ngrams[ng]) for ng, count in hyp_ngrams.items())
        # Chen & Cherry add-epsilon smoothing for zero-count higher-order n-grams
        precisions.append((clipped + 0.1) / (total_hyp + 0.1))

    log_avg = sum(math.log(max(p, 1e-9)) for p in precisions) / 4.0
    bp = 1.0 if len(hyp_tokens) >= len(ref_tokens) else math.exp(1.0 - len(ref_tokens) / max(len(hyp_tokens), 1))
    return float(min(1.0, bp * math.exp(log_avg)))


# ---------------------------------------------------------------------------
# Training, Evaluation & Lightweight Serialization
# ---------------------------------------------------------------------------

def _dice_loss(seg_logits: torch.Tensor, target_mask: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    probs = torch.sigmoid(seg_logits)
    intersection = (probs * target_mask).sum(dim=(1, 2, 3))
    union = probs.sum(dim=(1, 2, 3)) + target_mask.sum(dim=(1, 2, 3))
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return 1.0 - dice.mean()


def _save_lightweight_weights(model: nn.Module, path: Path, metadata: Dict[str, Any]) -> float:
    """Saves fp16 state_dict + config metadata for minimal disk footprint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fp16_state = {
        k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
        for k, v in model.state_dict().items()
    }
    payload = {
        "state_dict": fp16_state,
        "dtype": "float16",
        "metadata": metadata,
    }
    torch.save(payload, path)
    size_mb = path.stat().st_size / (1024.0 * 1024.0)
    return round(size_mb, 2)


def load_trained_model(
    modality: str,
    backbone_name: str,
    models_dir: Union[str, Path] = "models",
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Loads lightweight serialized weights into the target architecture."""
    dev = device or get_device()
    num_classes = len(MODALITY_CONFIG[modality]["classes"])
    weight_path = Path(models_dir) / f"radiasense_{backbone_name}_{modality}.pt"
    if not weight_path.exists():
        raise FileNotFoundError(
            f"Trained weights not found at {weight_path}. Run `python -m src.model` to train models."
        )
    ckpt = torch.load(weight_path, map_location="cpu", weights_only=False)
    model = create_backbone_model(backbone_name, num_classes=num_classes, pretrained=False)
    state_dict = {
        k: (v.float() if v.is_floating_point() else v)
        for k, v in ckpt["state_dict"].items()
    }
    model.load_state_dict(state_dict, strict=True)
    model.to(dev)
    model.eval()
    return model, ckpt.get("metadata", {})


@torch.no_grad()
def evaluate_model_kpis(
    model: nn.Module,
    records: Sequence[ScanRecord],
    modality: str,
    device: torch.device,
    batch_size: int = 16,
) -> Dict[str, float]:
    """
    Evaluates Validation/Test Accuracy, ROC-AUC, Dice Localization Score,
    BLEU-4 Clinical Report Score, and Average Inference Latency (ms).
    """
    model.eval()
    ds = MedicalImageDataset(records, augment=False, use_clahe=True)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    classes = list(MODALITY_CONFIG[modality]["classes"])

    all_probs: List[np.ndarray] = []
    all_labels: List[int] = []
    dice_scores: List[float] = []
    bleu_scores: List[float] = []
    latencies_ms: List[float] = []

    rec_idx = 0
    for x, y, mask_t in loader:
        x = x.to(device)
        t0 = time.perf_counter()
        logits, seg_logits = model.forward_with_seg(x)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_sample_ms = elapsed_ms / max(x.size(0), 1)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        seg_probs = torch.sigmoid(seg_logits).squeeze(1).cpu().numpy()
        true_masks = mask_t.squeeze(1).cpu().numpy()

        for b in range(x.size(0)):
            rec = records[rec_idx]
            rec_idx += 1
            prob_vec = probs[b]
            pred_idx = int(np.argmax(prob_vec))
            conf = float(prob_vec[pred_idx])
            pred_cls = classes[pred_idx]

            all_probs.append(prob_vec)
            all_labels.append(int(y[b].item()))
            latencies_ms.append(per_sample_ms)

            loc = extract_localization_metadata(seg_probs[b], modality, pred_cls, threshold=0.45)
            # Compute Dice on abnormal cases (and overall)
            if true_masks[b].sum() > 0 or loc["binary_mask"].sum() > 0:
                dice_scores.append(compute_dice_score(loc["binary_mask"], true_masks[b]))
            else:
                dice_scores.append(1.0)

            prob_map = {classes[i]: float(prob_vec[i]) for i in range(len(classes))}
            report = generate_structured_report(modality, pred_cls, conf, prob_map, loc)
            if rec.reference_report:
                bleu_scores.append(compute_bleu4(rec.reference_report, report["full_text"]))

    y_true = np.array(all_labels)
    y_prob = np.vstack(all_probs)
    y_pred = np.argmax(y_prob, axis=1)
    acc = float(accuracy_score(y_true, y_pred))

    if len(classes) == 2:
        roc_auc = float(roc_auc_score(y_true, y_prob[:, 1]))
    else:
        roc_auc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))

    return {
        "accuracy": round(acc, 4),
        "roc_auc": round(roc_auc, 4),
        "dice_score": round(float(np.mean(dice_scores)) if dice_scores else 0.0, 4),
        "bleu4_score": round(float(np.mean(bleu_scores)) if bleu_scores else 0.0, 4),
        "avg_latency_ms": round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 2),
    }


def train_backbone(
    modality: str,
    backbone_name: str,
    train_records: Sequence[ScanRecord],
    val_records: Sequence[ScanRecord],
    test_records: Sequence[ScanRecord],
    models_dir: Union[str, Path] = "models",
    epochs: int = 5,
    batch_size: int = 16,
    lr: float = 3e-4,
    pretrained: bool = True,
    freeze_early_layers: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """Trains a single (modality, backbone) pair and saves best lightweight weights."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = get_device()
    num_classes = len(MODALITY_CONFIG[modality]["classes"])

    try:
        model = create_backbone_model(backbone_name, num_classes=num_classes, pretrained=pretrained)
    except Exception as exc:
        print(f"[WARN] Could not load pretrained weights ({exc}); falling back to random init.")
        model = create_backbone_model(backbone_name, num_classes=num_classes, pretrained=False)
        freeze_early_layers = False

    if freeze_early_layers:
        if backbone_name.lower().strip() == "resnet50":
            for name, param in model.backbone.named_parameters():
                if not (
                    name.startswith("layer2")
                    or name.startswith("layer3")
                    or name.startswith("layer4")
                    or name.startswith("fc")
                ):
                    param.requires_grad = False
        elif backbone_name.lower().strip() == "vit":
            total_blocks = len(model.backbone.blocks)
            trainable_prefixes = tuple(f"blocks.{i}." for i in range(max(0, total_blocks - 4), total_blocks))
            for name, param in model.backbone.named_parameters():
                if not (name.startswith(trainable_prefixes) or name.startswith("norm.") or name.startswith("head.")):
                    param.requires_grad = False

    model.to(device)

    train_ds = MedicalImageDataset(train_records, augment=True, use_clahe=True, seed=seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    head_params = []
    backbone_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "seg_decoder" in name or name.startswith("backbone.fc") or name.startswith("backbone.head"):
            head_params.append(param)
        else:
            backbone_params.append(param)

    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": lr})
    if head_params:
        param_groups.append({"params": head_params, "lr": lr * 3.0})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    ce_loss_fn = nn.CrossEntropyLoss()
    bce_loss_fn = nn.BCEWithLogitsLoss()

    best_score = -1.0
    best_val_metrics: Dict[str, float] = {}
    weight_path = Path(models_dir) / f"radiasense_{backbone_name}_{modality}.pt"
    size_mb = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y, mask_t in train_loader:
            x = x.to(device)
            y = y.to(device)
            mask_t = mask_t.to(device)

            optimizer.zero_grad()
            logits, seg_logits = model.forward_with_seg(x)
            cls_loss = ce_loss_fn(logits, y)
            seg_loss = 0.5 * bce_loss_fn(seg_logits, mask_t) + 0.5 * _dice_loss(seg_logits, mask_t)
            loss = 2.0 * cls_loss + 1.0 * seg_loss
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())

        scheduler.step()
        val_metrics = evaluate_model_kpis(model, val_records, modality, device, batch_size=batch_size)
        composite = val_metrics["accuracy"] + val_metrics["roc_auc"] + 0.5 * val_metrics["dice_score"]
        print(
            f"[{modality.upper()} | {backbone_name}] Epoch {epoch}/{epochs} "
            f"loss={running_loss / max(len(train_loader), 1):.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} roc_auc={val_metrics['roc_auc']:.4f} "
            f"dice={val_metrics['dice_score']:.4f} bleu4={val_metrics['bleu4_score']:.4f}"
        )
        if composite >= best_score:
            best_score = composite
            best_val_metrics = val_metrics
            size_mb = _save_lightweight_weights(
                model,
                weight_path,
                metadata={
                    "modality": modality,
                    "backbone": backbone_name,
                    "classes": list(MODALITY_CONFIG[modality]["classes"]),
                    "val_metrics": val_metrics,
                },
            )

    # Reload best checkpoint to evaluate test split
    best_model, _ = load_trained_model(modality, backbone_name, models_dir=models_dir, device=device)
    test_metrics = evaluate_model_kpis(best_model, test_records, modality, device, batch_size=batch_size)
    return {
        "modality": modality,
        "backbone": backbone_name,
        "weight_path": str(weight_path).replace("\\", "/"),
        "weight_size_mb": size_mb,
        "val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
    }


def train_and_evaluate_all(
    data_dir: Union[str, Path] = "data",
    models_dir: Union[str, Path] = "models",
    num_samples: int = 240,
    epochs_resnet: int = 8,
    epochs_vit: int = 6,
    pretrained: bool = True,
) -> Dict[str, Any]:
    """
    Runs full dual-modality training & KPI validation across Chest X-Ray and Brain MRI
    for both ResNet50 and ViT, persisting lightweight checkpoints and `benchmark_metrics.json`.
    """
    ensure_sample_images(data_dir)
    results: Dict[str, Any] = {"models": {}, "kpi_targets": {
        "val_accuracy_min": 0.88,
        "roc_auc_min": 0.92,
    }}

    for modality in ("cxr", "mri"):
        records = fetch_or_generate_dataset(modality, data_dir=data_dir, num_samples=num_samples)
        train_recs, val_recs, test_recs = create_splits(records, val_size=0.15, test_size=0.15, seed=42)
        results["models"][modality] = {}

        for backbone_name, ep in (("resnet50", epochs_resnet), ("vit", epochs_vit)):
            lr = 3e-4 if backbone_name == "resnet50" else 3.5e-4
            freeze_early = False if backbone_name == "resnet50" else True
            res = train_backbone(
                modality=modality,
                backbone_name=backbone_name,
                train_records=train_recs,
                val_records=val_recs,
                test_records=test_recs,
                models_dir=models_dir,
                epochs=ep,
                batch_size=16,
                lr=lr,
                pretrained=pretrained,
                freeze_early_layers=freeze_early,
            )
            results["models"][modality][backbone_name] = res

    metrics_path = Path(models_dir) / "benchmark_metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved benchmark KPI report to {metrics_path}")
    return results


@torch.no_grad()
def run_inference(
    model: nn.Module,
    input_tensor: torch.Tensor,
    modality: str,
    device: Optional[torch.device] = None,
    threshold: float = 0.50,
) -> Dict[str, Any]:
    """Runs single-scan inference returning probabilities, localization, report, and latency."""
    dev = device or get_device()
    model.eval()
    if input_tensor.ndim == 3:
        batch = input_tensor.unsqueeze(0).to(dev)
    else:
        batch = input_tensor.to(dev)

    t0 = time.perf_counter()
    logits, seg_logits = model.forward_with_seg(batch)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    seg_prob = torch.sigmoid(seg_logits)[0, 0].cpu().numpy()
    classes = list(MODALITY_CONFIG[modality]["classes"])

    # Apply decision confidence threshold for binary abnormal triage vs argmax
    if len(classes) == 2:
        abnormal_prob = float(probs[1])
        pred_idx = 1 if abnormal_prob >= threshold else 0
    else:
        abnormal_prob = float(1.0 - probs[0])
        if abnormal_prob >= threshold and int(np.argmax(probs)) == 0:
            pred_idx = int(np.argmax(probs[1:]) + 1)
        elif abnormal_prob < threshold:
            pred_idx = 0
        else:
            pred_idx = int(np.argmax(probs))

    pred_class = classes[pred_idx]
    confidence = float(probs[pred_idx])
    prob_dict = {classes[i]: round(float(probs[i]), 4) for i in range(len(classes))}

    loc = extract_localization_metadata(seg_prob, modality, pred_class, threshold=0.45)
    report = generate_structured_report(modality, pred_class, confidence, prob_dict, loc)

    return {
        "modality": modality,
        "modality_name": str(MODALITY_CONFIG[modality]["name"]),
        "predicted_class": pred_class,
        "predicted_index": pred_idx,
        "confidence": round(confidence, 4),
        "abnormality_probability": round(abnormal_prob, 4),
        "probabilities": prob_dict,
        "seg_prob_map": seg_prob,
        "localization": loc,
        "report": report,
        "latency_ms": round(latency_ms, 2),
    }


if __name__ == "__main__":
    summary = train_and_evaluate_all(
        data_dir="data",
        models_dir="models",
        num_samples=240,
        epochs_resnet=8,
        epochs_vit=6,
        pretrained=True,
    )
    print(json.dumps(summary, indent=2))
