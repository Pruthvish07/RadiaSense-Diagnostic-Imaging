"""
RadiaSense Medical Imaging Data Loader, Preprocessing & Phantom Generator.

Handles:
- Medical image preprocessing: 224x224 resizing, CLAHE contrast enhancement,
  ImageNet normalization, and modality auto-detection.
- Dataset acquisition: checks local raw/Kaggle directories (with optional
  Kaggle CLI download when credentials exist) and seamlessly falls back to
  anatomically structured synthetic Chest X-Ray & Brain MRI phantom generation
  with paired ground-truth localization masks and reference reports.
- Stratified train/validation/test splitting and PyTorch Dataset construction.
- Exporting 8 ready-to-test sample scans into `data/sample_images/`.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset


IMAGE_SIZE: Tuple[int, int] = (224, 224)
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

MODALITY_CONFIG: Dict[str, Dict[str, object]] = {
    "cxr": {
        "name": "Chest X-Ray",
        "classes": ["Normal", "Pneumonia / Pathology"],
        "short_classes": ["Normal", "Pneumonia"],
        "kaggle_slug": "paultimothymooney/chest-xray-pneumonia",
    },
    "mri": {
        "name": "Brain MRI",
        "classes": ["No Tumor", "Glioma", "Meningioma", "Pituitary Tumor"],
        "short_classes": ["No Tumor", "Glioma", "Meningioma", "Pituitary"],
        "kaggle_slug": "masoudnickparvar/brain-tumor-mri-dataset",
    },
}


@dataclass
class ScanRecord:
    """Metadata record for a single medical image sample."""

    image_path: str
    modality: str
    label: int
    class_name: str
    region: str = "Global"
    mask_path: Optional[str] = None
    reference_report: str = ""
    severity: str = "None"


def _to_rgb_uint8(image: Union[str, Path, Image.Image, np.ndarray]) -> np.ndarray:
    """Loads or converts an input image into an RGB uint8 numpy array."""
    if isinstance(image, (str, Path)):
        pil_img = Image.open(image).convert("RGB")
        return np.asarray(pil_img, dtype=np.uint8)
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.uint8)
    if isinstance(image, np.ndarray):
        arr = image.copy()
        if arr.dtype != np.uint8:
            if arr.max() <= 1.0:
                arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        elif arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
        return arr
    raise TypeError(f"Unsupported image type: {type(image)}")


def apply_clahe(
    rgb_image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Applies Contrast Limited Adaptive Histogram Equalization on luminance."""
    lab = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    cl = clahe.apply(l_channel)
    merged = cv2.merge((cl, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def normalize_tensor(rgb_uint8: np.ndarray) -> torch.Tensor:
    """Converts a 224x224x3 uint8 image to normalized float32 CHW tensor."""
    img = rgb_uint8.astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    img = (img - mean) / std
    chw = np.transpose(img, (2, 0, 1))
    return torch.from_numpy(chw).float()


def preprocess_medical_image(
    image: Union[str, Path, Image.Image, np.ndarray],
    target_size: Tuple[int, int] = IMAGE_SIZE,
    use_clahe: bool = True,
    clip_limit: float = 2.0,
) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """
    Full medical preprocessing pipeline:
    1. Load & convert to RGB uint8
    2. Resize to 224x224
    3. Apply CLAHE contrast enhancement
    4. Normalize to ImageNet statistics tensor

    Returns:
        (normalized_tensor [3, H, W], clahe_rgb_uint8 [H, W, 3], raw_resized_rgb [H, W, 3])
    """
    rgb = _to_rgb_uint8(image)
    resized = cv2.resize(rgb, target_size, interpolation=cv2.INTER_AREA)
    enhanced = apply_clahe(resized, clip_limit=clip_limit) if use_clahe else resized.copy()
    tensor = normalize_tensor(enhanced)
    return tensor, enhanced, resized


def detect_modality_from_image(
    image: Union[str, Path, Image.Image, np.ndarray],
) -> str:
    """
    Lightweight heuristic to auto-detect Chest X-Ray ('cxr') vs Brain MRI ('mri').
    Brain MRIs feature dark peripheral background corners and an elliptical bright
    cranial ring; Chest X-Rays exhibit broad soft-tissue brightness extending to
    the lower/lateral borders.
    """
    rgb = _to_rgb_uint8(image)
    gray = cv2.cvtColor(cv2.resize(rgb, IMAGE_SIZE), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    h, w = gray.shape
    corner_patch = np.concatenate([
        gray[:28, :28].ravel(),
        gray[:28, -28:].ravel(),
        gray[-28:, :28].ravel(),
        gray[-28:, -28:].ravel(),
    ])
    bottom_strip = gray[-20:, 40:-40].mean()
    corner_mean = float(corner_patch.mean())
    center_mean = float(gray[45:175, 45:175].mean())
    # MRIs have very dark corners (<0.10) and dark lower border outside the skull
    if corner_mean < 0.09 and bottom_strip < 0.14 and center_mean > 0.15:
        return "mri"
    return "cxr"


# ---------------------------------------------------------------------------
# Realistic Synthetic Medical Phantom Generators (CXR & Brain MRI)
# ---------------------------------------------------------------------------

def _smooth_noise(shape: Tuple[int, int], rng: np.random.Generator, scale: float = 16.0) -> np.ndarray:
    """Generates smooth multi-octave procedural texture for anatomical realism."""
    h, w = shape
    acc = np.zeros((h, w), dtype=np.float32)
    weight_sum = 0.0
    for octave, wgt in [(1, 0.55), (2, 0.30), (4, 0.15)]:
        gh = max(4, int(h / (scale / octave)))
        gw = max(4, int(w / (scale / octave)))
        grid = rng.normal(0.0, 1.0, size=(gh, gw)).astype(np.float32)
        up = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
        acc += wgt * up
        weight_sum += wgt
    acc /= max(weight_sum, 1e-6)
    return acc


def _generate_cxr_phantom(
    label: int,
    rng: np.random.Generator,
    region_override: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, str, str, str]:
    """
    Generates an anatomically structured 224x224 Chest X-Ray phantom + ground truth mask.

    Returns:
        (rgb_uint8, mask_uint8, region_name, severity, reference_report)
    """
    h, w = IMAGE_SIZE
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = w / 2.0 + rng.uniform(-4.0, 4.0)
    cy = h / 2.0 + rng.uniform(-4.0, 4.0)

    # Soft tissue thoracic background (radiodense mediastinum/chest wall)
    torso = np.exp(-(((xx - cx) / 96.0) ** 4 + ((yy - (cy + 14)) / 108.0) ** 4))
    img = 0.22 + 0.44 * torso

    # Spinal column and mediastinal core
    spine = np.exp(-(((xx - cx) / 11.0) ** 2)) * np.clip((yy - 18.0) / 180.0, 0.2, 1.0)
    img += 0.22 * spine

    # Heart shadow (anatomical left = image right)
    heart_x = cx + 18.0 + rng.uniform(-3.0, 3.0)
    heart_y = cy + 28.0 + rng.uniform(-3.0, 3.0)
    heart = np.exp(-(((xx - heart_x) / 26.0) ** 2 + ((yy - heart_y) / 30.0) ** 2))
    img += 0.24 * heart

    # Bilateral lung fields (radiolucent = darker cavities)
    lung_scale_x = rng.uniform(0.94, 1.06)
    lung_scale_y = rng.uniform(0.94, 1.06)
    right_lung_cx = cx - 42.0 * lung_scale_x
    left_lung_cx = cx + 42.0 * lung_scale_x
    lung_cy = cy + 2.0

    # Tapered apex + wider base using vertical asymmetry
    def _lung_field(lcx: float, tilt: float) -> np.ndarray:
        dx = (xx - lcx) - tilt * (yy - lung_cy) * 0.14
        width = (26.0 + 0.10 * (yy - 50.0)) * lung_scale_x
        width = np.clip(width, 14.0, 36.0)
        dy = (yy - lung_cy) / (66.0 * lung_scale_y)
        ell = (dx / width) ** 2 + dy ** 2
        field = np.clip(1.0 - ell, 0.0, 1.0)
        # Sharp diaphragm dome cutoff at bottom
        diaphragm_y = 172.0 - 0.008 * (xx - lcx) ** 2 + rng.uniform(-3.0, 3.0)
        diaph_mask = 1.0 / (1.0 + np.exp((yy - diaphragm_y) / 3.5))
        return np.power(field, 0.65) * diaph_mask

    right_lung = _lung_field(right_lung_cx, tilt=-1.0)
    left_lung = _lung_field(left_lung_cx, tilt=1.0)
    lungs = np.maximum(right_lung, left_lung)
    # Subtract heart overlap from left lung
    lungs = np.clip(lungs - 0.65 * heart, 0.0, 1.0)

    # Darken lung fields realistically
    img = img - 0.42 * lungs

    # Pulmonary vascular arborization inside lungs
    vascular = _smooth_noise((h, w), rng, scale=14.0)
    vascular_fine = _smooth_noise((h, w), rng, scale=6.0)
    hilar_dist = np.exp(-(((xx - cx) / 55.0) ** 2 + ((yy - (cy - 6)) / 42.0) ** 2))
    img += (0.045 * vascular + 0.03 * vascular_fine) * lungs * (0.4 + 0.8 * hilar_dist)

    # Posterior rib arcs across thorax
    ribs = np.zeros((h, w), dtype=np.float32)
    for k in range(7):
        rib_y = 42.0 + k * 21.0 + rng.uniform(-1.5, 1.5)
        arch = rib_y + 0.0032 * (xx - cx) ** 2
        rib_band = np.exp(-((yy - arch) / 3.2) ** 2)
        ribs += rib_band
    rib_envelope = np.exp(-(((xx - cx) / 84.0) ** 4)) * np.clip(1.0 - ((yy - 110.0) / 85.0) ** 4, 0.0, 1.0)
    img += 0.075 * ribs * rib_envelope

    # Clavicle lines
    for side in (-1.0, 1.0):
        clav_y = 40.0 + 0.14 * np.abs(xx - cx) - 0.001 * (xx - cx) ** 2
        clav_mask = (
            (np.sign(xx - cx) == side)
            & (np.abs(xx - cx) > 10.0)
            & (np.abs(xx - cx) < 72.0)
        )
        img += 0.085 * np.exp(-((yy - clav_y) / 2.6) ** 2) * clav_mask.astype(np.float32)

    mask = np.zeros((h, w), dtype=np.uint8)
    region = "Bilateral Lung Fields"
    severity = "Normal"

    if label == 1:
        zones = {
            "Right Lower Lobe": (right_lung_cx - 2.0, cy + 32.0, 22.0, 20.0),
            "Left Lower Lobe": (left_lung_cx + 4.0, cy + 34.0, 21.0, 19.0),
            "Right Middle Zone": (right_lung_cx + 1.0, cy + 6.0, 20.0, 18.0),
            "Left Upper Lobe": (left_lung_cx - 1.0, cy - 22.0, 19.0, 17.0),
            "Bilateral Perihilar": (cx, cy + 12.0, 38.0, 22.0),
        }
        if region_override and region_override in zones:
            region = region_override
        else:
            region = str(rng.choice(list(zones.keys())))
        zx, zy, rx, ry = zones[region]
        zx += rng.uniform(-4.0, 4.0)
        zy += rng.uniform(-4.0, 4.0)

        # Create patchy, irregular alveolar consolidation
        patch_noise = _smooth_noise((h, w), rng, scale=12.0)
        dist = ((xx - zx) / rx) ** 2 + ((yy - zy) / ry) ** 2
        consolidation = np.clip(1.0 - dist + 0.35 * patch_noise, 0.0, 1.0)
        consolidation = cv2.GaussianBlur(consolidation, (9, 9), 2.2)

        if region == "Bilateral Perihilar":
            lung_support = np.clip(right_lung + left_lung, 0.0, 1.0)
        elif "Right" in region:
            lung_support = np.clip(right_lung + 0.15 * torso, 0.0, 1.0)
        else:
            lung_support = np.clip(left_lung + 0.15 * torso, 0.0, 1.0)

        lesion = consolidation * np.clip(lung_support * 1.4, 0.15, 1.0)
        opacity_strength = rng.uniform(0.30, 0.44)
        img += opacity_strength * lesion

        # Subtle air bronchogram streaks within dense consolidation
        air_bronch = np.clip(_smooth_noise((h, w), rng, scale=5.0), 0.0, 1.0)
        img -= 0.06 * air_bronch * (lesion > 0.45).astype(np.float32)

        mask = (lesion > 0.32).astype(np.uint8) * 255
        severity = "Moderate-to-Severe" if opacity_strength > 0.36 else "Mild-to-Moderate"

    # Radiographic noise, soft vignette & brightness variation
    img += rng.normal(0.0, 0.018, size=(h, w)).astype(np.float32)
    img += rng.uniform(-0.04, 0.04)
    img = np.clip(img, 0.02, 0.96)
    gray_u8 = (img * 255.0).astype(np.uint8)
    rgb = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2RGB)

    if label == 0:
        report = (
            "Findings: Bilateral lung fields are clear and well-expanded without focal consolidation, "
            "pleural effusion, or pneumothorax. Cardiothoracic ratio and mediastinal contours are within normal limits. "
            "Impression: Normal chest radiograph without acute cardiopulmonary abnormality. "
            "Recommended Next Steps: Routine clinical follow-up; correlate with clinical history."
        )
    else:
        report = (
            f"Findings: Patchy alveolar airspace opacity and lobar consolidation identified in the {region}, "
            "consistent with infectious infiltrates. Costophrenic angles demonstrate mild haziness. "
            f"Impression: {severity} pneumonia / pulmonary consolidation localized to the {region}. "
            "Recommended Next Steps: Urgent clinician review, CBC/CRP inflammatory markers, and targeted antimicrobial therapy."
        )

    return rgb, mask, region, severity, report


def _generate_mri_phantom(
    label: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, str, str, str]:
    """
    Generates an anatomically structured 224x224 axial Brain MRI phantom + ground truth mask.
    Classes:
        0: No Tumor
        1: Glioma (irregular intra-axial enhancing mass + edema)
        2: Meningioma (extra-axial dural-based well-circumscribed mass)
        3: Pituitary Tumor (sellar/suprasellar midline mass)
    """
    h, w = IMAGE_SIZE
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = w / 2.0 + rng.uniform(-3.0, 3.0)
    cy = h / 2.0 + rng.uniform(-3.0, 3.0)
    rx = rng.uniform(70.0, 76.0)
    ry = rng.uniform(84.0, 90.0)

    r_norm = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    img = np.zeros((h, w), dtype=np.float32)

    # Outer dark background + bright cortical skull diploe ring
    skull_ring = np.exp(-((r_norm - 0.96) / 0.045) ** 2)
    img += 0.68 * skull_ring

    # Brain parenchyma interior
    brain_mask = (r_norm < 0.89).astype(np.float32)
    parenchyma = 0.34 + 0.08 * _smooth_noise((h, w), rng, scale=14.0)
    # Sulci / gyri cortical ribbon modulation near outer cortex
    gyri = np.sin(0.32 * (xx - cx) + 1.8 * _smooth_noise((h, w), rng, scale=16.0)) * np.cos(
        0.32 * (yy - cy) + 1.8 * _smooth_noise((h, w), rng, scale=16.0)
    )
    cortex_band = np.exp(-((r_norm - 0.78) / 0.14) ** 2)
    parenchyma += 0.07 * gyri * cortex_band
    img = np.where(brain_mask > 0.5, parenchyma, img)

    # Midline falx cerebri
    falx = np.exp(-((xx - cx) / 1.8) ** 2) * (r_norm < 0.88).astype(np.float32)
    img += 0.08 * falx

    # Lateral ventricles (butterfly CSF spaces - darker on T1)
    shift_x = 0.0
    if label == 1:
        shift_x = rng.choice([-4.5, 4.5])
    vent_left = np.exp(-(((xx - (cx - 12 + shift_x)) / 7.5) ** 2 + ((yy - (cy - 4)) / 21.0) ** 2))
    vent_right = np.exp(-(((xx - (cx + 12 + shift_x)) / 7.5) ** 2 + ((yy - (cy - 4)) / 21.0) ** 2))
    ventricles = np.clip(vent_left + vent_right, 0.0, 1.0)
    img -= 0.24 * ventricles

    mask = np.zeros((h, w), dtype=np.uint8)
    region = "Cerebral Parenchyma"
    severity = "Normal"

    if label == 1:
        # Glioma: intra-axial irregular ring-enhancing lesion + peritumoral edema
        side = -1 if shift_x > 0 else 1
        tx = cx + side * rng.uniform(22.0, 34.0)
        ty = cy + rng.uniform(-26.0, 22.0)
        region = f"{'Left' if side > 0 else 'Right'} Cerebral Hemisphere (Intra-axial)"
        tr = rng.uniform(15.0, 22.0)
        n_warp = _smooth_noise((h, w), rng, scale=10.0)
        tdist = np.sqrt(((xx - tx) / tr) ** 2 + ((yy - ty) / (tr * 0.9)) ** 2) + 0.18 * n_warp
        edema = np.clip(1.0 - tdist / 1.55, 0.0, 1.0)
        ring = np.exp(-((tdist - 0.75) / 0.22) ** 2)
        core = np.clip(1.0 - tdist / 0.60, 0.0, 1.0)
        tumor_signal = (0.22 * edema + 0.55 * ring + 0.16 * core) * brain_mask
        img += tumor_signal
        mask = ((tdist < 1.05) & (brain_mask > 0.5)).astype(np.uint8) * 255
        severity = "High-Grade Suspicion"

    elif label == 2:
        # Meningioma: well-circumscribed extra-axial dural-based homogeneous enhancing mass
        angle = rng.choice([0.55, -0.55, 2.55, -2.55])
        tx = cx + 0.74 * rx * np.cos(angle)
        ty = cy + 0.74 * ry * np.sin(angle)
        hemi = "Left" if tx > cx else "Right"
        lobe = "Frontal Convexity" if ty < cy else "Parieto-Occipital Convexity"
        region = f"{hemi} {lobe} (Extra-axial Dural)"
        tr = rng.uniform(14.0, 19.0)
        tdist = np.sqrt(((xx - tx) / tr) ** 2 + ((yy - ty) / tr) ** 2)
        mass = (1.0 / (1.0 + np.exp((tdist - 0.95) * 6.0))) * (r_norm < 0.92).astype(np.float32)
        img += 0.52 * mass
        mask = ((tdist < 1.0) & (r_norm < 0.92)).astype(np.uint8) * 255
        severity = "Moderate Mass Effect"

    elif label == 3:
        # Pituitary Tumor: well-defined midline sellar/suprasellar mass
        tx = cx + rng.uniform(-3.0, 3.0)
        ty = cy + rng.uniform(8.0, 18.0)
        region = "Sellar / Suprasellar Midline Region"
        tr_x = rng.uniform(12.0, 16.0)
        tr_y = rng.uniform(14.0, 18.0)
        tdist = np.sqrt(((xx - tx) / tr_x) ** 2 + ((yy - ty) / tr_y) ** 2)
        mass = (1.0 / (1.0 + np.exp((tdist - 0.95) * 5.5))) * brain_mask
        img += 0.50 * mass
        mask = ((tdist < 1.0) & (brain_mask > 0.5)).astype(np.uint8) * 255
        severity = "Focused Sellar Lesion"

    # MRI Rician-like subtle noise & contrast variation
    img += rng.normal(0.0, 0.015, size=(h, w)).astype(np.float32)
    img = np.clip(img, 0.0, 0.98)
    gray_u8 = (img * 255.0).astype(np.uint8)
    rgb = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2RGB)

    if label == 0:
        report = (
            "Findings: Normal cerebral parenchyma with preserved gray-white matter differentiation. "
            "Ventricles and sulci are symmetric without midline shift, mass effect, or abnormal enhancement. "
            "Impression: Normal axial Brain MRI without evidence of intracranial mass or acute pathology. "
            "Recommended Next Steps: Routine clinical observation; no urgent neurosurgical intervention."
        )
    elif label == 1:
        report = (
            f"Findings: Irregular, heterogeneously ring-enhancing intra-axial mass in the {region} "
            "with surrounding peritumoral edema and mild mass effect on the adjacent lateral ventricle. "
            f"Impression: {severity} glial neoplasm (Glioma) in the {region}. "
            "Recommended Next Steps: STAT Neurosurgery & Neuro-oncology consult, MR spectroscopy, and biopsy planning."
        )
    elif label == 2:
        report = (
            f"Findings: Well-circumscribed, homogeneously enhancing extra-axial dural-based mass along the {region} "
            "causing mild local cortical sulcal effacement without significant midline shift. "
            f"Impression: Extra-axial Meningioma along the {region} ({severity}). "
            "Recommended Next Steps: Neurology/Neurosurgery evaluation with gadolinium-enhanced follow-up MRI."
        )
    else:
        report = (
            f"Findings: Well-defined rounded contrast-enhancing lesion centered within the {region} "
            "demonstrating mild suprasellar extension toward the optic chiasm. "
            f"Impression: Pituitary macroadenoma / sellar mass ({severity}). "
            "Recommended Next Steps: Endocrinology pituitary hormone panel, formal visual field testing, and neurosurgical review."
        )

    return rgb, mask, region, severity, report


def _try_kaggle_download(modality: str, raw_dir: Path) -> bool:
    """Attempts Kaggle CLI download only if credentials exist and local cache is empty."""
    has_creds = (
        (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
        or (Path.home() / ".kaggle" / "kaggle.json").exists()
    )
    if not has_creds:
        return False
    slug = str(MODALITY_CONFIG[modality]["kaggle_slug"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            ["kaggle", "datasets", "download", "-d", slug, "-p", str(raw_dir), "--unzip"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=120,
        )
        return True
    except Exception:
        return False


def _scan_local_dataset(raw_dir: Path, modality: str) -> List[ScanRecord]:
    """Scans local raw directory if user placed Kaggle Chest X-Ray or Brain MRI folders."""
    if not raw_dir.exists():
        return []
    classes = list(MODALITY_CONFIG[modality]["classes"])
    records: List[ScanRecord] = []
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    for path in raw_dir.rglob("*"):
        if path.suffix.lower() not in exts:
            continue
        parent_lower = path.parent.name.lower()
        if modality == "cxr":
            if "normal" in parent_lower:
                label = 0
            elif "pneumonia" in parent_lower or "abnormal" in parent_lower:
                label = 1
            else:
                continue
        else:
            if "notumor" in parent_lower or "normal" in parent_lower or "no_tumor" in parent_lower:
                label = 0
            elif "glioma" in parent_lower:
                label = 1
            elif "meningioma" in parent_lower:
                label = 2
            elif "pituitary" in parent_lower:
                label = 3
            else:
                continue
        records.append(
            ScanRecord(
                image_path=str(path),
                modality=modality,
                label=label,
                class_name=classes[label],
                region="Clinical Scan",
            )
        )
    return records


def ensure_sample_images(data_dir: Union[str, Path] = "data") -> List[Dict[str, str]]:
    """
    Generates and saves 8 ready-to-test sample X-Ray and MRI images into
    `data/sample_images/` plus `manifest.json` so the web app works out of the box.
    """
    sample_dir = Path(data_dir) / "sample_images"
    masks_dir = sample_dir / "masks"
    sample_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("cxr_normal_01.png", "cxr", 0, None, "Chest X-Ray — Normal (Clear Lung Fields)", 101),
        ("cxr_normal_02.png", "cxr", 0, None, "Chest X-Ray — Normal (Routine Screening)", 102),
        ("cxr_pneumonia_rll_01.png", "cxr", 1, "Right Lower Lobe", "Chest X-Ray — Pneumonia (Right Lower Lobe)", 201),
        ("cxr_pneumonia_lll_02.png", "cxr", 1, "Left Lower Lobe", "Chest X-Ray — Pneumonia (Left Lower Lobe)", 202),
        ("mri_normal_01.png", "mri", 0, None, "Brain MRI — Normal (No Tumor)", 301),
        ("mri_glioma_01.png", "mri", 1, None, "Brain MRI — Glioma (Intra-axial Mass)", 401),
        ("mri_meningioma_01.png", "mri", 2, None, "Brain MRI — Meningioma (Extra-axial Dural)", 501),
        ("mri_pituitary_01.png", "mri", 3, None, "Brain MRI — Pituitary Tumor (Sellar Region)", 601),
    ]

    manifest: List[Dict[str, str]] = []
    for filename, modality, label, region_ovr, title, seed in specs:
        img_path = sample_dir / filename
        mask_path = masks_dir / filename
        rng = np.random.default_rng(seed)
        if modality == "cxr":
            rgb, mask, region, severity, report = _generate_cxr_phantom(label, rng, region_ovr)
        else:
            rgb, mask, region, severity, report = _generate_mri_phantom(label, rng)

        Image.fromarray(rgb).save(img_path)
        Image.fromarray(mask).save(mask_path)

        classes = list(MODALITY_CONFIG[modality]["classes"])
        manifest.append(
            {
                "filename": filename,
                "path": str(img_path).replace("\\", "/"),
                "mask_path": str(mask_path).replace("\\", "/"),
                "modality": modality,
                "modality_name": str(MODALITY_CONFIG[modality]["name"]),
                "title": title,
                "ground_truth_label": label,
                "ground_truth_class": classes[label],
                "region": region,
                "severity": severity,
                "reference_report": report,
            }
        )

    manifest_path = sample_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def fetch_or_generate_dataset(
    modality: str,
    data_dir: Union[str, Path] = "data",
    num_samples: int = 240,
    seed: int = 42,
    force_regenerate: bool = False,
) -> List[ScanRecord]:
    """
    Loads local/Kaggle dataset if cached, otherwise generates realistic synthetic
    Chest X-Ray or Brain MRI phantoms with paired segmentation masks & reports.
    """
    if modality not in MODALITY_CONFIG:
        raise ValueError(f"Unsupported modality '{modality}'. Expected one of {list(MODALITY_CONFIG)}.")

    base_dir = Path(data_dir)
    raw_dir = base_dir / "raw" / modality
    records = _scan_local_dataset(raw_dir, modality)
    if len(records) >= 40:
        return records

    if _try_kaggle_download(modality, raw_dir):
        records = _scan_local_dataset(raw_dir, modality)
        if len(records) >= 40:
            return records

    # Synthetic phantom dataset path
    synth_dir = base_dir / "synthetic" / modality
    meta_file = synth_dir / "metadata.json"
    if meta_file.exists() and not force_regenerate:
        cached = json.loads(meta_file.read_text(encoding="utf-8"))
        if len(cached) >= num_samples:
            return [ScanRecord(**row) for row in cached[:num_samples]]

    img_dir = synth_dir / "images"
    mask_dir = synth_dir / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    classes = list(MODALITY_CONFIG[modality]["classes"])
    num_classes = len(classes)
    rng = np.random.default_rng(seed + (0 if modality == "cxr" else 1000))

    records = []
    for idx in range(num_samples):
        label = idx % num_classes
        if modality == "cxr":
            rgb, mask, region, severity, report = _generate_cxr_phantom(label, rng)
        else:
            rgb, mask, region, severity, report = _generate_mri_phantom(label, rng)

        fname = f"{modality}_{idx:04d}_c{label}.png"
        img_path = img_dir / fname
        mask_path = mask_dir / fname
        Image.fromarray(rgb).save(img_path)
        Image.fromarray(mask).save(mask_path)

        records.append(
            ScanRecord(
                image_path=str(img_path).replace("\\", "/"),
                modality=modality,
                label=label,
                class_name=classes[label],
                region=region,
                mask_path=str(mask_path).replace("\\", "/"),
                reference_report=report,
                severity=severity,
            )
        )

    meta_file.write_text(
        json.dumps([asdict(r) for r in records], indent=2),
        encoding="utf-8",
    )
    return records


def create_splits(
    records: Sequence[ScanRecord],
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> Tuple[List[ScanRecord], List[ScanRecord], List[ScanRecord]]:
    """Performs stratified train / validation / test split."""
    labels = [r.label for r in records]
    indices = np.arange(len(records))
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=val_size + test_size,
        stratify=labels,
        random_state=seed,
    )
    temp_labels = [labels[i] for i in temp_idx]
    relative_test = test_size / (val_size + test_size)
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=relative_test,
        stratify=temp_labels,
        random_state=seed,
    )
    train_recs = [records[i] for i in train_idx]
    val_recs = [records[i] for i in val_idx]
    test_recs = [records[i] for i in test_idx]
    return train_recs, val_recs, test_recs


class MedicalImageDataset(Dataset):
    """PyTorch Dataset returning CLAHE-preprocessed tensors, labels, and masks."""

    def __init__(
        self,
        records: Sequence[ScanRecord],
        augment: bool = False,
        use_clahe: bool = True,
        seed: int = 42,
    ) -> None:
        self.records = list(records)
        self.augment = augment
        self.use_clahe = use_clahe
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, torch.Tensor]:
        rec = self.records[idx]
        rgb = _to_rgb_uint8(rec.image_path)
        rgb = cv2.resize(rgb, IMAGE_SIZE, interpolation=cv2.INTER_AREA)

        if rec.mask_path and os.path.exists(rec.mask_path):
            mask = cv2.imread(rec.mask_path, cv2.IMREAD_GRAYSCALE)
            mask = cv2.resize(mask, IMAGE_SIZE, interpolation=cv2.INTER_NEAREST)
        else:
            mask = np.zeros(IMAGE_SIZE, dtype=np.uint8)

        if self.augment:
            # Mild clinically realistic affine jitter (rotation <= 6 deg, brightness)
            angle = float(self.rng.uniform(-6.0, 6.0))
            center = (IMAGE_SIZE[0] / 2.0, IMAGE_SIZE[1] / 2.0)
            mat = cv2.getRotationMatrix2D(center, angle, 1.0)
            rgb = cv2.warpAffine(rgb, mat, IMAGE_SIZE, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            mask = cv2.warpAffine(mask, mat, IMAGE_SIZE, flags=cv2.INTER_NEAREST, borderValue=0)
            alpha = float(self.rng.uniform(0.94, 1.06))
            rgb = np.clip(rgb.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

        if self.use_clahe:
            rgb = apply_clahe(rgb)

        tensor = normalize_tensor(rgb)
        mask_tensor = torch.from_numpy((mask > 127).astype(np.float32)).unsqueeze(0)
        return tensor, rec.label, mask_tensor


if __name__ == "__main__":
    manifest = ensure_sample_images("data")
    print(f"Exported {len(manifest)} sample scans to data/sample_images/")
    for mod in ("cxr", "mri"):
        recs = fetch_or_generate_dataset(mod, data_dir="data", num_samples=160)
        tr, va, te = create_splits(recs)
        print(f"[{mod.upper()}] Total={len(recs)} | Train={len(tr)} | Val={len(va)} | Test={len(te)}")
