"""
NeuroVessel V6.1 Advanced Research Demo
========================================

Enhanced Streamlit demonstration for pulmonary artery (PA) and pulmonary vein (PV)
segmentation from chest CT.

Preserved:
- V6.1 checkpoint verification
- MONAI sliding-window inference (96^3, Gaussian blending, 50% overlap)
- CT normalization and model architecture
- Matching validation ground-truth checks
- Full-volume metrics
- NIfTI export preserving reference geometry

Added:
- Patient-space mesh reconstruction (LPS/RAS)
- Physical-space 3D viewing
- Mesh visibility, opacity, and smoothing controls
- Connected-component analysis
- Exploratory skeleton/diameter analysis
- Slice navigation and multi-plane views
- Quantitative dashboard
- CSV and STL exports
- Research-oriented interface

Research prototype only. Not a medical device or clinically validated tool.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
import streamlit as st
import torch
from monai.inferers import sliding_window_inference
from scipy import ndimage as ndi
from skimage.measure import marching_cubes
from skimage.morphology import skeletonize


# =============================================================================
# PATHS AND MODEL CONFIGURATION
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "checkpoints"
    / "airrc_v6_1_multiclass_best.pt"
)
SPLIT_CSV = PROJECT_ROOT / "outputs" / "metrics" / "airrc_v5_splits.csv"
LABEL_DIR = PROJECT_ROOT / "data" / "processed_airrc_v6" / "labels_multiclass"
ENHANCEMENT_MODULE = PROJECT_ROOT / "neurovessel_3d_enhancements.py"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from train_airrc_v6_multiclass import NeuroVesselV6  # noqa: E402


NUM_CLASSES = 3
WINDOW_LOW = -1000.0
WINDOW_HIGH = 1000.0
ROI_SIZE = 96
OVERLAP = 0.5
CLASS_NAMES = {0: "Background", 1: "PA", 2: "PV"}
CLASS_COLORS = {
    1: (1.0, 0.15, 0.10),
    2: (0.95, 0.05, 0.85),
}


# =============================================================================
# STREAMLIT PAGE SETUP
# =============================================================================

st.set_page_config(
    page_title="NeuroVessel | Advanced PA/PV Research Demo",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .nv-hero {
        padding: 1.1rem 1.35rem;
        border-radius: 1rem;
        background: linear-gradient(110deg, rgba(20,70,110,.32), rgba(95,25,100,.24));
        border: 1px solid rgba(125,160,210,.28);
        margin-bottom: .8rem;
    }
    .nv-hero h1 { margin-bottom: .2rem; }
    .nv-small { opacity: .78; font-size: .85rem; }
    .nv-pill {
        display: inline-block; padding: .25rem .55rem; border-radius: 999px;
        border: 1px solid rgba(140,160,190,.35); font-size: .78rem;
        margin-right: .3rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="nv-hero">
      <h1>🫁 NeuroVessel</h1>
      <div><b>Advanced 3D Pulmonary Artery &amp; Vein Segmentation Research Demo</b></div>
      <div class="nv-small">Residual 3D U-Net V6.1 · AirRC-trained checkpoint · Interactive geometry and analysis</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.warning(
    "Research use only. This application is not a medical device and must not be "
    "used for diagnosis, treatment, or clinical decisions. Predicted masks, mesh "
    "surfaces, centerlines, and diameter estimates may contain errors."
)


# =============================================================================
# UTILITIES
# =============================================================================

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_hash(array: np.ndarray) -> str:
    arr = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(arr.shape).encode())
    h.update(str(arr.dtype).encode())
    h.update(arr.view(np.uint8))
    return h.hexdigest()


def normalize_ct(image: np.ndarray) -> np.ndarray:
    image = np.clip(image, WINDOW_LOW, WINDOW_HIGH).astype(np.float32, copy=False)
    return ((image - WINDOW_LOW) / (WINDOW_HIGH - WINDOW_LOW)).astype(
        np.float32, copy=False
    )


def geometry_matches(a, b) -> bool:
    return (
        a.GetSize() == b.GetSize()
        and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-5)
        and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=1e-4)
        and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-5)
    )


def uid_from_ct_filename(filename: str):
    lower = filename.lower()
    if lower.endswith(".nii.gz"):
        stem = filename[:-7]
    elif lower.endswith(".nii"):
        stem = filename[:-4]
    else:
        return None
    if stem.endswith("_ct"):
        stem = stem[:-3]
    return stem


def safe_json_value(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): safe_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_json_value(v) for v in value]
    return value


def human_bytes(size):
    size = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def lps_to_ras(points):
    points = np.asarray(points, dtype=np.float64).copy()
    points[..., 0] *= -1
    points[..., 1] *= -1
    return points


def physical_voxel_volume_mm3(reference_image):
    return float(np.prod(reference_image.GetSpacing()))


def mask_volume_mm3(mask, reference_image):
    return int(np.count_nonzero(mask)) * physical_voxel_volume_mm3(reference_image)


def mask_volume_cm3(mask, reference_image):
    return mask_volume_mm3(mask, reference_image) / 1000.0


def mask_bbox(mask):
    coords = np.argwhere(mask)
    if coords.size == 0:
        return None
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    return {
        "z_min": int(mins[0]),
        "y_min": int(mins[1]),
        "x_min": int(mins[2]),
        "z_max": int(maxs[0]),
        "y_max": int(maxs[1]),
        "x_max": int(maxs[2]),
        "extent_zyx_voxels": (maxs - mins + 1).tolist(),
    }


def mask_centroid_physical(mask, reference_image, output_system="LPS"):
    coords_zyx = np.argwhere(mask)
    if len(coords_zyx) == 0:
        return None
    coords_xyz = coords_zyx[:, ::-1].astype(np.float64)
    spacing = np.asarray(reference_image.GetSpacing(), dtype=np.float64)
    origin = np.asarray(reference_image.GetOrigin(), dtype=np.float64)
    direction = np.asarray(reference_image.GetDirection(), dtype=np.float64).reshape(3, 3)
    mean_index = coords_xyz.mean(axis=0)
    physical_lps = origin + direction @ (mean_index * spacing)
    if output_system.upper() == "RAS":
        physical_lps[0] *= -1
        physical_lps[1] *= -1
    return physical_lps.tolist()


def make_geometry_dict(reference_image):
    return {
        "spacing_xyz_mm": [float(x) for x in reference_image.GetSpacing()],
        "origin_lps": [float(x) for x in reference_image.GetOrigin()],
        "direction_matrix": np.asarray(
            reference_image.GetDirection(), dtype=float
        ).reshape(3, 3).tolist(),
        "size_xyz": [int(x) for x in reference_image.GetSize()],
        "array_shape_zyx": list(sitk.GetArrayFromImage(reference_image).shape),
    }


# =============================================================================
# MODEL LOAD AND INFERENCE
# =============================================================================

@st.cache_resource(show_spinner="Loading selected V6.1 model...")
def load_model(checkpoint_string: str, device_string: str):
    checkpoint = Path(checkpoint_string)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    device = torch.device(device_string)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "model_state_dict" not in state:
        raise KeyError("Checkpoint has no model_state_dict.")
    config = state.get("config", {})
    if config.get("output_classes", 3) != 3:
        raise ValueError("Checkpoint is not configured for 3 output classes.")
    epoch = state.get("epoch")
    if epoch != 29:
        raise ValueError(f"Expected V6.1 epoch 29, found {epoch!r}.")
    score = state.get("best_val_mean_foreground_patch_dice")
    if score is None or not np.isclose(
        float(score), 0.8108644421432855, atol=1e-7, rtol=0.0
    ):
        raise ValueError("Checkpoint does not match selected V6.1 model.")
    model = NeuroVesselV6(in_channels=1, out_channels=3, base=8).to(device)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.eval()
    return model, device, {
        "epoch": int(epoch),
        "best_patch_dice": float(score),
        "sha256": sha256_file(checkpoint),
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
    }


def run_inference(model, image: np.ndarray, device: torch.device):
    if image.ndim != 3:
        raise ValueError(f"Expected 3D CT (Z,Y,X); received {image.shape}.")
    if not np.isfinite(image).all():
        raise ValueError("CT contains non-finite voxel values.")
    volume = torch.from_numpy(normalize_ct(image)).unsqueeze(0).unsqueeze(0)
    amp_enabled = device.type == "cuda"
    with torch.inference_mode():
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=amp_enabled
        ):
            logits = sliding_window_inference(
                inputs=volume,
                roi_size=(ROI_SIZE, ROI_SIZE, ROI_SIZE),
                sw_batch_size=1,
                predictor=model,
                overlap=OVERLAP,
                mode="gaussian",
                sw_device=device,
                device=torch.device("cpu"),
                progress=False,
            )
    if logits.shape[1] != NUM_CLASSES:
        raise RuntimeError(f"Expected 3 output channels, got {logits.shape[1]}.")
    prediction = logits.argmax(dim=1).squeeze(0).numpy().astype(np.uint8)
    del volume, logits
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return prediction


# =============================================================================
# LABEL AND GROUND-TRUTH MANAGEMENT
# =============================================================================

# def read_label_file(label_path: Path, reference_image):
#     label_image = sitk.ReadImage(str(label_path))
#     if not geometry_matches(reference_image, label_image):
#         raise ValueError(
#             "Ground-truth geometry does not match CT (size/spacing/origin/direction mismatch)."
#         )
#     labels = sitk.GetArrayFromImage(label_image).astype(np.uint8, copy=False)
#     if not set(np.unique(labels).tolist()).issubset({0, 1, 2}):
#         raise ValueError(f"Ground truth has unexpected labels: {np.unique(labels)}")
#     return labels
def read_label_file(label_path: Path, reference_image):
    label_image = sitk.ReadImage(str(label_path))

    if not geometry_matches(reference_image, label_image):
        raise ValueError(
            "Ground-truth geometry mismatch:\n"
            f"CT size: {reference_image.GetSize()}\n"
            f"GT size: {label_image.GetSize()}\n"
            f"CT spacing: {reference_image.GetSpacing()}\n"
            f"GT spacing: {label_image.GetSpacing()}\n"
            f"CT origin: {reference_image.GetOrigin()}\n"
            f"GT origin: {label_image.GetOrigin()}\n"
            f"CT direction: {reference_image.GetDirection()}\n"
            f"GT direction: {label_image.GetDirection()}"
        )

    labels = sitk.GetArrayFromImage(label_image).astype(np.uint8, copy=False)

    if not set(np.unique(labels).tolist()).issubset({0, 1, 2}):
        raise ValueError(f"Ground truth has unexpected labels: {np.unique(labels)}")

    return labels


def matching_validation_label(uid: str):
    if not uid or not SPLIT_CSV.is_file():
        return None, "Validation manifest not found; no automatic GT lookup."
    split_df = pd.read_csv(SPLIT_CSV)
    required = {"series_instance_uid", "split"}
    if not required.issubset(split_df.columns):
        return None, "Validation manifest is missing required columns."
    rows = split_df[
        (split_df["series_instance_uid"].astype(str) == uid)
        & (split_df["split"].astype(str).str.lower() == "validation")
    ]
    if len(rows) != 1:
        return None, "This uploaded CT is not uniquely identified as a validation case."
    label_path = LABEL_DIR / f"{uid}_multiclass.nii.gz"
    if label_path.is_file():
        return label_path, "Matching validation ground truth found automatically."
    return None, f"Validation case found, but label file is missing: {label_path}"


def dice_precision_recall(pred, gt, class_id):
    p = pred == class_id
    g = gt == class_id
    tp = int(np.logical_and(p, g).sum())
    fp = int(np.logical_and(p, ~g).sum())
    fn = int(np.logical_and(~p, g).sum())
    denom = 2 * tp + fp + fn
    dice = (2 * tp / denom) if denom else float("nan")
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return dice, precision, recall


def build_metrics_dataframe(pred, gt):
    rows = []
    for class_id, name in [(1, "PA"), (2, "PV")]:
        dice, precision, recall = dice_precision_recall(pred, gt, class_id)
        rows.append({
            "Class": name,
            "Dice": dice,
            "Precision": precision,
            "Recall": recall,
            "GT voxels": int(np.count_nonzero(gt == class_id)),
            "Prediction voxels": int(np.count_nonzero(pred == class_id)),
        })
    return pd.DataFrame(rows)


# =============================================================================
# 2D DISPLAY HELPERS
# =============================================================================

def overlay_rgba(mask, class_id, color, alpha):
    rgba = np.zeros((*mask.shape, 4), dtype=np.float32)
    rgba[mask == class_id] = (*color, alpha)
    return rgba


def axial_panel(ct_slice, mask, plane_title, alpha=0.6):
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    ax.imshow(normalize_ct(ct_slice), cmap="gray", vmin=0, vmax=1)
    if mask is not None:
        ax.imshow(overlay_rgba(mask, 1, (1.0, 0.15, 0.10), alpha))
        ax.imshow(overlay_rgba(mask, 2, (1.0, 0.0, 0.85), alpha))
    ax.set_title(plane_title)
    ax.axis("off")
    return fig


def make_five_panel_figure(ct_slice, gt_slice, pred_slice, slice_index):
    fig, axes = plt.subplots(1, 5, figsize=(22, 5.2), constrained_layout=True)
    ct_display = normalize_ct(ct_slice)
    titles = [
        "Original CT",
        "Ground Truth: PA + PV",
        "Prediction: PA + PV",
        "PA: GT / Prediction",
        "PV: GT / Prediction",
    ]
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")
    axes[0].imshow(ct_display, cmap="gray", vmin=0, vmax=1)
    axes[1].imshow(ct_display, cmap="gray", vmin=0, vmax=1)
    axes[1].imshow(overlay_rgba(gt_slice, 1, (0.10, 1.0, 0.12), 0.75))
    axes[1].imshow(overlay_rgba(gt_slice, 2, (0.0, 0.85, 1.0), 0.75))
    axes[2].imshow(ct_display, cmap="gray", vmin=0, vmax=1)
    axes[2].imshow(overlay_rgba(pred_slice, 1, (1.0, 0.12, 0.10), 0.75))
    axes[2].imshow(overlay_rgba(pred_slice, 2, (1.0, 0.0, 0.85), 0.75))
    axes[3].imshow(ct_display, cmap="gray", vmin=0, vmax=1)
    axes[3].imshow(overlay_rgba(gt_slice, 1, (1.0, 0.9, 0.0), 0.8))
    axes[3].imshow(overlay_rgba(pred_slice, 1, (1.0, 0.12, 0.10), 0.55))
    axes[4].imshow(ct_display, cmap="gray", vmin=0, vmax=1)
    axes[4].imshow(overlay_rgba(gt_slice, 2, (0.0, 0.85, 1.0), 0.8))
    axes[4].imshow(overlay_rgba(pred_slice, 2, (1.0, 0.0, 0.85), 0.55))
    fig.suptitle(f"NeuroVessel V6.1 — Axial slice {slice_index}", fontsize=13, fontweight="bold")
    return fig


def make_three_plane_figure(ct, pred, z_index, y_index, x_index):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), constrained_layout=True)
    planes = [
        (ct[z_index, :, :], pred[z_index, :, :], f"Axial Z={z_index}"),
        (ct[:, y_index, :], pred[:, y_index, :], f"Coronal Y={y_index}"),
        (ct[:, :, x_index], pred[:, :, x_index], f"Sagittal X={x_index}"),
    ]
    for ax, (image, mask, title) in zip(axes, planes):
        ax.imshow(normalize_ct(image), cmap="gray", vmin=0, vmax=1)
        ax.imshow(overlay_rgba(mask, 1, (1.0, 0.1, 0.1), 0.6))
        ax.imshow(overlay_rgba(mask, 2, (1.0, 0.0, 0.85), 0.6))
        ax.set_title(title)
        ax.axis("off")
    return fig


# =============================================================================
# MESH AND 3D ANALYSIS
# =============================================================================

def vertices_zyx_to_physical(vertices_zyx, reference_image, output_system="LPS"):
    vertices_zyx = np.asarray(vertices_zyx, dtype=np.float64)
    vertices_xyz = vertices_zyx[:, ::-1]
    spacing = np.asarray(reference_image.GetSpacing(), dtype=np.float64)
    origin = np.asarray(reference_image.GetOrigin(), dtype=np.float64)
    direction = np.asarray(reference_image.GetDirection(), dtype=np.float64).reshape(3, 3)
    physical_lps = (direction @ (vertices_xyz * spacing).T).T + origin
    if output_system.upper() == "RAS":
        return lps_to_ras(physical_lps)
    if output_system.upper() != "LPS":
        raise ValueError("Coordinate convention must be LPS or RAS.")
    return physical_lps


def mask_to_physical_mesh(mask, reference_image, coordinate_system="LPS"):
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 3:
        raise ValueError("Mesh mask must be 3D (Z,Y,X).")
    if not mask.any():
        return {
            "vertices": np.empty((0, 3), dtype=np.float32),
            "faces": np.empty((0, 3), dtype=np.int32),
            "coordinate_system": coordinate_system,
            "units": "mm",
        }
    padded = np.pad(mask.astype(np.uint8), 1, mode="constant")
    vertices_zyx, faces, normals, values = marching_cubes(padded, level=0.5)
    vertices_zyx -= 1.0
    vertices = vertices_zyx_to_physical(vertices_zyx, reference_image, coordinate_system)
    return {
        "vertices": vertices.astype(np.float32),
        "faces": faces.astype(np.int32),
        "normals": normals,
        "values": values,
        "coordinate_system": coordinate_system,
        "units": "mm",
    }


def connected_components(mask, reference_image):
    mask = np.asarray(mask, dtype=bool)
    structure = ndi.generate_binary_structure(3, 3)
    labels, count = ndi.label(mask, structure=structure)
    component_sizes = np.bincount(labels.ravel())
    results = []
    voxel_mm3 = physical_voxel_volume_mm3(reference_image)
    for cid in range(1, count + 1):
        voxels = int(component_sizes[cid])
        results.append({
            "component_id": cid,
            "voxels": voxels,
            "volume_mm3": voxels * voxel_mm3,
            "volume_cm3": voxels * voxel_mm3 / 1000.0,
        })
    results.sort(key=lambda r: r["voxels"], reverse=True)
    return labels, results


def mesh_smooth(mesh, iterations=10, relaxation=0.03):
    if len(mesh["vertices"]) == 0:
        return mesh
    import trimesh
    result = trimesh.Trimesh(
        vertices=mesh["vertices"].copy(),
        faces=mesh["faces"].copy(),
        process=False,
    )
    trimesh.smoothing.filter_laplacian(
        result,
        lamb=float(relaxation),
        iterations=int(iterations),
        volume_constraint=True,
    )
    return {
        "vertices": np.asarray(result.vertices, dtype=np.float32),
        "faces": np.asarray(result.faces, dtype=np.int32),
        "coordinate_system": mesh.get("coordinate_system", "LPS"),
        "units": mesh.get("units", "mm"),
        "smoothed": True,
    }


def centerline_diameter_analysis(mask, reference_image):
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return {
            "skeleton": np.zeros_like(mask, dtype=bool),
            "coordinates_zyx": np.empty((0, 3), dtype=int),
            "diameters_mm": np.array([], dtype=float),
            "mean_diameter_mm": None,
            "median_diameter_mm": None,
        }
    sx, sy, sz = reference_image.GetSpacing()
    sampling_zyx = (sz, sy, sx)
    dist = ndi.distance_transform_edt(mask, sampling=sampling_zyx)
    skeleton = skeletonize(mask)
    coords = np.argwhere(skeleton)
    if len(coords) == 0:
        diameters = np.array([], dtype=float)
    else:
        radii = dist[tuple(coords.T)]
        diameters = 2.0 * radii
    return {
        "skeleton": skeleton,
        "coordinates_zyx": coords,
        "diameters_mm": diameters,
        "mean_diameter_mm": float(np.mean(diameters)) if len(diameters) else None,
        "median_diameter_mm": float(np.median(diameters)) if len(diameters) else None,
    }


def plotly_mesh_trace(mesh, name, color, opacity):
    import plotly.graph_objects as go
    vertices, faces = mesh["vertices"], mesh["faces"]
    if len(vertices) == 0:
        return None
    return go.Mesh3d(
        x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        name=name, color=color, opacity=float(opacity),
        flatshading=False, hoverinfo="name",
    )


def make_physical_3d_figure(
    pa_mesh, pv_mesh, show_pa=True, show_pv=True,
    pa_opacity=0.90, pv_opacity=0.72, title="Patient-space PA/PV reconstruction",
):
    import plotly.graph_objects as go
    fig = go.Figure()
    if show_pa:
        trace = plotly_mesh_trace(pa_mesh, "Pulmonary Artery", "#E74C3C", pa_opacity)
        if trace is not None:
            fig.add_trace(trace)
    if show_pv:
        trace = plotly_mesh_trace(pv_mesh, "Pulmonary Vein", "#B45BE0", pv_opacity)
        if trace is not None:
            fig.add_trace(trace)
    fig.update_layout(
        title=title,
        scene={
            "xaxis_title": "Physical X (mm)",
            "yaxis_title": "Physical Y (mm)",
            "zaxis_title": "Physical Z (mm)",
            "aspectmode": "data",
        },
        height=700,
        margin={"l": 0, "r": 0, "t": 50, "b": 0},
        legend={"orientation": "h", "y": 1.02, "x": 0},
    )
    return fig


def make_skeleton_figure(pa_analysis, pv_analysis, pa_visible=True, pv_visible=True):
    import plotly.graph_objects as go
    fig = go.Figure()
    for analysis, label, color, visible in [
        (pa_analysis, "PA centerline", "#FF5533", pa_visible),
        (pv_analysis, "PV centerline", "#C05AFF", pv_visible),
    ]:
        if not visible:
            continue
        coords = analysis["coordinates_zyx"]
        if len(coords) == 0:
            continue
        # Skeleton coordinates are voxel coordinates in this diagnostic view.
        fig.add_trace(go.Scatter3d(
            x=coords[:, 2], y=coords[:, 1], z=coords[:, 0],
            mode="markers",
            marker={"size": 2, "color": color},
            name=label,
        ))
    fig.update_layout(
        title="Exploratory skeleton points (voxel-space diagnostic)",
        scene={
            "xaxis_title": "X voxel",
            "yaxis_title": "Y voxel",
            "zaxis_title": "Z voxel",
            "aspectmode": "data",
        },
        height=550,
        margin={"l": 0, "r": 0, "t": 45, "b": 0},
    )
    return fig


def export_stl(mesh, path):
    import trimesh
    if len(mesh["vertices"]) == 0:
        raise ValueError("Cannot export an empty mesh.")
    tri = trimesh.Trimesh(
        vertices=mesh["vertices"],
        faces=mesh["faces"],
        process=False,
    )
    tri.export(str(path))


def export_prediction_nifti(prediction, reference_image, path=None):
    output_image = sitk.GetImageFromArray(prediction.astype(np.uint8))
    output_image.CopyInformation(reference_image)
    if path is None:
        handle = tempfile.NamedTemporaryFile(
            suffix="_neurovessel_v6_1_prediction.nii.gz", delete=False
        )
        path = Path(handle.name)
        handle.close()
    path = Path(path)
    sitk.WriteImage(output_image, str(path), True)
    return path


def make_metrics_report(prediction, reference_image, pa_components, pv_components, pa_diam, pv_diam):
    pa_mask = prediction == 1
    pv_mask = prediction == 2
    pa_voxels = int(pa_mask.sum())
    pv_voxels = int(pv_mask.sum())
    spacing = reference_image.GetSpacing()
    return {
        "application": "NeuroVessel V6.1 Advanced Research Demo",
        "generated_unix_time": time.time(),
        "geometry": make_geometry_dict(reference_image),
        "spacing_xyz_mm": list(spacing),
        "PA": {
            "voxels": pa_voxels,
            "volume_mm3": mask_volume_mm3(pa_mask, reference_image),
            "volume_cm3": mask_volume_cm3(pa_mask, reference_image),
            "components": pa_components,
            "centroid_lps_mm": mask_centroid_physical(pa_mask, reference_image, "LPS"),
            "mean_exploratory_diameter_mm": pa_diam["mean_diameter_mm"],
            "median_exploratory_diameter_mm": pa_diam["median_diameter_mm"],
        },
        "PV": {
            "voxels": pv_voxels,
            "volume_mm3": mask_volume_mm3(pv_mask, reference_image),
            "volume_cm3": mask_volume_cm3(pv_mask, reference_image),
            "components": pv_components,
            "centroid_lps_mm": mask_centroid_physical(pv_mask, reference_image, "LPS"),
            "mean_exploratory_diameter_mm": pv_diam["mean_diameter_mm"],
            "median_exploratory_diameter_mm": pv_diam["median_diameter_mm"],
        },
        "PA_PV_volume_ratio": (
            mask_volume_cm3(pa_mask, reference_image) / mask_volume_cm3(pv_mask, reference_image)
            if pv_mask.any() else None
        ),
        "limitations": [
            "Predicted masks are not clinically validated.",
            "Skeleton-derived diameters are exploratory local distance-transform estimates.",
            "Connected components do not represent anatomical vessel branches.",
            "Mesh smoothing is intended for visualization and may alter geometry.",
        ],
    }


# =============================================================================
# SIDEBAR: MODEL INFORMATION
# =============================================================================

with st.sidebar:
    st.header("Model configuration")
    st.write("**Model:** Residual 3D U-Net V6.1")
    st.write("**Output:** Background / PA / PV")
    st.write(f"**Patch:** {ROI_SIZE}³")
    st.write(f"**Overlap:** {OVERLAP:.0%}")
    st.write("**Blending:** Gaussian")
    st.write("**CT window:** −1000 to +1000 HU")
    st.write("**Normalization:** [0, 1]")
    st.divider()
    st.caption(f"Checkpoint: `{CHECKPOINT_PATH.name}`")
    st.caption("Selected checkpoint: epoch 29")
    st.markdown("#### Demo modules")
    st.markdown(
        "- CT and slice viewer\n"
        "- Patient-space 3D mesh\n"
        "- Vessel statistics\n"
        "- Component analysis\n"
        "- Centerline diagnostics\n"
        "- Export center"
    )

if not CHECKPOINT_PATH.is_file():
    st.error(f"Selected V6.1 checkpoint not found: {CHECKPOINT_PATH}")
    st.stop()

device_name = "cuda" if torch.cuda.is_available() else "cpu"
try:
    model, device, model_info = load_model(str(CHECKPOINT_PATH), device_name)
except Exception as exc:
    st.exception(exc)
    st.stop()


# =============================================================================
# MODEL STATUS STRIP
# =============================================================================

status_cols = st.columns(4)
status_cols[0].metric("Inference device", "NVIDIA CUDA" if device.type == "cuda" else "CPU")
status_cols[1].metric("Checkpoint epoch", f"{model_info['epoch']}")
status_cols[2].metric("Patch validation Dice", f"{model_info['best_patch_dice'] * 100:.2f}%")
status_cols[3].metric("Model parameters", f"{model_info['parameter_count']:,}")

with st.expander("Checkpoint integrity and configuration", expanded=False):
    st.write("**Checkpoint SHA-256**")
    st.code(model_info["sha256"])
    st.write(f"**Parameters:** {model_info['parameter_count']:,}")
    st.caption(
        "81.09% is a patch-level validation score, not full-volume test Dice."
    )


# =============================================================================
# CT UPLOAD AND GEOMETRY
# =============================================================================

st.markdown("## Step 1 · Load a chest CT volume")
uploaded_file = st.file_uploader(
    "Upload a 3D NIfTI CT (.nii or .nii.gz)",
    type=["nii", "gz"],
    help="For the first demo, use a validation CT with known matching ground truth.",
)

if uploaded_file is None:
    st.info("Upload a 3D NIfTI CT volume to begin.")
    st.stop()

if uploaded_file.size > 2 * 1024 * 1024 * 1024:
    st.error("File exceeds the 2 GB demo upload limit.")
    st.stop()

try:
    with tempfile.NamedTemporaryFile(suffix=".nii.gz", delete=False) as handle:
        handle.write(uploaded_file.getbuffer())
        ct_path = Path(handle.name)
    reference_image = sitk.ReadImage(str(ct_path))
    ct_array = sitk.GetArrayFromImage(reference_image).astype(np.float32, copy=False)
    if ct_array.ndim != 3 or not np.isfinite(ct_array).all():
        raise ValueError(f"Expected finite 3D CT; got shape {ct_array.shape}.")
except Exception as exc:
    st.error(f"Could not read uploaded CT: {exc}")
    st.stop()

spacing_xyz = reference_image.GetSpacing()
origin = reference_image.GetOrigin()
direction = reference_image.GetDirection()
uid = uid_from_ct_filename(uploaded_file.name)
auto_gt_path, auto_gt_message = matching_validation_label(uid)

geometry = make_geometry_dict(reference_image)
g1, g2, g3, g4 = st.columns(4)
g1.metric("Array shape Z×Y×X", " × ".join(map(str, ct_array.shape)))
g2.metric("Spacing (mm)", " × ".join(f"{v:.3g}" for v in spacing_xyz))
g3.metric("Voxel volume", f"{physical_voxel_volume_mm3(reference_image):.4g} mm³")
g4.metric("Uploaded file", human_bytes(uploaded_file.size))

with st.expander("Patient-space geometry details"):
    geometry_df = pd.DataFrame([
        {"Property": "Spacing XYZ (mm)", "Value": str(geometry["spacing_xyz_mm"])},
        {"Property": "Origin LPS", "Value": str(geometry["origin_lps"])},
        {"Property": "Size XYZ", "Value": str(geometry["size_xyz"])},
        {"Property": "Direction matrix", "Value": json.dumps(geometry["direction_matrix"])},
    ])
    st.dataframe(geometry_df, hide_index=True, use_container_width=True)
    st.caption("SimpleITK geometry is stored in LPS coordinates. Mesh display uses physical millimeters.")


# =============================================================================
# GROUND-TRUTH INPUT
# =============================================================================

st.markdown("## Step 2 · Ground-truth comparison")
gt_array = None
if auto_gt_path:
    st.success(auto_gt_message)
    try:
        gt_array = read_label_file(auto_gt_path, reference_image)
    except Exception as exc:
        st.error(f"Automatic validation label could not be loaded: {exc}")
else:
    st.info(auto_gt_message)
    st.caption(
        "You may provide a matching multiclass ground-truth NIfTI. "
        "Its size, spacing, origin and direction must match the uploaded CT."
    )
    gt_upload = st.file_uploader(
        "Optional matching ground-truth label",
        type=["nii", "gz"],
        key="gt_upload",
    )
    if gt_upload is not None:
        try:
            with tempfile.NamedTemporaryFile(suffix=".nii.gz", delete=False) as handle:
                handle.write(gt_upload.getbuffer())
                gt_path = Path(handle.name)
            gt_image = sitk.ReadImage(str(gt_path))
            if not geometry_matches(reference_image, gt_image):
                raise ValueError("Ground-truth geometry does not match CT.")
            gt_array = sitk.GetArrayFromImage(gt_image).astype(np.uint8, copy=False)
            if not set(np.unique(gt_array).tolist()).issubset({0, 1, 2}):
                raise ValueError("Ground-truth labels must be 0, 1, 2.")
            st.success("Matching ground truth loaded and geometry verified.")
        except Exception as exc:
            st.error(f"Could not load ground truth: {exc}")
            gt_array = None


# =============================================================================
# RUN INFERENCE
# =============================================================================

upload_hash = hashlib.sha256(uploaded_file.getvalue()).hexdigest()
if st.session_state.get("nv_upload_hash") != upload_hash:
    st.session_state.pop("nv_prediction", None)
    st.session_state["nv_upload_hash"] = upload_hash
    st.session_state.pop("nv_pa_mesh_cache", None)
    st.session_state.pop("nv_pv_mesh_cache", None)
    st.session_state.pop("nv_pa_analysis_cache", None)
    st.session_state.pop("nv_pv_analysis_cache", None)

st.markdown("## Step 3 · V6.1 segmentation")
run_cols = st.columns([2, 1])
with run_cols[0]:
    run_button = st.button(
        "🚀 Run V6.1 segmentation",
        type="primary",
        use_container_width=True,
    )
with run_cols[1]:
    st.button(
        "Clear cached prediction",
        use_container_width=True,
        on_click=lambda: st.session_state.pop("nv_prediction", None),
    )

if run_button:
    try:
        with st.spinner("Running full-volume inference with 96³ windows and Gaussian blending..."):
            start_time = time.time()
            st.session_state["nv_prediction"] = run_inference(model, ct_array, device)
            st.session_state["nv_inference_seconds"] = time.time() - start_time
            st.session_state.pop("nv_pa_mesh_cache", None)
            st.session_state.pop("nv_pv_mesh_cache", None)
            st.session_state.pop("nv_pa_analysis_cache", None)
            st.session_state.pop("nv_pv_analysis_cache", None)
    except Exception as exc:
        st.exception(exc)
        st.stop()

prediction = st.session_state.get("nv_prediction")
if prediction is None:
    st.info("Click Run V6.1 segmentation to generate the prediction.")
    st.stop()
if prediction.shape != ct_array.shape:
    st.error("Prediction shape does not match uploaded CT. Please rerun inference.")
    st.stop()

st.success("Full-volume V6.1 inference completed.")
inference_seconds = st.session_state.get("nv_inference_seconds")
if inference_seconds is not None:
    st.caption(f"Inference time for this run: {inference_seconds:.1f} seconds")


# =============================================================================
# PRIMARY VOLUME METRICS
# =============================================================================

pa_mask = prediction == 1
pv_mask = prediction == 2
pa_voxels = int(pa_mask.sum())
pv_voxels = int(pv_mask.sum())
pa_volume_cm3 = mask_volume_cm3(pa_mask, reference_image)
pv_volume_cm3 = mask_volume_cm3(pv_mask, reference_image)
foreground_voxels = pa_voxels + pv_voxels

st.markdown("## Step 4 · Quantitative segmentation summary")
metric_cols = st.columns(5)
metric_cols[0].metric("PA volume", f"{pa_volume_cm3:.2f} cm³")
metric_cols[1].metric("PV volume", f"{pv_volume_cm3:.2f} cm³")
metric_cols[2].metric("PA voxels", f"{pa_voxels:,}")
metric_cols[3].metric("PV voxels", f"{pv_voxels:,}")
metric_cols[4].metric("PA / PV volume", f"{pa_volume_cm3 / pv_volume_cm3:.3f}" if pv_volume_cm3 > 0 else "N/A")

volume_summary_df = pd.DataFrame([
    {"Structure": "Pulmonary Artery (PA)", "Voxels": pa_voxels, "Volume (mm³)": mask_volume_mm3(pa_mask, reference_image), "Volume (cm³)": pa_volume_cm3},
    {"Structure": "Pulmonary Vein (PV)", "Voxels": pv_voxels, "Volume (mm³)": mask_volume_mm3(pv_mask, reference_image), "Volume (cm³)": pv_volume_cm3},
])
st.dataframe(volume_summary_df, hide_index=True, use_container_width=True)
st.caption("Volumes are derived from predicted masks and NIfTI spacing; they are not clinical measurements.")


# =============================================================================
# GROUND-TRUTH METRICS
# =============================================================================

if gt_array is not None:
    if gt_array.shape != prediction.shape:
        st.error("Ground truth and prediction array shapes differ; comparison disabled.")
        gt_array = None
    else:
        st.markdown("## Step 5 · Full-volume ground-truth metrics")
        metrics_df = build_metrics_dataframe(prediction, gt_array)
        mean_dice = float(metrics_df["Dice"].mean())
        q1, q2, q3 = st.columns(3)
        q1.metric("PA Dice", f"{metrics_df.loc[0, 'Dice'] * 100:.2f}%")
        q2.metric("PV Dice", f"{metrics_df.loc[1, 'Dice'] * 100:.2f}%")
        q3.metric("Mean foreground Dice", f"{mean_dice * 100:.2f}%")
        metrics_display = metrics_df.copy()
        for col in ["Dice", "Precision", "Recall"]:
            metrics_display[col] = metrics_display[col].map(lambda x: f"{x * 100:.2f}%")
        st.dataframe(metrics_display, hide_index=True, use_container_width=True)
        st.caption("These are full-volume metrics for this matching case, not the patch-level checkpoint selection score.")


# =============================================================================
# VIEWER NAVIGATION
# =============================================================================

st.markdown("---")
st.markdown("## Step 6 · Research visualization workspace")
tabs = st.tabs([
    "🩻 Slice viewer",
    "🧭 Multi-plane viewer",
    "🫁 Physical 3D reconstruction",
    "🌿 Structure diagnostics",
    "📊 Analysis dashboard",
    "📦 Exports",
    "🖼️ Five-panel CT comparison",
])


# =============================================================================
# TAB 1: SLICE VIEWER
# =============================================================================

with tabs[0]:
    st.subheader("Axial slice viewer")
    z_max = ct_array.shape[0] - 1
    z_index = st.slider("Axial slice index", 0, z_max, z_max // 2, key="axial_z")
    show_overlay = st.checkbox("Show PA/PV overlay", value=True, key="axial_overlay")
    overlay_alpha = st.slider("Overlay opacity", 0.10, 0.95, 0.60, 0.05, key="axial_alpha")
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(normalize_ct(ct_array[z_index]), cmap="gray", vmin=0, vmax=1)
    if show_overlay:
        ax.imshow(overlay_rgba(prediction[z_index], 1, (1.0, 0.12, 0.10), overlay_alpha))
        ax.imshow(overlay_rgba(prediction[z_index], 2, (1.0, 0.0, 0.85), overlay_alpha))
    ax.set_title(f"Axial slice {z_index}/{z_max}")
    ax.axis("off")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    legend_cols = st.columns(3)
    legend_cols[0].markdown("🔴 **PA**")
    legend_cols[1].markdown("🟣 **PV**")
    legend_cols[2].markdown("⚫ **CT**")


# =============================================================================
# TAB 2: MULTI-PLANE VIEWER
# =============================================================================

with tabs[1]:
    st.subheader("Axial, coronal and sagittal views")
    z_idx = st.slider("Axial Z", 0, ct_array.shape[0] - 1, ct_array.shape[0] // 2, key="multi_z")
    y_idx = st.slider("Coronal Y", 0, ct_array.shape[1] - 1, ct_array.shape[1] // 2, key="multi_y")
    x_idx = st.slider("Sagittal X", 0, ct_array.shape[2] - 1, ct_array.shape[2] // 2, key="multi_x")
    multi_fig = make_three_plane_figure(ct_array, prediction, z_idx, y_idx, x_idx)
    st.pyplot(multi_fig, use_container_width=True)
    plt.close(multi_fig)
    st.caption("The three views use array-axis navigation; physical orientation labels are available in geometry details.")


# =============================================================================
# TAB 3: 3D PHYSICAL MESH RECONSTRUCTION
# =============================================================================

with tabs[2]:
    st.subheader("Patient-space 3D reconstruction")
    st.caption("Mesh vertices are transformed from voxel coordinates using CT spacing, origin and direction matrix.")

    mesh_controls = st.columns(4)
    pa_visible = mesh_controls[0].checkbox("Show PA", True, key="mesh_pa_show")
    pv_visible = mesh_controls[1].checkbox("Show PV", True, key="mesh_pv_show")
    coordinate_system = mesh_controls[2].selectbox("Coordinate convention", ["LPS", "RAS"], key="mesh_coordinate")
    smooth_enabled = mesh_controls[3].checkbox("Smooth display meshes", False, key="mesh_smooth")

    pa_opacity = st.slider("PA opacity", 0.15, 1.0, 0.90, 0.05, key="pa_opacity")
    pv_opacity = st.slider("PV opacity", 0.15, 1.0, 0.72, 0.05, key="pv_opacity")
    smoothing_cols = st.columns(3)
    smooth_iterations = smoothing_cols[0].slider("Smoothing iterations", 1, 40, 10, key="smooth_iters")
    smooth_relaxation = smoothing_cols[1].slider("Relaxation strength", 0.005, 0.10, 0.03, 0.005, key="smooth_relax")
    mesh_note = smoothing_cols[2]
    mesh_note.info("Smoothing is for display. Original segmentation is unchanged.")

    mesh_key = upload_hash + coordinate_system
    if st.session_state.get("nv_mesh_key") != mesh_key:
        st.session_state.pop("nv_pa_mesh_cache", None)
        st.session_state.pop("nv_pv_mesh_cache", None)
        st.session_state["nv_mesh_key"] = mesh_key

    if st.session_state.get("nv_pa_mesh_cache") is None:
        with st.spinner("Creating PA surface in physical coordinates..."):
            st.session_state["nv_pa_mesh_cache"] = mask_to_physical_mesh(
                pa_mask, reference_image, coordinate_system
            )
    if st.session_state.get("nv_pv_mesh_cache") is None:
        with st.spinner("Creating PV surface in physical coordinates..."):
            st.session_state["nv_pv_mesh_cache"] = mask_to_physical_mesh(
                pv_mask, reference_image, coordinate_system
            )

    pa_mesh_raw = st.session_state["nv_pa_mesh_cache"]
    pv_mesh_raw = st.session_state["nv_pv_mesh_cache"]
    pa_mesh_display = pa_mesh_raw
    pv_mesh_display = pv_mesh_raw

    if smooth_enabled:
        with st.spinner("Applying visualization-only mesh smoothing..."):
            pa_mesh_display = mesh_smooth(pa_mesh_raw, smooth_iterations, smooth_relaxation)
            pv_mesh_display = mesh_smooth(pv_mesh_raw, smooth_iterations, smooth_relaxation)

    if (len(pa_mesh_display["vertices"]) == 0 and pa_visible) or (
        len(pv_mesh_display["vertices"]) == 0 and pv_visible
    ):
        st.warning("One or both selected vessel masks are empty; an empty mesh cannot be rendered.")

    physical_fig = make_physical_3d_figure(
        pa_mesh_display, pv_mesh_display,
        show_pa=pa_visible, show_pv=pv_visible,
        pa_opacity=pa_opacity, pv_opacity=pv_opacity,
        title=f"NeuroVessel physical-space surfaces ({coordinate_system})",
    )
    st.plotly_chart(physical_fig, use_container_width=True, config={"displaylogo": False})
    st.markdown("**Viewer controls:** rotate by dragging · zoom with scroll · pan using right-drag or trackpad")

    mesh_info_cols = st.columns(4)
    mesh_info_cols[0].metric("PA vertices", f"{len(pa_mesh_raw['vertices']):,}")
    mesh_info_cols[1].metric("PA triangles", f"{len(pa_mesh_raw['faces']):,}")
    mesh_info_cols[2].metric("PV vertices", f"{len(pv_mesh_raw['vertices']):,}")
    mesh_info_cols[3].metric("PV triangles", f"{len(pv_mesh_raw['faces']):,}")

    with st.expander("Mesh geometry metadata"):
        st.write({
            "coordinate_system": coordinate_system,
            "units": "mm",
            "spacing_xyz": spacing_xyz,
            "origin_lps": origin,
            "direction": np.asarray(direction).reshape(3, 3).tolist(),
        })
        st.caption("STL does not retain NIfTI origin/direction metadata. The coordinate convention is documented in exported filenames and report.")


# =============================================================================
# TAB 4: COMPONENTS AND SKELETON DIAGNOSTICS
# =============================================================================

with tabs[3]:
    st.subheader("Connected-component and skeleton diagnostics")
    st.caption("Components are connected mask regions. They are not automatically anatomical branches.")
    component_cols = st.columns(2)

    with st.spinner("Computing connected components..."):
        pa_labels, pa_components = connected_components(pa_mask, reference_image)
        pv_labels, pv_components = connected_components(pv_mask, reference_image)

    component_cols[0].metric("PA connected components", len(pa_components))
    component_cols[1].metric("PV connected components", len(pv_components))

    comp_tab_pa, comp_tab_pv = st.tabs(["PA components", "PV components"])
    with comp_tab_pa:
        if pa_components:
            pa_comp_df = pd.DataFrame(pa_components)
            st.dataframe(pa_comp_df, hide_index=True, use_container_width=True)
            st.bar_chart(pa_comp_df.set_index("component_id")["volume_cm3"])
        else:
            st.info("PA mask contains no components.")
    with comp_tab_pv:
        if pv_components:
            pv_comp_df = pd.DataFrame(pv_components)
            st.dataframe(pv_comp_df, hide_index=True, use_container_width=True)
            st.bar_chart(pv_comp_df.set_index("component_id")["volume_cm3"])
        else:
            st.info("PV mask contains no components.")

    st.markdown("### Exploratory skeleton and local diameter")
    calculate_skeleton = st.button("Calculate PA/PV skeleton diagnostics", key="calculate_skeleton")
    if calculate_skeleton:
        with st.spinner("Computing 3D skeleton and physical distance transform..."):
            st.session_state["nv_pa_analysis_cache"] = centerline_diameter_analysis(pa_mask, reference_image)
            st.session_state["nv_pv_analysis_cache"] = centerline_diameter_analysis(pv_mask, reference_image)

    pa_analysis = st.session_state.get("nv_pa_analysis_cache")
    pv_analysis = st.session_state.get("nv_pv_analysis_cache")
    if pa_analysis is not None and pv_analysis is not None:
        dcols = st.columns(4)
        dcols[0].metric("PA mean diameter (exploratory)", f"{pa_analysis['mean_diameter_mm']:.2f} mm" if pa_analysis["mean_diameter_mm"] is not None else "N/A")
        dcols[1].metric("PA median diameter", f"{pa_analysis['median_diameter_mm']:.2f} mm" if pa_analysis["median_diameter_mm"] is not None else "N/A")
        dcols[2].metric("PV mean diameter (exploratory)", f"{pv_analysis['mean_diameter_mm']:.2f} mm" if pv_analysis["mean_diameter_mm"] is not None else "N/A")
        dcols[3].metric("PV median diameter", f"{pv_analysis['median_diameter_mm']:.2f} mm" if pv_analysis["median_diameter_mm"] is not None else "N/A")

        skeleton_fig = make_skeleton_figure(pa_analysis, pv_analysis)
        st.plotly_chart(skeleton_fig, use_container_width=True, config={"displaylogo": False})

        diameters = []
        if len(pa_analysis["diameters_mm"]):
            diameters.extend([{"Vessel": "PA", "Diameter (mm)": float(x)} for x in pa_analysis["diameters_mm"]])
        if len(pv_analysis["diameters_mm"]):
            diameters.extend([{"Vessel": "PV", "Diameter (mm)": float(x)} for x in pv_analysis["diameters_mm"]])
        if diameters:
            diam_df = pd.DataFrame(diameters)
            st.markdown("#### Diameter distribution")
            st.line_chart(diam_df.groupby("Vessel")["Diameter (mm)"].describe().T)
            st.caption("These local distance-transform estimates are exploratory and not validated vessel measurements.")
    else:
        st.info("Press the button above to calculate skeleton and diameter diagnostics. This may take time for large CT volumes.")


# =============================================================================
# TAB 5: ANALYTICS DASHBOARD
# =============================================================================

with tabs[4]:
    st.subheader("Segmentation analytics dashboard")
    chart_cols = st.columns(2)
    with chart_cols[0]:
        st.markdown("**PA vs PV volume**")
        st.bar_chart(volume_summary_df.set_index("Structure")["Volume (cm³)"])
    with chart_cols[1]:
        st.markdown("**Foreground voxel share**")
        share_df = pd.DataFrame({
            "Vessel": ["PA", "PV"],
            "Voxel count": [pa_voxels, pv_voxels],
        }).set_index("Vessel")
        st.bar_chart(share_df)

    st.markdown("### Spatial distribution")
    distribution_option = st.selectbox(
        "Distribution axis",
        ["Axial (Z)", "Coronal (Y)", "Sagittal (X)"],
        key="distribution_axis",
    )
    if distribution_option == "Axial (Z)":
        distribution = [(z, int((prediction[z] > 0).sum())) for z in range(prediction.shape[0])]
        axis_name = "Axial slice index"
    elif distribution_option == "Coronal (Y)":
        distribution = [(y, int((prediction[:, y, :] > 0).sum())) for y in range(prediction.shape[1])]
        axis_name = "Coronal slice index"
    else:
        distribution = [(x, int((prediction[:, :, x] > 0).sum())) for x in range(prediction.shape[2])]
        axis_name = "Sagittal slice index"
    distribution_df = pd.DataFrame(distribution, columns=[axis_name, "Foreground voxels"]).set_index(axis_name)
    st.line_chart(distribution_df)

    st.markdown("### Mask extent")
    extent_rows = []
    for class_id, class_name, mask in [(1, "PA", pa_mask), (2, "PV", pv_mask)]:
        bbox = mask_bbox(mask)
        extent_rows.append({
            "Structure": class_name,
            "Bounding box": json.dumps(bbox) if bbox else "Empty",
            "Centroid LPS (mm)": json.dumps(mask_centroid_physical(mask, reference_image, "LPS")) if mask.any() else "Empty",
        })
    st.dataframe(pd.DataFrame(extent_rows), hide_index=True, use_container_width=True)

    st.markdown("### Geometry overview")
    st.json(geometry)


# =============================================================================
# TAB 6: EXPORTS
# =============================================================================

with tabs[5]:
    st.subheader("Export center")
    st.markdown("Download the prediction, meshes and research summary.")

    nifti_path = export_prediction_nifti(prediction, reference_image)
    with nifti_path.open("rb") as handle:
        st.download_button(
            "⬇️ Download prediction NIfTI",
            data=handle.read(),
            file_name=(
                Path(uploaded_file.name).name.replace(".nii.gz", "").replace(".nii", "")
                + "_neurovessel_v6_1_prediction.nii.gz"
            ),
            mime="application/gzip",
            use_container_width=True,
        )
    st.caption("NIfTI export preserves CT spacing, origin and direction. Labels: 0 background, 1 PA, 2 PV.")

    pa_export_mesh = st.session_state.get("nv_pa_mesh_cache")
    pv_export_mesh = st.session_state.get("nv_pv_mesh_cache")
    if pa_export_mesh is None or pv_export_mesh is None:
        st.info("Visit the 3D reconstruction tab once to prepare calibrated meshes.")
    else:
        export_cols = st.columns(2)
        for col, name, mesh in [
            (export_cols[0], "PA", pa_export_mesh),
            (export_cols[1], "PV", pv_export_mesh),
        ]:
            with col:
                if len(mesh["vertices"]) == 0:
                    st.warning(f"{name} mesh is empty.")
                else:
                    import trimesh
                    tri = trimesh.Trimesh(
                        vertices=mesh["vertices"],
                        faces=mesh["faces"],
                        process=False,
                    )
                    stl_bytes = tri.export(file_type="stl")
                    st.download_button(
                        f"⬇️ Download {name} STL (LPS mm)",
                        data=stl_bytes,
                        file_name=f"NeuroVessel_{name}_LPS_mm.stl",
                        mime="model/stl",
                        key=f"download_{name}_stl",
                        use_container_width=True,
                    )

    st.markdown("### CSV analysis exports")
    csv_data = volume_summary_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download volume statistics CSV",
        data=csv_data,
        file_name="NeuroVessel_volume_statistics.csv",
        mime="text/csv",
        use_container_width=True,
    )

    report_pa_components = pa_components
    report_pv_components = pv_components
    pa_diam_report = st.session_state.get("nv_pa_analysis_cache", {
        "mean_diameter_mm": None,
        "median_diameter_mm": None,
    })
    pv_diam_report = st.session_state.get("nv_pv_analysis_cache", {
        "mean_diameter_mm": None,
        "median_diameter_mm": None,
    })
    report = make_metrics_report(
        prediction,
        reference_image,
        report_pa_components,
        report_pv_components,
        pa_diam_report,
        pv_diam_report,
    )
    report_json = json.dumps(safe_json_value(report), indent=2)
    st.download_button(
        "⬇️ Download research analysis JSON",
        data=report_json,
        file_name="NeuroVessel_research_analysis.json",
        mime="application/json",
        use_container_width=True,
    )

    if gt_array is not None:
        gt_metrics = build_metrics_dataframe(prediction, gt_array)
        gt_csv = gt_metrics.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download full-volume GT metrics CSV",
            data=gt_csv,
            file_name="NeuroVessel_full_volume_GT_metrics.csv",
            mime="text/csv",
            use_container_width=True,
        )


# =============================================================================
# TAB 7: FIVE-PANEL CT COMPARISON
# =============================================================================

with tabs[6]:
    st.subheader("Synchronized five-panel axial CT comparison")
    st.caption(
        "All five panels use the same axial slice index. GT overlays are available "
        "only when a matching ground-truth label has passed geometry checks."
    )

    if gt_array is None:
        st.warning(
            "Load a matching ground-truth mask to enable the five-panel comparison."
        )
    elif gt_array.shape != prediction.shape:
        st.error("Ground truth and prediction shapes differ; comparison is unavailable.")
    else:
        five_panel_z = st.slider(
            "Shared axial slice",
            min_value=0,
            max_value=ct_array.shape[0] - 1,
            value=ct_array.shape[0] // 2,
            key="five_panel_z",
        )
        five_panel_fig = make_five_panel_figure(
            ct_array[five_panel_z],
            gt_array[five_panel_z],
            prediction[five_panel_z],
            five_panel_z,
        )
        st.pyplot(five_panel_fig, use_container_width=True)
        plt.close(five_panel_fig)

        st.markdown("### Full-volume PA/PV metrics")
        five_panel_metrics = build_metrics_dataframe(prediction, gt_array)
        five_panel_mean_dice = float(five_panel_metrics["Dice"].mean())
        metric_cols = st.columns(3)
        metric_cols[0].metric(
            "PA Dice", f"{five_panel_metrics.loc[0, 'Dice'] * 100:.2f}%"
        )
        metric_cols[1].metric(
            "PV Dice", f"{five_panel_metrics.loc[1, 'Dice'] * 100:.2f}%"
        )
        metric_cols[2].metric(
            "Mean foreground Dice", f"{five_panel_mean_dice * 100:.2f}%"
        )

        five_panel_metrics_display = five_panel_metrics.copy()
        for metric_name in ["Dice", "Precision", "Recall"]:
            five_panel_metrics_display[metric_name] = five_panel_metrics_display[
                metric_name
            ].map(lambda value: f"{value * 100:.2f}%")
        st.dataframe(
            five_panel_metrics_display,
            hide_index=True,
            use_container_width=True,
        )


# =============================================================================
# FINAL FOOTER
# =============================================================================

st.divider()
st.caption(
    "NeuroVessel V6.1 · Research prototype · No diagnosis, clinical validation, "
    "pulmonary-hypertension prediction, or anatomical branch validation is performed."
)
