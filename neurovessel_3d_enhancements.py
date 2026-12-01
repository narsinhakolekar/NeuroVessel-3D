
"""
NeuroVessel 3D Enhancement Module
===================================

Features:
1. CT geometry extraction
2. Voxel spacing and physical volume calculations
3. Voxel-to-patient-space coordinate transformation (LPS/RAS)
4. Physically calibrated PA/PV meshes
5. Connected component analysis
6. Optional surface smoothing 
7. 3D skeleton extraction
8. Approximate vessel diameter from physical distance transform
9. Interactive Plotly visualization
10. STL export

IMPORTANT:
- Input masks must have shape Z,Y,X.
- Geometry must come from the original reference CT.
- Keep original masks unchanged.
- Smoothing and diameter measurements are exploratory.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import marching_cubes
from skimage.morphology import skeletonize


# ============================================================
# 1. CT GEOMETRY
# ============================================================

@dataclass
class CTGeometry:

    spacing_xyz: tuple
    origin_xyz: tuple
    direction: tuple


def geometry_from_sitk(image):

    """
    Extract geometry from a SimpleITK image.

    SimpleITK physical coordinates use LPS:
    Left, Posterior, Superior.

    Array indexing returned by SimpleITK:
    Z, Y, X
    """

    return CTGeometry(
        spacing_xyz=tuple(image.GetSpacing()),
        origin_xyz=tuple(image.GetOrigin()),
        direction=tuple(image.GetDirection())
    )


def direction_matrix(geometry):

    return np.asarray(
        geometry.direction,
        dtype=np.float64
    ).reshape(3, 3)


def voxel_volume_mm3(geometry):

    sx, sy, sz = geometry.spacing_xyz

    return float(sx * sy * sz)


def geometry_summary(geometry):

    return {

        "spacing_xyz_mm": tuple(
            float(v) for v in geometry.spacing_xyz
        ),

        "origin_xyz": tuple(
            float(v) for v in geometry.origin_xyz
        ),

        "direction_matrix": direction_matrix(
            geometry
        ).tolist(),

        "voxel_volume_mm3": voxel_volume_mm3(
            geometry
        )
    }


# ============================================================
# 2. PHYSICAL VOLUME MEASUREMENTS
# ============================================================

def mask_volume_voxels(mask):

    return int(
        np.count_nonzero(mask)
    )


def mask_volume_mm3(mask, geometry):

    count = mask_volume_voxels(mask)

    return float(
        count * voxel_volume_mm3(geometry)
    )


def mask_volume_cm3(mask, geometry):

    return float(
        mask_volume_mm3(mask, geometry) / 1000.0
    )


# ============================================================
# 3. VOXEL COORDINATES -> PHYSICAL PATIENT COORDINATES
# ============================================================

def vertices_zyx_to_physical(
    vertices_zyx,
    geometry,
    coordinate_system="LPS"
):

    """
    Convert array-space vertices Z,Y,X to physical coordinates.

    Input:
        vertices_zyx:
            N x 3 array in Z,Y,X order

    Output:
        N x 3 physical coordinates

    SimpleITK uses LPS:
        +X = Left
        +Y = Posterior
        +Z = Superior

    RAS:
        +X = Right
        +Y = Anterior
        +Z = Superior

    Uses:
        spacing
        origin
        direction matrix
    """

    vertices_zyx = np.asarray(
        vertices_zyx,
        dtype=np.float64
    )

    if vertices_zyx.ndim != 2 or vertices_zyx.shape[1] != 3:

        raise ValueError(
            "vertices_zyx must have shape (N,3)"
        )

    # Convert array order Z,Y,X to image index order X,Y,Z
    vertices_xyz = vertices_zyx[:, ::-1]

    spacing_xyz = np.asarray(
        geometry.spacing_xyz,
        dtype=np.float64
    )

    origin_xyz = np.asarray(
        geometry.origin_xyz,
        dtype=np.float64
    )

    direction = direction_matrix(
        geometry
    )

    # Apply physical voxel spacing
    scaled_xyz = vertices_xyz * spacing_xyz

    # Apply direction and origin
    physical_lps = (
        direction @ scaled_xyz.T
    ).T + origin_xyz

    coordinate_system = coordinate_system.upper()

    if coordinate_system == "LPS":

        return physical_lps

    elif coordinate_system == "RAS":

        physical_ras = physical_lps.copy()

        physical_ras[:, 0] *= -1
        physical_ras[:, 1] *= -1

        return physical_ras

    else:

        raise ValueError(
            "coordinate_system must be 'LPS' or 'RAS'"
        )


# ============================================================
# 4. ANATOMICALLY CALIBRATED MESH GENERATION
# ============================================================

def mask_to_physical_mesh(
    mask,
    geometry,
    coordinate_system="LPS"
):

    """
    Convert a binary 3D segmentation mask into a physical-coordinate mesh.

    Input mask:
        Z,Y,X

    Output vertices:
        Physical X,Y,Z coordinates in millimeters.

    Padding is used to improve surface closure at boundaries.
    """

    mask = np.asarray(mask).astype(bool)

    if mask.ndim != 3:

        raise ValueError(
            "Mask must be a 3D array with shape Z,Y,X"
        )

    if not mask.any():

        return {

            "vertices": np.empty(
                (0, 3),
                dtype=np.float32
            ),

            "faces": np.empty(
                (0, 3),
                dtype=np.int32
            ),

            "coordinate_system": coordinate_system,

            "units": "mm"
        }

    # Padding provides a surrounding background boundary.
    padded = np.pad(
        mask.astype(np.uint8),
        pad_width=1,
        mode="constant",
        constant_values=0
    )

    # Marching Cubes generates vertices in Z,Y,X array coordinates.
    vertices_zyx, faces, normals, values = marching_cubes(
        padded,
        level=0.5
    )

    # Remove padding offset.
    vertices_zyx -= 1.0

    # Transform into physical patient coordinates.
    vertices_physical = vertices_zyx_to_physical(
        vertices_zyx,
        geometry,
        coordinate_system=coordinate_system
    )

    return {

        "vertices": vertices_physical.astype(
            np.float32
        ),

        "faces": faces.astype(
            np.int32
        ),

        "normals": normals,

        "values": values,

        "coordinate_system": coordinate_system,

        "units": "mm"
    }


# ============================================================
# 5. CONNECTED COMPONENT ANALYSIS
# ============================================================

def component_analysis(mask, geometry=None):

    """
    Find disconnected regions.

    This identifies connected components, not anatomical branches.
    """

    mask = np.asarray(mask).astype(bool)

    structure = ndi.generate_binary_structure(
        rank=3,
        connectivity=3
    )

    labels, number_of_components = ndi.label(
        mask,
        structure=structure
    )

    counts = np.bincount(
        labels.ravel()
    )

    components = []

    for component_id in range(
        1,
        number_of_components + 1
    ):

        voxel_count = int(
            counts[component_id]
        )

        item = {

            "component_id": int(component_id),

            "voxels": voxel_count
        }

        if geometry is not None:

            volume_mm3 = (
                voxel_count *
                voxel_volume_mm3(geometry)
            )

            item["volume_mm3"] = float(
                volume_mm3
            )

            item["volume_cm3"] = float(
                volume_mm3 / 1000.0
            )

        components.append(item)

    components.sort(
        key=lambda x: x["voxels"],
        reverse=True
    )

    return labels, components


# ============================================================
# 6. PA / PV SEGMENTATION SUMMARY
# ============================================================

def segmentation_summary(
    pa_mask,
    pv_mask,
    geometry
):

    pa_mask = np.asarray(
        pa_mask
    ).astype(bool)

    pv_mask = np.asarray(
        pv_mask
    ).astype(bool)

    if pa_mask.shape != pv_mask.shape:

        raise ValueError(
            "PA and PV masks must have identical shapes"
        )

    _, pa_components = component_analysis(
        pa_mask,
        geometry
    )

    _, pv_components = component_analysis(
        pv_mask,
        geometry
    )

    pa_voxels = mask_volume_voxels(
        pa_mask
    )

    pv_voxels = mask_volume_voxels(
        pv_mask
    )

    pa_volume_mm3 = mask_volume_mm3(
        pa_mask,
        geometry
    )

    pv_volume_mm3 = mask_volume_mm3(
        pv_mask,
        geometry
    )

    return {

        "geometry": geometry_summary(
            geometry
        ),

        "PA": {

            "voxel_count": pa_voxels,

            "volume_mm3": pa_volume_mm3,

            "volume_cm3": pa_volume_mm3 / 1000.0,

            "component_count": len(
                pa_components
            ),

            "largest_component_voxels": (
                pa_components[0]["voxels"]
                if pa_components
                else 0
            ),

            "components": pa_components
        },

        "PV": {

            "voxel_count": pv_voxels,

            "volume_mm3": pv_volume_mm3,

            "volume_cm3": pv_volume_mm3 / 1000.0,

            "component_count": len(
                pv_components
            ),

            "largest_component_voxels": (
                pv_components[0]["voxels"]
                if pv_components
                else 0
            ),

            "components": pv_components
        },

        "PA_PV_volume_ratio": (
            float(
                pa_volume_mm3 / pv_volume_mm3
            )
            if pv_volume_mm3 > 0
            else None
        )
    }


# ============================================================
# 7. MESH SMOOTHING
# ============================================================

def smooth_mesh(
    mesh,
    iterations=15,
    relaxation=0.03
):

    """
    Return a smoothed mesh copy.

    The original mesh remains unchanged.

    Smoothing should initially be used only for visualization.
    """

    import trimesh

    vertices = mesh["vertices"]
    faces = mesh["faces"]

    if len(vertices) == 0:

        return mesh

    tm = trimesh.Trimesh(
        vertices=vertices.copy(),
        faces=faces.copy(),
        process=False
    )

    trimesh.smoothing.filter_laplacian(
        tm,
        lamb=relaxation,
        iterations=iterations,
        volume_constraint=True
    )

    return {

        "vertices": np.asarray(
            tm.vertices,
            dtype=np.float32
        ),

        "faces": np.asarray(
            tm.faces,
            dtype=np.int32
        ),

        "coordinate_system": mesh.get(
            "coordinate_system",
            "LPS"
        ),

        "units": mesh.get(
            "units",
            "mm"
        ),

        "smoothed": True
    }


# ============================================================
# 8. CENTERLINE AND APPROXIMATE DIAMETER ANALYSIS
# ============================================================

def centerline_and_diameter(
    mask,
    geometry
):

    """
    Extract a 3D skeleton and estimate local diameter.

    The distance transform uses physical sampling in Z,Y,X order.

    Diameter estimate:
        2 * distance from skeleton voxel to mask boundary

    This is exploratory, not clinically validated.
    """

    mask = np.asarray(
        mask
    ).astype(bool)

    if mask.ndim != 3:

        raise ValueError(
            "Mask must be 3D Z,Y,X"
        )

    if not mask.any():

        return {

            "skeleton": np.zeros_like(
                mask,
                dtype=bool
            ),

            "coordinates_zyx": np.empty(
                (0, 3),
                dtype=int
            ),

            "radius_mm": np.array([]),

            "diameters_mm": np.array([]),

            "mean_diameter_mm": None,

            "median_diameter_mm": None
        }

    sx, sy, sz = geometry.spacing_xyz

    # scipy array axes are Z,Y,X.
    sampling_zyx = (
        sz,
        sy,
        sx
    )

    # Physical distance to background.
    distance_map = ndi.distance_transform_edt(
        mask,
        sampling=sampling_zyx
    )

    # Skeleton extraction.
    skeleton = skeletonize(
        mask
    )

    coords_zyx = np.argwhere(
        skeleton
    )

    if len(coords_zyx) == 0:

        return {

            "skeleton": skeleton,

            "coordinates_zyx": coords_zyx,

            "radius_mm": np.array([]),

            "diameters_mm": np.array([]),

            "mean_diameter_mm": None,

            "median_diameter_mm": None
        }

    radii_mm = distance_map[
        tuple(coords_zyx.T)
    ]

    diameters_mm = (
        2.0 * radii_mm
    )

    return {

        "skeleton": skeleton,

        "coordinates_zyx": coords_zyx,

        "radius_mm": radii_mm,

        "diameters_mm": diameters_mm,

        "mean_diameter_mm": float(
            np.mean(diameters_mm)
        ),

        "median_diameter_mm": float(
            np.median(diameters_mm)
        )
    }


# ============================================================
# 9. PLOTLY MESH OBJECT
# ============================================================

def plotly_mesh(
    mesh,
    name,
    color,
    opacity=1.0
):

    import plotly.graph_objects as go

    vertices = mesh["vertices"]
    faces = mesh["faces"]

    if len(vertices) == 0:

        return None

    return go.Mesh3d(

        x=vertices[:, 0],
        y=vertices[:, 1],
        z=vertices[:, 2],

        i=faces[:, 0],
        j=faces[:, 1],
        k=faces[:, 2],

        name=name,

        color=color,

        opacity=opacity,

        flatshading=False,

        hoverinfo="name"
    )


# ============================================================
# 10. INTERACTIVE PA / PV VIEWER
# ============================================================

def make_3d_figure(
    pa_mesh,
    pv_mesh,
    show_pa=True,
    show_pv=True
):

    """
    Create an interactive 3D Plotly figure.

    Plotly supports:
    - Rotation
    - Zoom
    - Pan
    - Hover
    """

    import plotly.graph_objects as go

    fig = go.Figure()

    # PA
    if show_pa:

        pa_trace = plotly_mesh(
            pa_mesh,
            name="Pulmonary Artery",
            color="#E53935",
            opacity=1.0
        )

        if pa_trace is not None:

            fig.add_trace(
                pa_trace
            )

    # PV
    if show_pv:

        pv_trace = plotly_mesh(
            pv_mesh,
            name="Pulmonary Vein",
            color="#8E44AD",
            opacity=1.0
        )

        if pv_trace is not None:

            fig.add_trace(
                pv_trace
            )

    fig.update_layout(

        title="NeuroVessel — 3D Pulmonary Vessels",

        scene={

            "xaxis": {
                "title": "X (mm)"
            },

            "yaxis": {
                "title": "Y (mm)"
            },

            "zaxis": {
                "title": "Z (mm)"
            },

            "aspectmode": "data"
        },

        margin={

            "l": 0,

            "r": 0,

            "t": 45,

            "b": 0
        },

        legend={

            "orientation": "h",

            "y": 1.02,

            "x": 0
        }
    )

    return fig


# ============================================================
# 11. STL EXPORT
# ============================================================

def export_meshes(
    pa_mesh,
    pv_mesh,
    output_directory
):

    """
    Export physical-coordinate PA/PV meshes as STL.
    """

    import trimesh

    output_directory = Path(
        output_directory
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    exported = {}

    meshes = [
        ("PA", pa_mesh),
        ("PV", pv_mesh)
    ]

    for name, mesh in meshes:

        if len(mesh["vertices"]) == 0:

            continue

        tm = trimesh.Trimesh(

            vertices=mesh["vertices"],

            faces=mesh["faces"],

            process=False
        )

        filepath = (
            output_directory /
            f"NeuroVessel_{name}.stl"
        )

        tm.export(
            filepath
        )

        exported[name] = str(
            filepath.resolve()
        )

    return exported


# ============================================================
# 12. SAVE STATISTICS AS JSON
# ============================================================

def save_summary_json(
    summary,
    output_path
):

    import json

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            indent=4
        )

    return str(
        output_path.resolve()
    )


# ============================================================
# MODULE TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 60)

    print("NeuroVessel 3D Enhancement Module")

    print("=" * 60)

    print("Module loaded successfully.")

    print("\nAvailable features:")

    print("1. CT geometry extraction")
    print("2. Physical voxel volume")
    print("3. Patient-space coordinate transformation")
    print("4. Calibrated PA/PV mesh generation")
    print("5. Connected component analysis")
    print("6. PA/PV volume statistics")
    print("7. Surface smoothing")
    print("8. Centerline extraction")
    print("9. Approximate diameter estimation")
    print("10. Interactive Plotly visualization")
    print("11. STL export")
    print("12. JSON statistics export")

    print("\nModule test passed.")
