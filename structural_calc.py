"""
Code to derive structural connectivity measures from sEEG contact coordinates and normative HCP connectome.
Patient-specific DTI derived connectivity to be implemented.

args: INPUT_FILE

Key assumptions:


Requirements:
Intended use with python3.12
Likely compatible with python3.10+
dipy
nibabel
"""

import itertools
import json
import re
import shlex
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import argparse
from nibabel.affines import apply_affine
from dipy.tracking.metrics import length as track_length
from dipy.tracking.utils import connectivity_matrix, length, subsegment
from helper_methods import getBipolarChannels, check_streamline_bounds, pad_inferior_z

# Edit variables below or pass as command line args
CONTACTS_TSV = None
TEMPLATE_NII = None
TRACTOGRAM_TRK = None
OUTPUT_DIR = None

MAX_SEGMENT_MM = 0.75


def safe_filename(name: str) -> str:
    """Convert a contact name into a safe filename."""
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name))
    return value.strip("_") or "contact"


def sphere_voxels(
        center_mm: np.ndarray,
        radius_mm: float,
        shape: tuple[int, int, int],
        affine: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    '''
    Find voxels within sphere ROI
    :param center_mm:
    :param radius_mm:
    :param shape:
    :param affine:
    :return:
    voxels
        Integer array of shape (n_voxels, 3).
    distance_squared
        Squared world-space distance of each voxel center from the ROI center.
    '''

    inverse_affine = np.linalg.inv(affine)

    # Transform a world-space bounding cube into voxel space.
    offsets = np.array(
        list(itertools.product((-radius_mm, radius_mm), repeat=3)),
        dtype=float,
    )
    voxel_corners = apply_affine(
        inverse_affine,
        center_mm[None, :] + offsets,
    )

    lower = np.floor(voxel_corners.min(axis=0)).astype(int) - 1
    upper = np.ceil(voxel_corners.max(axis=0)).astype(int) + 1

    lower = np.maximum(lower, 0)
    upper = np.minimum(upper, np.asarray(shape) - 1)

    if np.any(lower > upper):
        return np.empty((0, 3), dtype=int), np.empty(0)

    i, j, k = np.meshgrid(
        np.arange(lower[0], upper[0] + 1),
        np.arange(lower[1], upper[1] + 1),
        np.arange(lower[2], upper[2] + 1),
        indexing="ij",
    )

    voxels = np.column_stack(
        [i.ravel(), j.ravel(), k.ravel()]
    ).astype(int)

    world_coordinates = apply_affine(affine, voxels)
    distance_squared = np.sum(
        (world_coordinates - center_mm) ** 2,
        axis=1,
    )

    keep = distance_squared <= radius_mm ** 2
    return voxels[keep], distance_squared[keep]


def create_contact_rois(
        contacts: pd.DataFrame,
        reference_img: nib.spatialimages.SpatialImage,
        output_dir: Path,
        radius_mm: float,
        bipolar_convert=False,
        adjacent_prune=True,
) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Create individual binary masks and one nonoverlapping label image.

    Overlapping voxels are assigned to the nearest contact center.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    shape = reference_img.shape[:3]
    affine = reference_img.affine
    header = reference_img.header.copy()

    label_volume = np.zeros(shape, dtype=np.int16)
    nearest_distance_squared = np.full(shape, np.inf, dtype=np.float32)

    if not bipolar_convert:
        nodes = contacts.copy().reset_index(drop=True)
        nodes["label_id"] = np.arange(1, len(nodes) + 1)
    else:
        bp_nodes = getBipolarChannels(contacts['name'], adjacent_prune=adjacent_prune)
        cc = contacts.set_index('name', inplace=False)
        bp_df = cc.reindex(bp_nodes.get('anode')).reset_index().join(cc.reindex(bp_nodes.get('cathode')).reset_index(),
                                                                     how='inner', lsuffix='_anode', rsuffix='_cathode')
        bp_df['name'] = bp_nodes.get('ch_name')
        bp_df['x'] = bp_df[['x_anode', 'x_cathode']].mean(axis=1)
        bp_df['y'] = bp_df[['y_anode', 'y_cathode']].mean(axis=1)
        bp_df['z'] = bp_df[['z_anode', 'z_cathode']].mean(axis=1)
        nodes = bp_df[['name', 'x', 'y', 'z']]
        nodes["label_id"] = np.arange(1, len(nodes) + 1)

    for row_index, row in nodes.iterrows():
        label_id = int(row["label_id"])
        center = row[["x", "y", "z"]].to_numpy(dtype=float)

        voxels, distances_squared = sphere_voxels(center_mm=center, radius_mm=radius_mm, shape=shape, affine=affine)

        if len(voxels) == 0:
            # raise ValueError(f"No valid voxels for contact {row['name']}.")
            print(f"No valid voxels for contact {row['name']}. {center}")
            continue

        i, j, k = voxels.T

        # Save the individual binary ROI.
        binary_mask = np.zeros(shape, dtype=np.uint8)
        binary_mask[i, j, k] = 1

        mask_header = header.copy()
        mask_header.set_data_dtype(np.uint8)

        mask_path = output_dir.joinpath(f"label-{label_id:03d}_{safe_filename(row['name'])}_mask.nii.gz")

        nib.save(nib.Nifti1Image(binary_mask, affine, mask_header), mask_path)

        # For the combined atlas, assign overlap voxels to the closest center.
        previous_distance = nearest_distance_squared[i, j, k]
        replace = distances_squared < previous_distance

        label_volume[
            i[replace],
            j[replace],
            k[replace],
        ] = label_id

        nearest_distance_squared[
            i[replace],
            j[replace],
            k[replace],
        ] = distances_squared[replace]

        nodes.loc[row_index, "roi_mask"] = mask_path.name
        nodes.loc[row_index, "binary_roi_voxels"] = len(voxels)

    atlas_header = header.copy()
    atlas_header.set_data_dtype(np.int16)

    atlas_path = output_dir.joinpath(f"contacts_radius-{radius_mm:g}mm_dseg.nii.gz")

    nib.save(
        nib.Nifti1Image(label_volume, affine, atlas_header),
        atlas_path,
    )

    nodes["atlas_roi_voxels"] = [
        int(np.count_nonzero(label_volume == label_id))
        for label_id in nodes["label_id"]
    ]

    if (nodes["atlas_roi_voxels"] == 0).any():
        missing = nodes.loc[
            nodes["atlas_roi_voxels"] == 0,
            "name",
        ].tolist()
        raise RuntimeError(
            f"Contacts disappeared because of ROI overlap: {missing}"
        )

    nodes.to_csv(output_dir.joinpath("contact_nodes.tsv"), sep="\t", index=False)

    return label_volume, nodes


def intervoi_length_mm(sl, labels, i, j, centers):
    """Arc between the in-label samples nearest the two bipolar centers."""
    def nearest_indices(label):
        idx = np.flatnonzero(labels == label)
        if not len(idx):
            raise ValueError(f"DIPY reported label {label} but no sampled point matched")
        distances = np.linalg.norm(sl[idx] - centers[label - 1], axis=1)
        return idx[distances <= distances.min() + 1e-9]

    # Keep every intermediate point, including background and other VOIs.
    # For ties (e.g. a repeated visit), take the shortest tied arc once.
    a, b = nearest_indices(i), nearest_indices(j)
    distance = min(track_length(sl[min(p, q):max(p, q) + 1]) for p in a for q in b)
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError(f"Invalid inter-VOI distance for labels {i}, {j}")
    return distance


def connectivity_with_intervoi_lengths(streamlines, padded_affine, padded_labels, centers,
                                        batch_size=10000):
    """Keep only a batch of dense trajectories for indexing with DIPY's edge map."""
    shape = (len(centers) + 1,) * 2  # Index 0 is background.
    counts = np.zeros(shape, dtype=np.int64)
    edge_map = {}
    sum_inverse = np.zeros(shape)
    sum_distance = np.zeros(shape)
    short_count = np.zeros(shape, dtype=np.int64)
    inv = np.linalg.inv(padded_affine)
    linear, offset = inv[:3, :3].T.copy(), inv[:3, 3] + 0.5
    start = 0
    streamlines = iter(streamlines)

    while batch := list(itertools.islice(streamlines, batch_size)):
        batch_counts, batch_map = connectivity_matrix(batch, affine=padded_affine,
                                                      label_volume=padded_labels, inclusive=True,
                                                      symmetric=True, return_mapping=True)
        counts += batch_counts
        point_labels = {}
        for (i, j), indices in batch_map.items():
            if i == 0 or j == 0:
                continue
            # The original whole-tract lengths use global streamline indices.
            edge_map.setdefault((i, j), []).extend(start + k for k in indices)
            for k in indices:
                sl = batch[k]
                if k not in point_labels:
                    # Match DIPY's voxel-center convention on the padded grid.
                    ijk = np.floor(sl @ linear + offset).astype(np.intp)
                    point_labels[k] = padded_labels[tuple(ijk.T)]
                d = intervoi_length_mm(sl, point_labels[k], i, j, centers)
                sum_inverse[i, j] += 1.0 / d
                sum_distance[i, j] += d
                short_count[i, j] += d < 1.0  # QC only, no censoring.
        start += len(batch)

    mean_distance = np.divide(sum_distance, counts, out=np.zeros(shape), where=counts > 0)
    extra = {
        "sum_inverse_length": sum_inverse,
        "mean_length_mm": mean_distance,
        "count_under_1mm": short_count,
    }
    return counts, edge_map, {key: (m + m.T)[1:, 1:] for key, m in extra.items()}


def compute_connectivity(
        tractogram_path: Path,
        label_volume: np.ndarray,
        affine: np.ndarray,
        nodes: pd.DataFrame,
        output_dir: Path,
        max_segment_mm: float,
):
    """
    Calculate pass-through connectivity.

    A streamline contributes once to every unordered pair of contact ROIs
    that it intersects.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    tract_file = nib.streamlines.load(str(tractogram_path), lazy_load=True)  # keep in mind lazy-load
    # tract_file.tractogram.streamlines is a generator, do not attempt to re-use

    # Add intermediate points so streamline segments do not skip small ROIs.
    dense_streamlines_gen = subsegment(tract_file.tractogram.streamlines, max_segment_length=max_segment_mm)

    inv_affine = np.linalg.inv(affine)

    min_vox = np.full(3, np.inf)
    max_vox = np.full(3, -np.inf)

    for sl in tract_file.tractogram.streamlines:
        vox = apply_affine(inv_affine, sl)
        min_vox = np.minimum(min_vox, vox.min(axis=0))
        max_vox = np.maximum(max_vox, vox.max(axis=0))

    shape = np.asarray(label_volume.shape)
    pad_before = np.maximum(0, np.ceil(-min_vox).astype(int) + 1)
    pad_after = np.maximum(0, np.ceil(max_vox - (shape - 1)).astype(int) + 1)

    padding = tuple(zip(pad_before, pad_after))
    padded_labels = np.pad(label_volume, padding)
    padded_affine = affine.copy()
    padded_affine[:3, 3] -= affine[:3, :3] @ pad_before

    centers = nodes[["x", "y", "z"]].to_numpy(dtype=float)
    counts2D, edge_map, intervoi = connectivity_with_intervoi_lengths(
        dense_streamlines_gen, padded_affine, padded_labels, centers)

    euclidean_distance = np.linalg.norm(
        centers[:, None, :] - centers[None, :, :],
        axis=2,
    )

    matrices = {
        "streamline_count": counts2D[1:, 1:],
        "euclidean_contact_distance_mm": euclidean_distance,
        **intervoi,
    }

    names = nodes["name"].astype(str).tolist()

    for matrix_name, matrix in matrices.items():
        pd.DataFrame(matrix, index=names, columns=names).to_csv(output_dir.joinpath(f"{matrix_name}.csv"))

    np.savez_compressed(
        output_dir.joinpath("connectivity_matrices.npz"),
        names=np.asarray(names),
        centers_mm=centers,
        **matrices,
    )

    n_streamlines = np.sum([1 for _ in tract_file.tractogram.streamlines])
    connects = np.zeros(n_streamlines, dtype=bool)
    for (i, j), indices in edge_map.items():
        if i > 0 and j > 0:
            connects[indices] = True
    n_streamlines_intersecting_2plus_rois = int(connects.sum())

    metadata = {
        "tractogram": str(tractogram_path),
        "total_streamlines": n_streamlines,
        "streamlines_intersecting_two_or_more_rois": n_streamlines_intersecting_2plus_rois,
        "roi_radius_mm": RADIUS_MM,
        "maximum_resampled_segment_mm": max_segment_mm,
        "intervoi_length_definition": (
            "Distance along each streamline between the sampled points in each label "
            "nearest their respective bipolar centers. Shortest arc among ties. "
            "Sum of reciprocals in 1/mm. Zero for absent edges. Sub-mm counts are QC only."
        ),
        "connectivity_definition": (
            "Pass-through streamline intersection with "
            "nonoverlapping voxelized contact ROIs."
        ),
    }

    output_dir.joinpath("connectivity_metadata.json").write_text(json.dumps(metadata, indent=2))


def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if CONTACTS_TSV.name.endswith('.tsv'):
        contacts = pd.read_csv(CONTACTS_TSV, sep="\t")
    else:
        contacts = pd.read_csv(CONTACTS_TSV)

    required_columns = {"name", "x", "y", "z"}
    missing = required_columns - set(contacts.columns)

    if missing:
        raise ValueError(f"Missing contact columns: {sorted(missing)}")

    contacts[["x", "y", "z"]] = contacts[["x", "y", "z"]].apply(pd.to_numeric, errors="raise")

    template_img = nib.load(TEMPLATE_NII)

    label_volume, nodes = create_contact_rois(
        contacts=contacts,
        reference_img=template_img,
        output_dir=OUTPUT_DIR.joinpath("rois"),
        radius_mm=RADIUS_MM,
        bipolar_convert=True,
    )

    compute_connectivity(
        tractogram_path=TRACTOGRAM_TRK,
        label_volume=label_volume,
        affine=template_img.affine,
        nodes=nodes,
        output_dir=OUTPUT_DIR.joinpath("matrices"),
        max_segment_mm=MAX_SEGMENT_MM,
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--contacts_coordinates", type=str, default='')
    parser.add_argument("--template_image", type=str, default='')
    parser.add_argument("--tractogram", type=str, default='')
    parser.add_argument("--output_dir", type=str, default='')
    parser.add_argument("--radius", type=float, default=3.5)

    args = parser.parse_args()

    if CONTACTS_TSV is None:
        CONTACTS_TSV = args.contacts_coordinates
    if TEMPLATE_NII is None:
        TEMPLATE_NII = args.template_image
    if TRACTOGRAM_TRK is None:
        TRACTOGRAM_TRK = args.tractogram
    if OUTPUT_DIR is None:
        OUTPUT_DIR = args.output_dir

    RADIUS_MM = args.radius

    if not (CONTACTS_TSV and TEMPLATE_NII and TRACTOGRAM_TRK and OUTPUT_DIR):
        raise ValueError("Missing arguments! Need input file locations for contact coordinates, template image, "
                         "normative tractogram, and output directory ")

    CONTACTS_TSV = Path(" ".join(shlex.split(CONTACTS_TSV)))
    TEMPLATE_NII = Path(" ".join(shlex.split(TEMPLATE_NII)))
    TRACTOGRAM_TRK = Path(" ".join(shlex.split(TRACTOGRAM_TRK)))
    OUTPUT_DIR = Path(" ".join(shlex.split(OUTPUT_DIR)))

    run()

'''
python /Users/arjit/Documents/_Lab/thalamic_stim/seeg_graph/structural_calc.py \
--contacts_coordinates="/Users/arjit/Documents/_Lab/thalamic_stim/Colorado_thalamic_SEEG_data/derivatives/CUS002_22_09_19/registrations/Contacts_MNI_space.csv" \
--template_image=/Users/arjit/Documents/_Lab/thalamic_stim/FA_template_1000_HCP.nii.gz \
--tractogram=/Users/arjit/Documents/_Lab/thalamic_stim/dTOR_full_tractogram.trk \
--output_dir="/Users/arjit/Documents/_Lab/thalamic_stim/Colorado_thalamic_SEEG_data/derivatives/CUS002_22_09_19/registrations/normative_struct/"

'''
