#%%
# ============================================================
# AUTOMATED COREGISTRATION - CA103
#
# MNE 1.11
#
# Strategy:
#   1. Load original MEG digitization
#   2. Estimate MRI fiducials from fsaverage
#   3. Initial fiducial fitting
#   4. Initial ICP (6 iterations)
#   5. Remove headshape outliers (> 5 mm)
#   6. Final ICP (20 iterations)
#   7. Compute headshape-to-MRI distances
#   8. Display final 3D alignment
#
# IMPORTANT:
#   - Uses original digitization points from the raw FIF
#   - Does not manually mark MRI fiducials
#   - Does not save trans.fif yet
#   - Only evaluates CA103
# ============================================================


# ============================================================
# 0. ENVIRONMENT
# ============================================================

import os

# Force XWayland before importing Qt/PyVista/MNE
os.environ["QT_QPA_PLATFORM"] = "xcb"

import sys
from pathlib import Path

import numpy as np

from qtpy.QtWidgets import QApplication

import mne
from mne.coreg import Coregistration
from mne.io import read_info

from blab_meeg.utils.paths import create_output_folders


# ============================================================
# 1. CONFIGURATION
# ============================================================

INROOT = Path(
    "/mnt/data/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE"
)

SUBJECTS_DIR = Path(
    "/mnt/data/home/blab/COGITATE/DATA/"
    "COG_MEEG_EXP1_RELEASE_OUTPUT/FreeSurfer"
)

SUBJECT = "CA103"

# ICP parameters
INITIAL_ICP_ITERATIONS = 6
FINAL_ICP_ITERATIONS = 20

# Headshape outlier threshold (meters)
OUTLIER_DISTANCE = 0.005  # 5 mm


# ============================================================
# 2. PATHS
# ============================================================

paths = create_output_folders(
    subject=SUBJECT,
    inroot=INROOT,
)

raw_file = (
    paths["03_ica"]
    / f"{SUBJECT}_03_ica_concat_raw.fif"
)

head_dense_file = (
    SUBJECTS_DIR
    / SUBJECT
    / "bem"
    / f"{SUBJECT}-head-dense.fif"
)


# ============================================================
# 3. CHECK INPUT FILES
# ============================================================

print("\n" + "=" * 65)
print("AUTOMATED COREGISTRATION")
print("=" * 65)

if not raw_file.is_file():
    raise FileNotFoundError(
        f"Raw file not found:\n{raw_file}"
    )

if not head_dense_file.is_file():
    raise FileNotFoundError(
        f"High-resolution head surface not found:\n"
        f"{head_dense_file}"
    )

if not (SUBJECTS_DIR / SUBJECT / "surf" / "lh.white").is_file():
    raise FileNotFoundError(
        f"FreeSurfer reconstruction incomplete for {SUBJECT}"
    )

print(f"Subject: {SUBJECT}")
print(f"Raw: {raw_file}")
print(f"Subjects dir: {SUBJECTS_DIR}")
print(f"Head surface: {head_dense_file.name}")


# ============================================================
# 4. INITIALIZE QT APPLICATION
# ============================================================

app = QApplication.instance()

if app is None:
    app = QApplication(sys.argv)

# Explicitly use PyVistaQt
mne.viz.set_3d_backend("pyvistaqt")


# ============================================================
# 5. LOAD MEASUREMENT INFORMATION
# ============================================================

print("\nSTEP 1: Loading measurement information...")

info = read_info(
    raw_file,
    verbose=False,
)

dig = info.get("dig") or []

if len(dig) == 0:
    raise RuntimeError(
        "No digitization points found in raw.info['dig']."
    )

print(f"Total digitization points: {len(dig)}")


# Count digitization types
from mne.io.constants import FIFF

n_fid = sum(
    p["kind"] == FIFF.FIFFV_POINT_CARDINAL
    for p in dig
)

n_hpi = sum(
    p["kind"] == FIFF.FIFFV_POINT_HPI
    for p in dig
)

n_hsp = sum(
    p["kind"] == FIFF.FIFFV_POINT_EXTRA
    for p in dig
)

print(f"  Fiducials: {n_fid}")
print(f"  HPI: {n_hpi}")
print(f"  Headshape: {n_hsp}")

if n_fid != 3:
    raise RuntimeError(
        f"Expected 3 fiducials, found {n_fid}."
    )

if n_hsp < 5:
    raise RuntimeError(
        f"Not enough headshape points: {n_hsp}."
    )


# ============================================================
# 6. INITIALIZE COREGISTRATION
# ============================================================

print("\nSTEP 2: Initializing Coregistration...")

coreg = Coregistration(
    info=info,
    subject=SUBJECT,
    subjects_dir=SUBJECTS_DIR,
    fiducials="estimated",
)

# Do not estimate MRI scaling
coreg.set_scale_mode(None)


# ============================================================
# 7. INITIAL FIDUCIAL FITTING
# ============================================================

print("\nSTEP 3: Initial fiducial fitting")

coreg.fit_fiducials(
    verbose=True,
)


# ============================================================
# 8. INITIAL ICP
# ============================================================

print("\nSTEP 4: Initial ICP")

coreg.fit_icp(
    n_iterations=INITIAL_ICP_ITERATIONS,
    nasion_weight=2.0,
    verbose=True,
)


# ============================================================
# 9. REMOVE HEADSHAPE OUTLIERS
# ============================================================

print("\nSTEP 5: Removing headshape outliers")

# Exclude headshape points more than 5 mm from MRI surface
coreg.omit_head_shape_points(
    distance=OUTLIER_DISTANCE,
)


# ============================================================
# 10. FINAL ICP
# ============================================================

print("\nSTEP 6: Final ICP")

coreg.fit_icp(
    n_iterations=FINAL_ICP_ITERATIONS,
    nasion_weight=10.0,
    verbose=True,
)


# ============================================================
# 11. FINAL HEADSHAPE-TO-MRI DISTANCES
# ============================================================

print("\nSTEP 7: Computing final distance metrics")

# IMPORTANT:
# Use the original info to evaluate ALL original EXTRA points,
# including points excluded from the final ICP.
#
# dig_kinds="extra" means only headshape points are evaluated.
# Fiducials and HPI are NOT included in these metrics.

distances_hsp = mne.dig_mri_distances(
    info=info,
    trans=coreg.trans,
    subject=SUBJECT,
    subjects_dir=SUBJECTS_DIR,
    dig_kinds="extra",
    verbose=False,
)

# Convert meters to millimeters
distances_hsp_mm = distances_hsp * 1000


# ============================================================
# 12. DISTANCE SUMMARY
# ============================================================

def report_distances(name, values):

    values = np.asarray(values)

    if len(values) == 0:
        print(f"\n{name}: no points")
        return

    print("\n" + name)
    print("-" * 45)

    print(f"Number of points: {len(values)}")

    print(f"Mean:   {np.mean(values):.2f} mm")
    print(f"Median: {np.median(values):.2f} mm")
    print(f"SD:     {np.std(values):.2f} mm")

    print(f"P95:    {np.percentile(values, 95):.2f} mm")

    print(f"Max:    {np.max(values):.2f} mm")

    print(f"> 5 mm:  {np.sum(values > 5)}")
    print(f"> 10 mm: {np.sum(values > 10)}")

    # Show individual points above 5 mm
    outlier_idx = np.where(values > 5)[0]

    if len(outlier_idx) > 0:

        print("\nPoints above 5 mm:")

        for idx in outlier_idx:

            print(
                f"  Original headshape point "
                f"{idx + 1}: {values[idx]:.2f} mm"
            )


report_distances(
    "HEADSHAPE TO MRI DISTANCES",
    distances_hsp_mm,
)


# ============================================================
# 13. FINAL TRANSFORMATION
# ============================================================

print("\n" + "=" * 65)
print("FINAL HEAD -> MRI TRANSFORMATION")
print("=" * 65)

print(coreg.trans)

print("\nScale factors:")
print(coreg.scale)

print("\nNo trans.fif has been saved.")


# ============================================================
# 14. FINAL 3D VISUALIZATION
# ============================================================

print("\n" + "=" * 65)
print("STEP 8: Opening final 3D alignment visualization")
print("=" * 65)

fig_final = mne.viz.plot_alignment(
    info=info,
    trans=coreg.trans,
    subject=SUBJECT,
    subjects_dir=SUBJECTS_DIR,
    surfaces="head-dense",
    dig=True,
    eeg=[],
    meg="sensors",
    show_axes=True,
    coord_frame="meg",
)

# Set initial camera view
mne.viz.set_3d_view(
    fig_final,
    azimuth=45,
    elevation=80,
    distance=0.6,
    focalpoint=(0.0, 0.0, 0.0),
)

# Window must remain open until manually closed
print("\n3D visualization is open.")
print("Inspect the alignment and close the window when finished.")

# Execute Qt event loop
exec_qt = getattr(app, "exec", None)

if exec_qt is None:
    exec_qt = app.exec_

exec_qt()


# ============================================================
# 15. END
# ============================================================

print("\n" + "=" * 65)
print("COREGISTRATION DIAGNOSTIC FINISHED")
print("=" * 65)

print(f"Subject: {SUBJECT}")
print(f"Headshape points evaluated: {len(distances_hsp_mm)}")
print(f"Final median distance: {np.median(distances_hsp_mm):.2f} mm")

print("\nTransformation was NOT saved.")
print("Visual QC must be completed before saving.")
#%%


# ============================================================
# COREGISTRATION SPATIAL DIAGNOSTICS
#
# Subjects: CA106, CA107
#
# Outputs:
#   - Per-point headshape coordinates
#   - Initial and final distances
#   - Frontal region classification
#   - CSV for each subject
#
# DOES NOT SAVE trans.fif
# ============================================================

import csv
import numpy as np
import mne

from pathlib import Path
from mne.coreg import Coregistration
from mne.io import read_info
from mne.io.constants import FIFF

from blab_meeg.utils.paths import create_output_folders


# ============================================================
# CONFIG
# ============================================================

INROOT = Path(
    "/mnt/data/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE"
)

SUBJECTS_DIR = Path(
    "/mnt/data/home/blab/COGITATE/DATA/"
    "COG_MEEG_EXP1_RELEASE_OUTPUT/FreeSurfer"
)

SUBJECTS = [
    "CA106",
    "CA107",
]

OUTLIER_THRESHOLD = 5.0 / 1000


# ============================================================
# HELPERS
# ============================================================

def print_summary(name, distances):

    distances = np.asarray(distances) * 1000

    if len(distances) == 0:
        print(f"{name}: no points")
        return

    print(f"\n{name} (n={len(distances)})")
    print(f"  Mean:   {np.mean(distances):.2f} mm")
    print(f"  Median: {np.median(distances):.2f} mm")
    print(f"  P95:    {np.percentile(distances, 95):.2f} mm")
    print(f"  >5 mm:  {np.sum(distances > 5)}")
    print(f"  >10 mm: {np.sum(distances > 10)}")


# ============================================================
# MAIN
# ============================================================

for subject in SUBJECTS:

    print("\n" + "=" * 65)
    print(f"SPATIAL DIAGNOSTICS: {subject}")
    print("=" * 65)

    paths = create_output_folders(
        subject=subject,
        inroot=INROOT,
    )

    raw_file = (
        paths["03_ica"]
        / f"{subject}_03_ica_concat_raw.fif"
    )

    info = read_info(
        raw_file,
        verbose=False,
    )

    # Original headshape points in head coordinates
    hsp = [
        p for p in info["dig"]
        if p["kind"] == FIFF.FIFFV_POINT_EXTRA
    ]

    coords_mm = np.array([
        p["r"] * 1000 for p in hsp
    ])

    if len(coords_mm) == 0:
        raise RuntimeError(
            f"{subject}: no headshape points found."
        )

    # --------------------------------------------------------
    # INITIAL FIT
    # --------------------------------------------------------

    coreg = Coregistration(
        info=info,
        subject=subject,
        subjects_dir=SUBJECTS_DIR,
        fiducials="estimated",
    )

    coreg.set_scale_mode(None)

    coreg.fit_fiducials(
        verbose=False,
    )

    coreg.fit_icp(
        n_iterations=6,
        nasion_weight=2.0,
        hsp_weight=1.0,
        hpi_weight=1.0,
        verbose=False,
    )

    initial_distances = mne.dig_mri_distances(
        info=info,
        trans=coreg.trans,
        subject=subject,
        subjects_dir=SUBJECTS_DIR,
        dig_kinds="extra",
        exclude_frontal=False,
        verbose=False,
    )

    initial_mm = initial_distances * 1000

    # --------------------------------------------------------
    # REMOVE OUTLIERS AND FINAL FIT
    # --------------------------------------------------------

    coreg.omit_head_shape_points(
        distance=OUTLIER_THRESHOLD,
    )

    coreg.fit_icp(
        n_iterations=20,
        nasion_weight=10.0,
        hsp_weight=1.0,
        hpi_weight=1.0,
        verbose=False,
    )

    # --------------------------------------------------------
    # FINAL DISTANCES: ALL HEADSHAPE POINTS
    # --------------------------------------------------------

    final_distances = mne.dig_mri_distances(
        info=info,
        trans=coreg.trans,
        subject=subject,
        subjects_dir=SUBJECTS_DIR,
        dig_kinds="extra",
        exclude_frontal=False,
        verbose=False,
    )

    final_mm = final_distances * 1000

    # --------------------------------------------------------
    # IDENTIFY FRONTAL POINTS
    #
    # MNE definition:
    # z < 0 and y > 0
    # --------------------------------------------------------

    frontal = (
        (coords_mm[:, 2] < 0)
        & (coords_mm[:, 1] > 0)
    )

    # Distances excluding frontal points
    nonfrontal_distances = mne.dig_mri_distances(
        info=info,
        trans=coreg.trans,
        subject=subject,
        subjects_dir=SUBJECTS_DIR,
        dig_kinds="extra",
        exclude_frontal=True,
        verbose=False,
    )

    print_summary(
        "ALL HEADSHAPE",
        final_distances,
    )

    print_summary(
        "FRONTAL REGION",
        final_distances[frontal],
    )

    print_summary(
        "NON-FRONTAL REGION",
        final_distances[~frontal],
    )

    print_summary(
        "MNE exclude_frontal=True",
        nonfrontal_distances,
    )

    print("\nRegional outlier counts:")

    print(
        "  Frontal >5 mm:",
        np.sum(final_mm[frontal] > 5),
    )

    print(
        "  Non-frontal >5 mm:",
        np.sum(final_mm[~frontal] > 5),
    )

    # --------------------------------------------------------
    # SAVE INDIVIDUAL POINT TABLE
    # --------------------------------------------------------

    output_file = (
        SUBJECTS_DIR
        / "coreg"
        / f"{subject}_headshape_spatial_diagnostics.csv"
    )

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "point_index",
            "x_head_mm",
            "y_head_mm",
            "z_head_mm",
            "initial_distance_mm",
            "final_distance_mm",
            "frontal_region",
            "excluded_from_initial_icp",
            "final_outlier_over_5mm",
        ])

        for i in range(len(hsp)):

            writer.writerow([
                i + 1,

                round(coords_mm[i, 0], 3),
                round(coords_mm[i, 1], 3),
                round(coords_mm[i, 2], 3),

                round(initial_mm[i], 3),
                round(final_mm[i], 3),

                bool(frontal[i]),

                bool(initial_mm[i] >= 5.0),

                bool(final_mm[i] > 5.0),
            ])

    # --------------------------------------------------------
    # PRINT FINAL OUTLIERS
    # --------------------------------------------------------

    outliers = np.where(final_mm > 5)[0]

    print("\nFINAL OUTLIER COORDINATES (>5 mm)")
    print("-" * 65)

    for i in outliers:

        x, y, z = coords_mm[i]

        print(
            f"Point {i+1:3d} | "
            f"X={x:7.2f} | "
            f"Y={y:7.2f} | "
            f"Z={z:7.2f} | "
            f"Distance={final_mm[i]:6.2f} mm | "
            f"Frontal={frontal[i]}"
        )

    print(f"\nSaved: {output_file}")

print("\nSPATIAL DIAGNOSTICS FINISHED")

# %%

# ============================================================
# EXPERIMENT: ORIGINAL T1 vs SMOOTHED T1
#
# Purpose:
# Determine whether FWHM 3 mm smoothing is affecting
# MEG-MRI coregistration quality.
#
# Subjects:
#   CA103 - control
#   CA106 - problematic
#   CA107 - problematic
#
# Experimental MRI:
#   T1.mgz (WITHOUT additional Gaussian smoothing)
#
# Everything else remains identical:
#   - Same digitization
#   - Same fsaverage fiducial estimation
#   - Same ICP parameters
#   - Same outlier threshold
#   - Same QC thresholds
#
# SAFETY:
#   - Backs up current smoothed surfaces.
#   - Generates original-T1 surfaces temporarily.
#   - Saves experimental surfaces separately.
#   - Restores original smoothed surfaces automatically.
#   - Never overwrites the production trans.fif.
# ============================================================


# ============================================================
# 0. IMPORTS
# ============================================================

import os

os.environ["SUBJECTS_DIR"] = (
    "/mnt/data/home/blab/COGITATE/DATA/"
    "COG_MEEG_EXP1_RELEASE_OUTPUT/FreeSurfer"
)

import csv
import json
import shutil
import traceback

from datetime import datetime
from pathlib import Path

import numpy as np
import mne

from mne.bem import make_scalp_surfaces
from mne.coreg import Coregistration
from mne.io import read_info
from mne.io.constants import FIFF

from blab_meeg.utils.paths import create_output_folders


# ============================================================
# 1. CONFIGURATION
# ============================================================

INROOT = Path(
    "/mnt/data/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE"
)

SUBJECTS_DIR = Path(
    "/mnt/data/home/blab/COGITATE/DATA/"
    "COG_MEEG_EXP1_RELEASE_OUTPUT/FreeSurfer"
)

SUBJECTS = [
    "CA103",
    "CA106",
    "CA107",
]

# ------------------------------------------------------------
# ORIGINAL MRI
# ------------------------------------------------------------

ORIGINAL_MRI = "T1.mgz"

# The baseline comparison used FWHM 3 mm.
BASELINE_FWHM_MM = 3.0

# ------------------------------------------------------------
# ICP
# ------------------------------------------------------------

INITIAL_ICP_ITERATIONS = 6
FINAL_ICP_ITERATIONS = 20

OUTLIER_DISTANCE_MM = 5.0

# ------------------------------------------------------------
# QC: SAME THRESHOLDS AS PREVIOUS PIPELINE
# ------------------------------------------------------------

QC_MIN_HEADSHAPE_POINTS = 50

QC_MAX_MEDIAN_MM = 3.0
QC_MAX_P95_MM = 5.0

QC_MAX_FRACTION_OVER_5MM = 0.05

QC_HARD_MAX_POINT_MM = 20.0

# ------------------------------------------------------------
# EXPERIMENT OUTPUT
# ------------------------------------------------------------

RUN_ID = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

EXPERIMENT_DIR = (
    SUBJECTS_DIR
    / "coreg"
    / f"original_T1_comparison_{RUN_ID}"
)

EXPERIMENT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

SUMMARY_CSV = (
    EXPERIMENT_DIR
    / "original_T1_comparison.csv"
)

os.environ["SUBJECTS_DIR"] = str(SUBJECTS_DIR)


# ============================================================
# 2. PATH HELPERS
# ============================================================

def get_subject_paths(subject):

    return create_output_folders(
        subject=subject,
        inroot=INROOT,
    )


def get_subject_dir(subject, paths):

    return paths["freesurfer"] / subject


def get_raw_file(subject, paths):

    return (
        paths["03_ica"]
        / f"{subject}_03_ica_concat_raw.fif"
    )


def get_baseline_report(subject, paths):

    return (
        paths["freesurfer_coreg"]
        / f"{subject}-coreg-qc.json"
    )


# ============================================================
# 3. FILES TO BACK UP
# ============================================================

def get_managed_surface_files(subject):

    return [
        Path("mri") / "seghead.mgz",

        Path("surf") / "lh.seghead",
        Path("surf") / "lh.smseghead",

        Path("bem") / f"{subject}-head-dense.fif",
        Path("bem") / f"{subject}-head-medium.fif",
        Path("bem") / f"{subject}-head-sparse.fif",

        Path("bem") / (
            f".head_surface_fwhm_{BASELINE_FWHM_MM:g}mm.done"
        ),
    ]


# ============================================================
# 4. BACK UP SMOOTHED SURFACES
# ============================================================

def backup_smoothed_surfaces(subject, paths):

    subject_dir = get_subject_dir(
        subject,
        paths,
    )

    bem_dir = subject_dir / "bem"

    head_dense = (
        bem_dir / f"{subject}-head-dense.fif"
    )

    marker = (
        bem_dir
        / f".head_surface_fwhm_{BASELINE_FWHM_MM:g}mm.done"
    )

    # --------------------------------------------------------
    # Verify that the current surface is the expected
    # FWHM 3 mm version.
    # --------------------------------------------------------

    if not marker.is_file():

        raise RuntimeError(
            f"{subject}: FWHM {BASELINE_FWHM_MM} mm marker "
            "not found. Cannot safely identify current surface."
        )

    if not head_dense.is_file():

        raise RuntimeError(
            f"{subject}: current head-dense.fif not found."
        )

    # --------------------------------------------------------
    # Backup directory
    # --------------------------------------------------------

    subject_experiment_dir = (
        EXPERIMENT_DIR / subject
    )

    backup_dir = (
        subject_experiment_dir
        / "smoothed_surface_backup"
    )

    backup_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    managed_files = get_managed_surface_files(
        subject
    )

    state = {}

    print(
        f"\n{subject}: backing up current smoothed surfaces..."
    )

    for relative_path in managed_files:

        source = subject_dir / relative_path

        exists = source.is_file()

        state[relative_path.as_posix()] = exists

        if exists:

            destination = backup_dir / relative_path

            destination.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            shutil.copy2(
                source,
                destination,
            )

            print(
                f"  Backed up: {relative_path}"
            )

    # Save backup manifest
    manifest = {
        "subject": subject,
        "baseline_mri": (
            f"T1_smoothed_fwhm_{BASELINE_FWHM_MM:g}mm.mgz"
        ),
        "backup_files": state,
    }

    with (
        backup_dir / "backup_manifest.json"
    ).open("w", encoding="utf-8") as f:

        json.dump(
            manifest,
            f,
            indent=4,
        )

    return backup_dir, state


# ============================================================
# 5. RESTORE SMOOTHED SURFACES
# ============================================================

def restore_smoothed_surfaces(
    subject,
    paths,
    backup_dir,
    state,
):

    subject_dir = get_subject_dir(
        subject,
        paths,
    )

    print(
        f"\n{subject}: restoring original smoothed surfaces..."
    )

    for relative_path, existed in state.items():

        destination = (
            subject_dir / relative_path
        )

        # Remove temporary original-T1 version
        destination.unlink(
            missing_ok=True,
        )

        if existed:

            backup_file = (
                backup_dir
                / relative_path
            )

            if not backup_file.is_file():

                raise FileNotFoundError(
                    f"Missing backup file: {backup_file}"
                )

            destination.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            shutil.copy2(
                backup_file,
                destination,
            )

            print(
                f"  Restored: {relative_path}"
            )

    # Verify restoration
    bem_dir = subject_dir / "bem"

    restored_head = (
        bem_dir / f"{subject}-head-dense.fif"
    )

    restored_marker = (
        bem_dir
        / f".head_surface_fwhm_{BASELINE_FWHM_MM:g}mm.done"
    )

    if not (
        restored_head.is_file()
        and restored_marker.is_file()
    ):

        raise RuntimeError(
            f"{subject}: surface restoration verification failed."
        )

    print(
        f"{subject}: smoothed surfaces successfully restored."
    )


# ============================================================
# 6. GENERATE HEAD SURFACE FROM ORIGINAL T1
# ============================================================

def generate_original_t1_surface(subject, paths):

    subject_dir = get_subject_dir(
        subject,
        paths,
    )

    mri_dir = subject_dir / "mri"

    bem_dir = subject_dir / "bem"

    surf_dir = subject_dir / "surf"

    original_t1 = (
        mri_dir / ORIGINAL_MRI
    )

    if not original_t1.is_file():

        raise FileNotFoundError(
            f"{subject}: original T1.mgz not found."
        )

    print(
        f"\n{subject}: generating head surface "
        "from unsmoothed T1.mgz..."
    )

    # --------------------------------------------------------
    # Remove old segmentation and surfaces
    # --------------------------------------------------------

    files_to_remove = [
        mri_dir / "seghead.mgz",

        surf_dir / "lh.seghead",
        surf_dir / "lh.smseghead",

        bem_dir / f"{subject}-head-dense.fif",
        bem_dir / f"{subject}-head-medium.fif",
        bem_dir / f"{subject}-head-sparse.fif",
    ]

    for file in files_to_remove:

        file.unlink(
            missing_ok=True,
        )

    # --------------------------------------------------------
    # Generate dense surface from T1.mgz
    # --------------------------------------------------------

    make_scalp_surfaces(
        subject=subject,

        subjects_dir=SUBJECTS_DIR,

        mri=ORIGINAL_MRI,

        force=True,

        overwrite=True,

        no_decimate=True,

        verbose=True,
    )

    head_dense = (
        bem_dir / f"{subject}-head-dense.fif"
    )

    if not head_dense.is_file():

        raise RuntimeError(
            f"{subject}: original-T1 head surface "
            "was not generated."
        )

    # --------------------------------------------------------
    # Archive original-T1 surface separately
    # --------------------------------------------------------

    archive_dir = (
        EXPERIMENT_DIR
        / subject
        / "original_T1_surface"
    )

    archive_files = [
        Path("mri") / "seghead.mgz",
        Path("surf") / "lh.seghead",
        Path("bem") / f"{subject}-head-dense.fif",
    ]

    for relative_path in archive_files:

        source = (
            subject_dir / relative_path
        )

        if source.is_file():

            destination = (
                archive_dir / relative_path
            )

            destination.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            shutil.copy2(
                source,
                destination,
            )

    print(
        f"{subject}: original-T1 head surface generated."
    )

    return head_dense


# ============================================================
# 7. VALIDATE DIGITIZATION
# ============================================================

def validate_digitization(info, subject):

    dig = info.get("dig") or []

    if not dig:

        raise RuntimeError(
            f"{subject}: no digitization points."
        )

    fiducials = [
        p for p in dig
        if p["kind"] == FIFF.FIFFV_POINT_CARDINAL
    ]

    hpi = [
        p for p in dig
        if p["kind"] == FIFF.FIFFV_POINT_HPI
    ]

    headshape = [
        p for p in dig
        if p["kind"] == FIFF.FIFFV_POINT_EXTRA
    ]

    required_fids = {
        FIFF.FIFFV_POINT_NASION,
        FIFF.FIFFV_POINT_LPA,
        FIFF.FIFFV_POINT_RPA,
    }

    actual_fids = {
        p["ident"] for p in fiducials
    }

    if not required_fids.issubset(actual_fids):

        raise RuntimeError(
            f"{subject}: missing required fiducials."
        )

    if len(headshape) < 50:

        raise RuntimeError(
            f"{subject}: insufficient headshape points."
        )

    print("\nDigitization:")
    print(f"  Fiducials: {len(fiducials)}")
    print(f"  HPI: {len(hpi)}")
    print(f"  Headshape: {len(headshape)}")

    return {
        "n_fiducials": len(fiducials),
        "n_hpi": len(hpi),
        "n_headshape": len(headshape),
    }


# ============================================================
# 8. COREgISTRATION
# ============================================================

def run_original_t1_coreg(subject, info, paths):

    print(
        f"\n{subject}: initializing Coregistration..."
    )

    coreg = Coregistration(
        info=info,
        subject=subject,
        subjects_dir=SUBJECTS_DIR,
        fiducials="estimated",
    )

    # No MRI scaling
    coreg.set_scale_mode(None)

    # --------------------------------------------------------
    # Initial fiducial fitting
    # --------------------------------------------------------

    print("\nInitial fiducial fitting...")

    coreg.fit_fiducials(
        verbose=True,
    )

    # --------------------------------------------------------
    # Initial ICP
    # --------------------------------------------------------

    print("\nInitial ICP...")

    coreg.fit_icp(
        n_iterations=INITIAL_ICP_ITERATIONS,
        nasion_weight=2.0,
        hsp_weight=1.0,
        hpi_weight=1.0,
        verbose=True,
    )

    # --------------------------------------------------------
    # Estimate how many headshape points will be retained
    # --------------------------------------------------------

    prefilter = mne.dig_mri_distances(
        info=info,
        trans=coreg.trans,
        subject=subject,
        subjects_dir=SUBJECTS_DIR,
        dig_kinds="extra",
        exclude_frontal=False,
        verbose=False,
    )

    prefilter_mm = np.asarray(prefilter) * 1000

    n_original = len(prefilter_mm)

    n_used = int(
        np.sum(
            prefilter_mm < OUTLIER_DISTANCE_MM
        )
    )

    n_excluded = n_original - n_used

    print("\nHeadshape pre-filter:")
    print(f"  Original: {n_original}")
    print(f"  Retained: {n_used}")
    print(f"  Excluded: {n_excluded}")

    # --------------------------------------------------------
    # Remove outliers
    # --------------------------------------------------------

    print("\nRemoving outliers...")

    coreg.omit_head_shape_points(
        distance=OUTLIER_DISTANCE_MM / 1000,
    )

    # --------------------------------------------------------
    # Final ICP
    # --------------------------------------------------------

    print("\nFinal ICP...")

    coreg.fit_icp(
        n_iterations=FINAL_ICP_ITERATIONS,
        nasion_weight=10.0,
        hsp_weight=1.0,
        hpi_weight=1.0,
        verbose=True,
    )

    # Verify coordinate frames
    valid_frames = (
        coreg.trans["from"] == FIFF.FIFFV_COORD_HEAD
        and
        coreg.trans["to"] == FIFF.FIFFV_COORD_MRI
    )

    if not valid_frames:

        raise RuntimeError(
            f"{subject}: invalid transformation frames."
        )

    print(
        f"Transformation: "
        f"{coreg.trans.from_str} -> {coreg.trans.to_str}"
    )

    return coreg, n_used, n_excluded


# ============================================================
# 9. METRICS AND QC
# ============================================================

def calculate_metrics(
    subject,
    info,
    coreg,
    n_used,
    n_excluded,
):

    distances_m = mne.dig_mri_distances(
        info=info,
        trans=coreg.trans,
        subject=subject,
        subjects_dir=SUBJECTS_DIR,
        dig_kinds="extra",
        exclude_frontal=False,
        verbose=False,
    )

    distances_mm = np.asarray(distances_m) * 1000

    if (
        len(distances_mm) == 0
        or not np.all(np.isfinite(distances_mm))
    ):

        raise RuntimeError(
            f"{subject}: invalid headshape distances."
        )

    n = len(distances_mm)

    n_over_5 = int(
        np.sum(distances_mm > 5.0)
    )

    n_over_10 = int(
        np.sum(distances_mm > 10.0)
    )

    metrics = {
        "n_headshape_evaluated": int(n),
        "n_headshape_used_for_icp": int(n_used),
        "n_headshape_excluded_from_icp": int(n_excluded),

        "mean_mm": float(np.mean(distances_mm)),
        "median_mm": float(np.median(distances_mm)),
        "sd_mm": float(np.std(distances_mm)),
        "p95_mm": float(np.percentile(distances_mm, 95)),
        "max_mm": float(np.max(distances_mm)),

        "n_over_5mm": n_over_5,
        "n_over_10mm": n_over_10,

        "fraction_over_5mm": float(n_over_5 / n),

        "outlier_indices_over_5mm": (
            np.where(distances_mm > 5.0)[0] + 1
        ).tolist(),
    }

    print("\nORIGINAL T1: HEADSHAPE TO MRI DISTANCES")
    print("-" * 55)

    print(f"Evaluated: {n}")
    print(f"ICP retained: {n_used}")
    print(f"ICP excluded: {n_excluded}")

    print(f"Mean:   {metrics['mean_mm']:.2f} mm")
    print(f"Median: {metrics['median_mm']:.2f} mm")
    print(f"SD:     {metrics['sd_mm']:.2f} mm")
    print(f"P95:    {metrics['p95_mm']:.2f} mm")
    print(f"Max:    {metrics['max_mm']:.2f} mm")

    print(
        f"> 5 mm: {n_over_5} "
        f"({metrics['fraction_over_5mm']:.1%})"
    )

    print(f"> 10 mm: {n_over_10}")

    return metrics, distances_mm


def evaluate_qc(metrics):

    reasons = []
    warnings = []

    if metrics["n_headshape_evaluated"] < 50:

        reasons.append(
            "Insufficient headshape points."
        )

    if metrics["median_mm"] > 3.0:

        reasons.append(
            "Median exceeds 3 mm."
        )

    if metrics["p95_mm"] > 5.0:

        reasons.append(
            "P95 exceeds 5 mm."
        )

    if metrics["fraction_over_5mm"] > 0.05:

        reasons.append(
            "More than 5% of points exceed 5 mm."
        )

    if metrics["max_mm"] > 20.0:

        reasons.append(
            "Maximum distance exceeds 20 mm."
        )

    if metrics["max_mm"] > 10.0:

        warnings.append(
            "At least one point exceeds 10 mm."
        )

    if metrics["n_over_5mm"] > 0:

        warnings.append(
            f"{metrics['n_over_5mm']} points remain above 5 mm."
        )

    return (
        len(reasons) == 0,
        reasons,
        warnings,
    )


# ============================================================
# 10. COMPARE WITH SMOOTHED BASELINE
# ============================================================

def load_smoothed_baseline(subject, paths):

    baseline_file = (
        get_subject_paths(subject)["freesurfer_coreg"]
        / f"{subject}-coreg-qc.json"
    )

    if not baseline_file.is_file():

        return None

    try:

        with baseline_file.open(
            "r",
            encoding="utf-8",
        ) as f:

            return json.load(f)

    except Exception:

        return None


# ============================================================
# 11. SAVE PER-POINT CSV
# ============================================================

def save_point_diagnostics(
    subject,
    info,
    distances_mm,
    output_dir,
):

    hsp = [
        p for p in info["dig"]
        if p["kind"] == FIFF.FIFFV_POINT_EXTRA
    ]

    coords = np.array([
        p["r"] * 1000
        for p in hsp
    ])

    output_file = (
        output_dir
        / f"{subject}_original_T1_point_distances.csv"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "point_index",
            "x_head_mm",
            "y_head_mm",
            "z_head_mm",
            "distance_mm",
            "outlier_over_5mm",
        ])

        for i in range(len(hsp)):

            writer.writerow([
                i + 1,

                round(coords[i, 0], 3),
                round(coords[i, 1], 3),
                round(coords[i, 2], 3),

                round(float(distances_mm[i]), 3),

                bool(distances_mm[i] > 5.0),
            ])

    print(
        f"Point diagnostics saved: {output_file}"
    )


# ============================================================
# 12. PROCESS ONE SUBJECT
# ============================================================

def process_subject(subject):

    record = {
        "subject": subject,
        "status": "ERROR",
        "message": None,

        "mri_used": ORIGINAL_MRI,
        "additional_smoothing_fwhm_mm": 0.0,

        "surface_restored": False,
        "visual_qc": "NOT_PERFORMED",

        "qc_pass": False,
        "qc_reasons": [],
        "qc_warnings": [],
    }

    paths = get_subject_paths(subject)

    subject_dir = get_subject_dir(
        subject,
        paths,
    )

    subject_output = (
        EXPERIMENT_DIR / subject
    )

    subject_output.mkdir(
        parents=True,
        exist_ok=True,
    )

    raw_file = get_raw_file(
        subject,
        paths,
    )

    backup_dir = None
    backup_state = None

    backup_created = False

    try:

        # ----------------------------------------------------
        # Validate input files
        # ----------------------------------------------------

        if not raw_file.is_file():

            raise FileNotFoundError(
                f"Raw not found: {raw_file}"
            )

        if not (
            subject_dir / "surf" / "lh.white"
        ).is_file():

            raise RuntimeError(
                f"{subject}: FreeSurfer anatomy incomplete."
            )

        if not (
            subject_dir / "mri" / ORIGINAL_MRI
        ).is_file():

            raise FileNotFoundError(
                f"{subject}: {ORIGINAL_MRI} not found."
            )

        # ----------------------------------------------------
        # Backup current smoothed surfaces
        # ----------------------------------------------------

        backup_dir, backup_state = (
            backup_smoothed_surfaces(
                subject,
                paths,
            )
        )

        backup_created = True

        record["backup_dir"] = str(backup_dir)

        # ----------------------------------------------------
        # Generate experimental original-T1 surface
        # ----------------------------------------------------

        generate_original_t1_surface(
            subject,
            paths,
        )

        # ----------------------------------------------------
        # Load digitization
        # ----------------------------------------------------

        print(
            f"\n{subject}: loading measurement information..."
        )

        info = read_info(
            raw_file,
            verbose=False,
        )

        dig_summary = validate_digitization(
            info,
            subject,
        )

        record.update(dig_summary)

        # ----------------------------------------------------
        # Automated coregistration
        # ----------------------------------------------------

        coreg, n_used, n_excluded = (
            run_original_t1_coreg(
                subject,
                info,
                paths,
            )
        )

        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        metrics, distances_mm = calculate_metrics(
            subject,
            info,
            coreg,
            n_used,
            n_excluded,
        )

        record.update(metrics)

        # ----------------------------------------------------
        # Transformation metadata
        # ----------------------------------------------------

        record["trans_matrix"] = (
            coreg.trans["trans"].tolist()
        )

        record["trans_from"] = coreg.trans.from_str

        record["trans_to"] = coreg.trans.to_str

        record["scale"] = (
            np.asarray(coreg.scale).tolist()
        )

        # ----------------------------------------------------
        # Numerical QC
        # ----------------------------------------------------

        qc_pass, reasons, warnings = evaluate_qc(
            metrics
        )

        record["qc_pass"] = bool(qc_pass)

        record["qc_reasons"] = reasons

        record["qc_warnings"] = warnings

        print("\n" + "=" * 60)
        print(f"{subject}: ORIGINAL T1 QC")
        print("=" * 60)

        for warning in warnings:

            print(f"[WARNING] {warning}")

        for reason in reasons:

            print(f"[FAIL] {reason}")

        if qc_pass:

            record["status"] = "ORIGINAL_T1_QC_PASS"

        else:

            record["status"] = "ORIGINAL_T1_QC_FAIL"

        # ----------------------------------------------------
        # Load smoothed baseline for comparison
        # ----------------------------------------------------

        baseline = load_smoothed_baseline(
            subject,
            paths,
        )

        if baseline is not None:

            record["smoothed_baseline"] = {
                key: baseline.get(key)
                for key in (
                    "mean_mm",
                    "median_mm",
                    "sd_mm",
                    "p95_mm",
                    "max_mm",
                    "n_over_5mm",
                    "fraction_over_5mm",
                    "n_headshape_used_for_icp",
                )
            }

        # ----------------------------------------------------
        # Save original-T1 experiment results
        # ----------------------------------------------------

        save_point_diagnostics(
            subject,
            info,
            distances_mm,
            subject_output,
        )

        experiment_report = (
            subject_output
            / f"{subject}_original_T1_QC.json"
        )

        with experiment_report.open(
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                record,
                f,
                indent=4,
                ensure_ascii=False,
            )

        print(
            f"\n{subject}: original-T1 experiment finished."
        )

        print(
            f"Status: {record['status']}"
        )

    except Exception as e:

        print(
            f"\n[ERROR] {subject}: {e}"
        )

        traceback.print_exc()

        record["status"] = "ERROR"
        record["message"] = str(e)

    finally:

        # ----------------------------------------------------
        # ALWAYS RESTORE SMOOTHED SURFACES
        # ----------------------------------------------------

        if backup_created:

            try:

                restore_smoothed_surfaces(
                    subject,
                    paths,
                    backup_dir,
                    backup_state,
                )

                record["surface_restored"] = True

            except Exception as restore_error:

                record["surface_restored"] = False

                record["restore_error"] = str(
                    restore_error
                )

                record["status"] = "RESTORE_ERROR"

                print(
                    f"\n[CRITICAL] {subject}: "
                    "failed to restore smoothed surfaces!"
                )

                traceback.print_exc()

        # ----------------------------------------------------
        # Save final report after restoration
        # ----------------------------------------------------

        report_file = (
            subject_output
            / f"{subject}_original_T1_QC.json"
        )

        try:

            with report_file.open(
                "w",
                encoding="utf-8",
            ) as f:

                json.dump(
                    record,
                    f,
                    indent=4,
                    ensure_ascii=False,
                )

        except Exception as e:

            print(
                f"[WARNING] Could not save report: {e}"
            )

    return record


# ============================================================
# 13. SUMMARY CSV
# ============================================================

def save_summary(results):

    fields = [
        "subject",
        "status",
        "surface_restored",

        "mean_mm",
        "median_mm",
        "sd_mm",
        "p95_mm",
        "max_mm",

        "n_headshape_evaluated",
        "n_headshape_used_for_icp",
        "n_headshape_excluded_from_icp",

        "n_over_5mm",
        "fraction_over_5mm",

        "baseline_median_mm",
        "baseline_p95_mm",
        "baseline_n_over_5mm",

        "qc_pass",
        "qc_reasons",
        "message",
    ]

    with SUMMARY_CSV.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="ignore",
        )

        writer.writeheader()

        for record in results:

            baseline = record.get(
                "smoothed_baseline"
            ) or {}

            row = record.copy()

            row["baseline_median_mm"] = (
                baseline.get("median_mm")
            )

            row["baseline_p95_mm"] = (
                baseline.get("p95_mm")
            )

            row["baseline_n_over_5mm"] = (
                baseline.get("n_over_5mm")
            )

            row["qc_reasons"] = "; ".join(
                record.get("qc_reasons", [])
            )

            writer.writerow(row)


# ============================================================
# 14. MAIN
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 70)
    print("ORIGINAL T1 vs FWHM 3 mm COMPARISON")
    print("=" * 70)

    print(f"Subjects: {SUBJECTS}")

    print(f"Experimental MRI: {ORIGINAL_MRI}")

    print("Additional Gaussian smoothing: NONE")

    print(
        "\nIMPORTANT: the existing smoothed surfaces "
        "will be backed up and restored."
    )

    results = []

    for i, subject in enumerate(
        SUBJECTS,
        start=1,
    ):

        print("\n" + "=" * 70)
        print(
            f"[{i}/{len(SUBJECTS)}] {subject}"
        )
        print("=" * 70)

        record = process_subject(subject)

        results.append(record)

        save_summary(results)

    # ========================================================
    # FINAL COMPARISON
    # ========================================================

    print("\n" + "=" * 70)
    print("FINAL ORIGINAL T1 COMPARISON")
    print("=" * 70)

    for record in results:

        subject = record["subject"]

        baseline = (
            record.get("smoothed_baseline") or {}
        )

        print(f"\n{subject}")

        print(
            f"  Status: {record['status']}"
        )

        if record.get("median_mm") is not None:

            print(
                f"  Original T1 median: "
                f"{record['median_mm']:.2f} mm"
            )

            print(
                f"  Original T1 P95: "
                f"{record['p95_mm']:.2f} mm"
            )

            if baseline.get("median_mm") is not None:

                print(
                    f"  Smoothed T1 median: "
                    f"{baseline['median_mm']:.2f} mm"
                )

                print(
                    f"  Smoothed T1 P95: "
                    f"{baseline['p95_mm']:.2f} mm"
                )

                print(
                    f"  Median difference: "
                    f"{record['median_mm'] - baseline['median_mm']:+.2f} mm"
                )

                print(
                    f"  P95 difference: "
                    f"{record['p95_mm'] - baseline['p95_mm']:+.2f} mm"
                )

        print(
            f"  Smoothed surface restored: "
            f"{record['surface_restored']}"
        )

    print("\n" + "=" * 70)
    print("EXPERIMENT FINISHED")
    print("=" * 70)

    print(
        f"Comparison CSV:\n{SUMMARY_CSV}"
    )

    print(
        f"\nAll experimental outputs:\n{EXPERIMENT_DIR}"
    )

# %%

# ============================================================
# EXPERIMENTAL COREGISTRATION
#
# GROW HAIR + HPI WEIGHT COMPARISON
#
# MNE 1.11
#
# SUBJECTS:
#   CA103
#   CA106
#   CA107
#
# FACTOR 1: GROW HAIR (mm)
#   0, 2, 4, 6
#
# FACTOR 2: HPI WEIGHT
#   1.0 = include HPI points
#   0.0 = exclude HPI points
#
# FIXED PARAMETERS:
#   MRI surface: FWHM 3 mm
#   Scale: None
#   Initial ICP: 6 iterations
#   Final ICP: 20 iterations
#   Outlier threshold: 5 mm
#   EEG weight: 0 (not used in this experiment)
#
# OUTPUT:
#   - Summary CSV
#   - Individual point-distance CSV
#
# IMPORTANT:
#   - No GUI
#   - No MRI modification
#   - No surface modification
#   - No trans.fif saved
# ============================================================


# ============================================================
# 0. ENVIRONMENT
# ============================================================

import os

os.environ["SUBJECTS_DIR"] = (
    "/mnt/data/home/blab/COGITATE/DATA/"
    "COG_MEEG_EXP1_RELEASE_OUTPUT/FreeSurfer"
)

import csv
import traceback

from datetime import datetime
from pathlib import Path

import numpy as np
import mne

from mne.coreg import Coregistration
from mne.io import read_info
from mne.io.constants import FIFF

from blab_meeg.utils.paths import create_output_folders


# ============================================================
# 1. CONFIGURATION
# ============================================================

INROOT = Path(
    "/mnt/data/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE"
)

SUBJECTS_DIR = Path(
    "/mnt/data/home/blab/COGITATE/DATA/"
    "COG_MEEG_EXP1_RELEASE_OUTPUT/FreeSurfer"
)

SUBJECTS = [
    "CA103",
    "CA106",
    "CA107",
]

# Hair compensation values in millimeters
GROW_HAIR_VALUES_MM = [
    0.0,
    2.0,
    4.0,
    6.0,
]

# HPI weights
HPI_WEIGHTS = [
    1.0,
    0.0,
]

# EEG electrode positions are deliberately excluded
# in this experiment to isolate hair and HPI effects.
EEG_WEIGHT = 0.0

# ICP
INITIAL_ICP_ITERATIONS = 6
FINAL_ICP_ITERATIONS = 20

# Headshape outlier threshold
OUTLIER_DISTANCE_MM = 5.0

# ------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------

RUN_ID = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

EXPERIMENT_DIR = (
    SUBJECTS_DIR
    / "coreg"
    / f"grow_hair_hpi_test_{RUN_ID}"
)

EXPERIMENT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

SUMMARY_FILE = (
    EXPERIMENT_DIR
    / "grow_hair_hpi_summary.csv"
)

POINTS_FILE = (
    EXPERIMENT_DIR
    / "grow_hair_hpi_point_distances.csv"
)

os.environ["SUBJECTS_DIR"] = str(SUBJECTS_DIR)


# ============================================================
# 2. VERSION CHECK
# ============================================================

print("=" * 70)
print("GROW HAIR + HPI EXPERIMENT")
print("=" * 70)

print("MNE version:", mne.__version__)

if not mne.__version__.startswith("1.11"):

    raise RuntimeError(
        "This diagnostic uses an internal MNE 1.11 "
        "distance attribute. Check compatibility before running."
    )


# ============================================================
# 3. HELPERS
# ============================================================

def get_paths(subject):

    return create_output_folders(
        subject=subject,
        inroot=INROOT,
    )


def check_existing_surface(subject, paths):

    subject_dir = (
        paths["freesurfer"] / subject
    )

    bem_dir = subject_dir / "bem"

    head_file = (
        bem_dir / f"{subject}-head-dense.fif"
    )

    marker = (
        bem_dir / ".head_surface_fwhm_3mm.done"
    )

    smoothed_t1 = (
        subject_dir
        / "mri"
        / "T1_smoothed_fwhm_3mm.mgz"
    )

    required = [
        head_file,
        marker,
        smoothed_t1,
    ]

    missing = [
        str(f) for f in required
        if not f.is_file()
    ]

    if missing:

        raise FileNotFoundError(
            f"{subject}: expected FWHM 3 mm files missing:\n"
            + "\n".join(missing)
        )

    return head_file


def get_digitization_summary(info):

    dig = info.get("dig") or []

    return {
        "fiducials": sum(
            p["kind"] == FIFF.FIFFV_POINT_CARDINAL
            for p in dig
        ),

        "hpi": sum(
            p["kind"] == FIFF.FIFFV_POINT_HPI
            for p in dig
        ),

        "eeg": sum(
            p["kind"] == FIFF.FIFFV_POINT_EEG
            for p in dig
        ),

        "headshape": sum(
            p["kind"] == FIFF.FIFFV_POINT_EXTRA
            for p in dig
        ),
    }


def get_headshape_coordinates(info):

    hsp = [
        p for p in info["dig"]
        if p["kind"] == FIFF.FIFFV_POINT_EXTRA
    ]

    if not hsp:

        raise RuntimeError(
            "No headshape points found."
        )

    # Coordinates in head frame, millimeters
    return np.array([
        p["r"] * 1000
        for p in hsp
    ])


def get_hsp_distances_mm(coreg):

    """
    Return distances of ALL original headshape points
    to the currently processed MRI surface.

    IMPORTANT:
    Uses the MNE 1.11 internal _orig_hsp_point_distance
    because it respects set_grow_hair().

    The public mne.dig_mri_distances() loads the ordinary
    MRI surface and does not represent this in-memory
    grow-hair modification.
    """

    if not hasattr(
        coreg,
        "_orig_hsp_point_distance",
    ):

        raise RuntimeError(
            "MNE 1.11 internal headshape distance "
            "attribute is unavailable."
        )

    distances = np.asarray(
        coreg._orig_hsp_point_distance
    )

    # meters -> millimeters
    distances_mm = distances * 1000

    if (
        distances_mm.ndim != 1
        or not np.all(np.isfinite(distances_mm))
    ):

        raise RuntimeError(
            "Invalid headshape distances."
        )

    return distances_mm


def calculate_metrics(values, prefix):

    values = np.asarray(values, dtype=float)

    if len(values) == 0:

        return {
            f"{prefix}_n": 0,
            f"{prefix}_mean_mm": np.nan,
            f"{prefix}_median_mm": np.nan,
            f"{prefix}_p95_mm": np.nan,
            f"{prefix}_max_mm": np.nan,
            f"{prefix}_n_over_5mm": 0,
            f"{prefix}_fraction_over_5mm": np.nan,
        }

    n_over_5 = int(
        np.sum(values > 5.0)
    )

    return {
        f"{prefix}_n": int(len(values)),

        f"{prefix}_mean_mm": float(
            np.mean(values)
        ),

        f"{prefix}_median_mm": float(
            np.median(values)
        ),

        f"{prefix}_p95_mm": float(
            np.percentile(values, 95)
        ),

        f"{prefix}_max_mm": float(
            np.max(values)
        ),

        f"{prefix}_n_over_5mm": n_over_5,

        f"{prefix}_fraction_over_5mm": float(
            n_over_5 / len(values)
        ),
    }


# ============================================================
# 4. RUN ONE EXPERIMENTAL CONFIGURATION
# ============================================================

def run_one_configuration(
    subject,
    info,
    coordinates,
    hair_mm,
    hpi_weight,
):

    print("\n" + "-" * 70)

    print(
        f"{subject} | "
        f"grow_hair={hair_mm:.1f} mm | "
        f"hpi_weight={hpi_weight:.1f}"
    )

    print("-" * 70)

    # --------------------------------------------------------
    # Initialize
    # --------------------------------------------------------

    coreg = Coregistration(
        info=info,
        subject=subject,
        subjects_dir=SUBJECTS_DIR,
        fiducials="estimated",
    )

    # Do not scale MRI
    coreg.set_scale_mode(None)

    # --------------------------------------------------------
    # Apply hair compensation BEFORE fitting
    # --------------------------------------------------------

    coreg.set_grow_hair(
        float(hair_mm)
    )

    print(
        f"Hair compensation: {hair_mm:.1f} mm"
    )

    print(
        f"HPI weight: {hpi_weight:.1f}"
    )

    print(
        f"EEG weight: {EEG_WEIGHT:.1f}"
    )

    # --------------------------------------------------------
    # Initial fiducial fitting
    # --------------------------------------------------------

    print("\nInitial fiducial fitting...")

    coreg.fit_fiducials(
        verbose=True,
    )

    # --------------------------------------------------------
    # Initial ICP
    # --------------------------------------------------------

    print("\nInitial ICP...")

    coreg.fit_icp(
        n_iterations=INITIAL_ICP_ITERATIONS,

        nasion_weight=2.0,

        hsp_weight=1.0,

        eeg_weight=EEG_WEIGHT,

        hpi_weight=hpi_weight,

        verbose=True,
    )

    # --------------------------------------------------------
    # Initial headshape distances
    # --------------------------------------------------------

    initial_distances = get_hsp_distances_mm(
        coreg
    )

    if len(initial_distances) != len(coordinates):

        raise RuntimeError(
            "Initial distance count does not match "
            "original headshape count."
        )

    # The MNE omission procedure keeps points <= threshold
    keep_mask = (
        initial_distances <= OUTLIER_DISTANCE_MM
    )

    n_original = len(initial_distances)

    n_used = int(
        np.sum(keep_mask)
    )

    n_excluded = (
        n_original - n_used
    )

    print("\nHeadshape pre-filter:")

    print(f"  Original: {n_original}")

    print(f"  Retained: {n_used}")

    print(f"  Excluded: {n_excluded}")

    # --------------------------------------------------------
    # Remove distant headshape points
    # --------------------------------------------------------

    coreg.omit_head_shape_points(
        distance=OUTLIER_DISTANCE_MM / 1000,
    )

    # --------------------------------------------------------
    # Final ICP
    # --------------------------------------------------------

    print("\nFinal ICP...")

    coreg.fit_icp(
        n_iterations=FINAL_ICP_ITERATIONS,

        nasion_weight=10.0,

        hsp_weight=1.0,

        eeg_weight=EEG_WEIGHT,

        hpi_weight=hpi_weight,

        verbose=True,
    )

    # --------------------------------------------------------
    # Final headshape distances
    # --------------------------------------------------------

    final_distances = get_hsp_distances_mm(
        coreg
    )

    if len(final_distances) != len(coordinates):

        raise RuntimeError(
            "Final distance count does not match "
            "original headshape count."
        )

    # --------------------------------------------------------
    # Approximate posterior / non-posterior regions
    #
    # MNE head coordinates:
    # Y < 0 approximately posterior
    # Y >= 0 approximately anterior
    #
    # This is a broad diagnostic grouping,
    # not an exact representation of the vertices
    # modified by MNE's grow-hair algorithm.
    # --------------------------------------------------------

    posterior_mask = (
        coordinates[:, 1] < 0
    )

    anterior_mask = ~posterior_mask

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    metrics = {}

    metrics.update(
        calculate_metrics(
            final_distances,
            "all",
        )
    )

    metrics.update(
        calculate_metrics(
            final_distances[posterior_mask],
            "posterior",
        )
    )

    metrics.update(
        calculate_metrics(
            final_distances[anterior_mask],
            "anterior",
        )
    )

    metrics["n_headshape_used_for_icp"] = n_used

    metrics["n_headshape_excluded_initially"] = n_excluded

    metrics["initial_median_mm"] = float(
        np.median(initial_distances)
    )

    metrics["initial_p95_mm"] = float(
        np.percentile(initial_distances, 95)
    )

    metrics["hair_mm"] = float(hair_mm)

    metrics["hpi_weight"] = float(hpi_weight)

    # --------------------------------------------------------
    # Print summary
    # --------------------------------------------------------

    print("\nFINAL DISTANCE SUMMARY")

    print("-" * 55)

    print(
        f"All headshape points: "
        f"median={metrics['all_median_mm']:.2f} mm | "
        f"P95={metrics['all_p95_mm']:.2f} mm | "
        f">5 mm={metrics['all_n_over_5mm']}"
    )

    print(
        f"Posterior (Y < 0): "
        f"median={metrics['posterior_median_mm']:.2f} mm | "
        f"P95={metrics['posterior_p95_mm']:.2f} mm | "
        f">5 mm={metrics['posterior_n_over_5mm']}"
    )

    print(
        f"Anterior (Y >= 0): "
        f"median={metrics['anterior_median_mm']:.2f} mm | "
        f"P95={metrics['anterior_p95_mm']:.2f} mm | "
        f">5 mm={metrics['anterior_n_over_5mm']}"
    )

    # --------------------------------------------------------
    # Point-level diagnostics
    # --------------------------------------------------------

    point_records = []

    for i in range(n_original):

        point_records.append({

            "subject": subject,

            "grow_hair_mm": hair_mm,

            "hpi_weight": hpi_weight,

            "point_index": i + 1,

            "x_head_mm": float(
                coordinates[i, 0]
            ),

            "y_head_mm": float(
                coordinates[i, 1]
            ),

            "z_head_mm": float(
                coordinates[i, 2]
            ),

            "region": (
                "posterior_approx"
                if posterior_mask[i]
                else "anterior_approx"
            ),

            "initial_distance_mm": float(
                initial_distances[i]
            ),

            "final_distance_mm": float(
                final_distances[i]
            ),

            "excluded_before_final_icp": bool(
                not keep_mask[i]
            ),

            "final_outlier_over_5mm": bool(
                final_distances[i] > 5.0
            ),
        })

    return metrics, point_records


# ============================================================
# 5. CSV OUTPUT
# ============================================================

SUMMARY_FIELDS = [
    "subject",
    "status",
    "error",

    "hair_mm",
    "hpi_weight",

    "n_headshape_used_for_icp",
    "n_headshape_excluded_initially",

    "initial_median_mm",
    "initial_p95_mm",

    "all_n",
    "all_mean_mm",
    "all_median_mm",
    "all_p95_mm",
    "all_max_mm",
    "all_n_over_5mm",
    "all_fraction_over_5mm",

    "posterior_n",
    "posterior_median_mm",
    "posterior_p95_mm",
    "posterior_n_over_5mm",

    "anterior_n",
    "anterior_median_mm",
    "anterior_p95_mm",
    "anterior_n_over_5mm",
]

POINT_FIELDS = [
    "subject",
    "grow_hair_mm",
    "hpi_weight",
    "point_index",

    "x_head_mm",
    "y_head_mm",
    "z_head_mm",

    "region",

    "initial_distance_mm",
    "final_distance_mm",

    "excluded_before_final_icp",
    "final_outlier_over_5mm",
]


def save_csv(file, rows, fields):

    with file.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="ignore",
        )

        writer.writeheader()

        writer.writerows(rows)


# ============================================================
# 6. PROCESS ALL CONFIGURATIONS
# ============================================================

summary_rows = []

point_rows = []

baseline_lookup = {}

for subject in SUBJECTS:

    print("\n" + "=" * 70)

    print(
        f"SUBJECT: {subject}"
    )

    print("=" * 70)

    paths = get_paths(subject)

    # --------------------------------------------------------
    # Verify existing FWHM 3 mm surfaces
    # --------------------------------------------------------

    head_file = check_existing_surface(
        subject,
        paths,
    )

    print(
        f"Using existing FWHM 3 mm surface:\n"
        f"{head_file}"
    )

    # --------------------------------------------------------
    # Load raw info
    # --------------------------------------------------------

    raw_file = (
        paths["03_ica"]
        / f"{subject}_03_ica_concat_raw.fif"
    )

    if not raw_file.is_file():

        raise FileNotFoundError(
            f"{subject}: raw file not found: {raw_file}"
        )

    info = read_info(
        raw_file,
        verbose=False,
    )

    dig_summary = get_digitization_summary(
        info
    )

    print("\nDigitization:")

    for name, count in dig_summary.items():

        print(
            f"  {name}: {count}"
        )

    if dig_summary["fiducials"] != 3:

        raise RuntimeError(
            f"{subject}: expected 3 fiducials."
        )

    if dig_summary["headshape"] < 50:

        raise RuntimeError(
            f"{subject}: insufficient headshape points."
        )

    if dig_summary["eeg"] == 0:

        print(
            "\n[INFO] No EEG electrode coordinates "
            "are present in this raw Info."
        )

        print(
            "EEG_WEIGHT=0.0 is used explicitly."
        )

    if dig_summary["hpi"] == 4:

        print(
            "[INFO] Four HPI points are available."
        )

    # --------------------------------------------------------
    # Headshape coordinates
    # --------------------------------------------------------

    coordinates = get_headshape_coordinates(
        info
    )

    # --------------------------------------------------------
    # Configuration sweep
    # --------------------------------------------------------

    for hpi_weight in HPI_WEIGHTS:

        for hair_mm in GROW_HAIR_VALUES_MM:

            try:

                metrics, current_points = (
                    run_one_configuration(
                        subject=subject,
                        info=info,
                        coordinates=coordinates,
                        hair_mm=hair_mm,
                        hpi_weight=hpi_weight,
                    )
                )

                record = {
                    "subject": subject,

                    "status": "OK",

                    "error": None,

                    **metrics,
                }

                summary_rows.append(record)

                point_rows.extend(
                    current_points
                )

                # Save baseline for later comparison
                if hair_mm == 0.0:

                    baseline_lookup[
                        (subject, hpi_weight)
                    ] = metrics

            except Exception as e:

                print(
                    f"\n[ERROR] {subject} | "
                    f"hair={hair_mm} | "
                    f"HPI={hpi_weight}: {e}"
                )

                traceback.print_exc()

                summary_rows.append({

                    "subject": subject,

                    "status": "ERROR",

                    "error": str(e),

                    "hair_mm": hair_mm,

                    "hpi_weight": hpi_weight,
                })

            # Save after each configuration
            save_csv(
                SUMMARY_FILE,
                summary_rows,
                SUMMARY_FIELDS,
            )

            save_csv(
                POINTS_FILE,
                point_rows,
                POINT_FIELDS,
            )


# ============================================================
# 7. COMPARE EACH SETTING WITH GROW_HAIR = 0
# ============================================================

print("\n" + "=" * 70)

print(
    "COMPARISON AGAINST GROW_HAIR = 0"
)

print("=" * 70)

for subject in SUBJECTS:

    for hpi_weight in HPI_WEIGHTS:

        baseline = baseline_lookup.get(
            (subject, hpi_weight)
        )

        if baseline is None:
            continue

        print(
            f"\n{subject} | HPI weight={hpi_weight}"
        )

        print(
            "Hair | Median | P95 | >5mm | "
            "Delta median | Delta P95"
        )

        print("-" * 75)

        for record in summary_rows:

            if (
                record["subject"] != subject
                or record.get("hpi_weight") != hpi_weight
                or record.get("status") != "OK"
            ):
                continue

            hair = record["hair_mm"]

            delta_median = (
                record["all_median_mm"]
                - baseline["all_median_mm"]
            )

            delta_p95 = (
                record["all_p95_mm"]
                - baseline["all_p95_mm"]
            )

            print(
                f"{hair:4.1f} | "
                f"{record['all_median_mm']:6.2f} | "
                f"{record['all_p95_mm']:5.2f} | "
                f"{record['all_n_over_5mm']:4d} | "
                f"{delta_median:+12.2f} | "
                f"{delta_p95:+9.2f}"
            )


# ============================================================
# 8. FINAL SUMMARY
# ============================================================

successful = [
    r for r in summary_rows
    if r.get("status") == "OK"
]

failed = [
    r for r in summary_rows
    if r.get("status") == "ERROR"
]

print("\n" + "=" * 70)

print(
    "GROW HAIR + HPI EXPERIMENT FINISHED"
)

print("=" * 70)

print(
    f"Successful configurations: {len(successful)}"
)

print(
    f"Failed configurations: {len(failed)}"
)

print(
    f"\nSummary CSV:\n{SUMMARY_FILE}"
)

print(
    f"\nPoint-level CSV:\n{POINTS_FILE}"
)

print(
    f"\nExperiment directory:\n{EXPERIMENT_DIR}"
)

print("\nNo trans.fif files were saved.")

print("No FreeSurfer surfaces were modified.")

print("=" * 70)

# %%

# ============================================================
# EXPERIMENT: EEG DIGITIZATION vs MEG-MRI COREGISTRATION
#
# PURPOSE
#
# Investigate whether the presence of EEG digitization is
# associated with poorer MEG-MRI coregistration.
#
# TEST A:
#   Original info (including EEG digitization)
#   vs
#   Info with EEG digitization points removed.
#
#   This is a technical ablation test.
#
# TEST B:
#   Compare coregistration quality between subjects with
#   and without EEG digitization.
#
# TEST C:
#   Characterize digitization differences across subjects.
#
# IMPORTANT:
#   EEG points are not directly used by the ICP algorithm.
#   This experiment also investigates possible differences
#   in the EXTRA headshape point distribution.
#
# SAFETY:
#   - Uses existing FWHM 3 mm head surfaces.
#   - Never modifies FreeSurfer surfaces.
#   - Never saves or overwrites production trans.fif.
#   - Never modifies original raw files.
#   - Creates experiment-specific outputs only.
# ============================================================


# ============================================================
# 0. IMPORTS
# ============================================================

import os

os.environ["SUBJECTS_DIR"] = (
    "/mnt/data/home/blab/COGITATE/DATA/"
    "COG_MEEG_EXP1_RELEASE_OUTPUT/FreeSurfer"
)

import csv
import json
import traceback

from datetime import datetime
from pathlib import Path

import numpy as np
import mne

from scipy.stats import mannwhitneyu

from mne.coreg import Coregistration
from mne.io import read_info
from mne.io.constants import FIFF

from blab_meeg.utils.paths import create_output_folders


# ============================================================
# 1. CONFIGURATION
# ============================================================

INROOT = Path(
    "/mnt/data/home/blab/COGITATE/DATA/"
    "COG_MEEG_EXP1_RELEASE"
)

SUBJECTS_DIR = Path(
    "/mnt/data/home/blab/COGITATE/DATA/"
    "COG_MEEG_EXP1_RELEASE_OUTPUT/FreeSurfer"
)

os.environ["SUBJECTS_DIR"] = str(SUBJECTS_DIR)


# ------------------------------------------------------------
# SUBJECT SELECTION
# ------------------------------------------------------------

# None = automatically discover all subjects with:
#   - FreeSurfer anatomy
#   - Existing FWHM 3 mm head surface
#   - Available ICA concatenated raw file
#
# Alternatively:
SUBJECTS = ["CA103", "CA106", "CA107"]

#SUBJECTS = None


# ------------------------------------------------------------
# EXPECTED SURFACE
# ------------------------------------------------------------

EXPECTED_FWHM_MM = 3.0


# ------------------------------------------------------------
# ICP PARAMETERS
# ------------------------------------------------------------

INITIAL_ICP_ITERATIONS = 6
FINAL_ICP_ITERATIONS = 20

OUTLIER_DISTANCE_MM = 5.0


# ------------------------------------------------------------
# QC THRESHOLDS
# ------------------------------------------------------------

QC_MIN_HEADSHAPE_POINTS = 50

QC_MAX_MEDIAN_MM = 3.0
QC_MAX_P95_MM = 5.0

QC_MAX_FRACTION_OVER_5MM = 0.05

QC_HARD_MAX_POINT_MM = 20.0


# ------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------

RUN_ID = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

EXPERIMENT_DIR = (
    SUBJECTS_DIR
    / "coreg"
    / f"EEG_effect_experiment_{RUN_ID}"
)

EXPERIMENT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

SUMMARY_CSV = (
    EXPERIMENT_DIR
    / "EEG_effect_summary.csv"
)

ABLATION_CSV = (
    EXPERIMENT_DIR
    / "EEG_ablation_summary.csv"
)

DIGITIZATION_CSV = (
    EXPERIMENT_DIR
    / "digitization_summary.csv"
)

GROUP_JSON = (
    EXPERIMENT_DIR
    / "group_comparison.json"
)


# ============================================================
# 2. PATH HELPERS
# ============================================================

def get_subject_paths(subject):

    return create_output_folders(
        subject=subject,
        inroot=INROOT,
    )


def get_subject_dir(subject, paths):

    return paths["freesurfer"] / subject


def get_raw_file(subject, paths):

    return (
        paths["03_ica"]
        / f"{subject}_03_ica_concat_raw.fif"
    )


def get_surface_marker(subject, subject_dir):

    return (
        subject_dir
        / "bem"
        / f".head_surface_fwhm_{EXPECTED_FWHM_MM:g}mm.done"
    )


def get_head_surface(subject, subject_dir):

    return (
        subject_dir
        / "bem"
        / f"{subject}-head-dense.fif"
    )


# ============================================================
# 3. DISCOVER SUBJECTS
# ============================================================

def discover_subjects():

    if SUBJECTS is not None:

        return list(SUBJECTS)

    discovered = []

    for subject_dir in sorted(
        SUBJECTS_DIR.iterdir()
    ):

        if not subject_dir.is_dir():

            continue

        subject = subject_dir.name

        if not subject.startswith("CA"):

            continue

        discovered.append(subject)

    return discovered


# ============================================================
# 4. VALIDATE EXISTING SURFACES AND RAW FILES
# ============================================================

def validate_subject_files(subject, paths):

    subject_dir = get_subject_dir(
        subject,
        paths,
    )

    raw_file = get_raw_file(
        subject,
        paths,
    )

    head_surface = get_head_surface(
        subject,
        subject_dir,
    )

    marker = get_surface_marker(
        subject,
        subject_dir,
    )

    if not raw_file.is_file():

        raise FileNotFoundError(
            f"Missing raw file: {raw_file}"
        )

    if not head_surface.is_file():

        raise FileNotFoundError(
            f"Missing head surface: {head_surface}"
        )

    if not marker.is_file():

        raise RuntimeError(
            f"Missing FWHM {EXPECTED_FWHM_MM} mm marker. "
            "Surface provenance cannot be verified."
        )

    if not (
        subject_dir / "surf" / "lh.white"
    ).is_file():

        raise RuntimeError(
            f"{subject}: incomplete FreeSurfer anatomy."
        )

    return subject_dir, raw_file, head_surface


# ============================================================
# 5. DIGITIZATION CLASSIFICATION
# ============================================================

def classify_digitization(info, subject):

    dig = info.get("dig") or []

    if not dig:

        raise RuntimeError(
            f"{subject}: no digitization information."
        )

    fids = [
        p for p in dig
        if p["kind"] == FIFF.FIFFV_POINT_CARDINAL
    ]

    hpi = [
        p for p in dig
        if p["kind"] == FIFF.FIFFV_POINT_HPI
    ]

    headshape = [
        p for p in dig
        if p["kind"] == FIFF.FIFFV_POINT_EXTRA
    ]

    eeg = [
        p for p in dig
        if p["kind"] == FIFF.FIFFV_POINT_EEG
    ]

    required_fids = {
        FIFF.FIFFV_POINT_NASION,
        FIFF.FIFFV_POINT_LPA,
        FIFF.FIFFV_POINT_RPA,
    }

    actual_fids = {
        p["ident"] for p in fids
    }

    if not required_fids.issubset(actual_fids):

        raise RuntimeError(
            f"{subject}: missing required fiducials."
        )

    if len(headshape) < QC_MIN_HEADSHAPE_POINTS:

        raise RuntimeError(
            f"{subject}: insufficient EXTRA points."
        )

    # Count actual EEG channels separately.
    n_eeg_channels = sum(
        ch["kind"] == FIFF.FIFFV_EEG_CH
        for ch in info["chs"]
    )

    result = {

        "n_fiducials": len(fids),

        "n_hpi": len(hpi),

        "n_headshape": len(headshape),

        "n_eeg_dig": len(eeg),

        "n_eeg_channels": int(n_eeg_channels),

        "has_eeg_digitization": bool(len(eeg) > 0),

        "has_eeg_channels": bool(n_eeg_channels > 0),

        "n_total_dig": len(dig),
    }

    print("\nDIGITIZATION SUMMARY")

    for key, value in result.items():

        print(f"  {key}: {value}")

    return result


# ============================================================
# 6. CREATE EEG-REMOVED INFO
# ============================================================

def remove_eeg_digitization(info):

    info_no_eeg = info.copy()

    original_dig = list(
        info_no_eeg.get("dig") or []
    )

    filtered_dig = [
        p for p in original_dig
        if p["kind"] != FIFF.FIFFV_POINT_EEG
    ]

    with info_no_eeg._unlock():

        info_no_eeg["dig"] = filtered_dig

    return info_no_eeg


# ============================================================
# 7. COREGISTRATION
# ============================================================

def run_coregistration(
    subject,
    info,
):

    coreg = Coregistration(
        info=info,
        subject=subject,
        subjects_dir=SUBJECTS_DIR,
        fiducials="estimated",
    )

    # No MRI scaling.
    coreg.set_scale_mode(None)

    # --------------------------------------------------------
    # Fiducial fitting
    # --------------------------------------------------------

    coreg.fit_fiducials(
        verbose=False,
    )

    # --------------------------------------------------------
    # Initial ICP
    # --------------------------------------------------------

    coreg.fit_icp(
        n_iterations=INITIAL_ICP_ITERATIONS,
        nasion_weight=2.0,
        hsp_weight=1.0,
        hpi_weight=1.0,
        verbose=False,
    )

    # --------------------------------------------------------
    # Estimate retained headshape points
    # --------------------------------------------------------

    prefilter = mne.dig_mri_distances(
        info=info,
        trans=coreg.trans,
        subject=subject,
        subjects_dir=SUBJECTS_DIR,
        dig_kinds="extra",
        exclude_frontal=False,
        verbose=False,
    )

    prefilter_mm = (
        np.asarray(prefilter) * 1000
    )

    n_original = len(prefilter_mm)

    n_used = int(
        np.sum(
            prefilter_mm < OUTLIER_DISTANCE_MM
        )
    )

    n_excluded = (
        n_original - n_used
    )

    # --------------------------------------------------------
    # Outlier removal
    # --------------------------------------------------------

    coreg.omit_head_shape_points(
        distance=OUTLIER_DISTANCE_MM / 1000,
    )

    # --------------------------------------------------------
    # Final ICP
    # --------------------------------------------------------

    coreg.fit_icp(
        n_iterations=FINAL_ICP_ITERATIONS,
        nasion_weight=10.0,
        hsp_weight=1.0,
        hpi_weight=1.0,
        verbose=False,
    )

    valid_frames = (
        coreg.trans["from"] == FIFF.FIFFV_COORD_HEAD
        and
        coreg.trans["to"] == FIFF.FIFFV_COORD_MRI
    )

    if not valid_frames:

        raise RuntimeError(
            f"{subject}: invalid transformation frames."
        )

    return coreg, n_used, n_excluded


# ============================================================
# 8. CALCULATE DISTANCE METRICS
# ============================================================

def calculate_metrics(
    subject,
    info,
    coreg,
    n_used,
    n_excluded,
):

    distances_m = mne.dig_mri_distances(
        info=info,
        trans=coreg.trans,
        subject=subject,
        subjects_dir=SUBJECTS_DIR,
        dig_kinds="extra",
        exclude_frontal=False,
        verbose=False,
    )

    distances_mm = (
        np.asarray(distances_m) * 1000
    )

    if (
        len(distances_mm) == 0
        or not np.all(np.isfinite(distances_mm))
    ):

        raise RuntimeError(
            f"{subject}: invalid headshape distances."
        )

    n = len(distances_mm)

    n_over_5 = int(
        np.sum(distances_mm > 5.0)
    )

    n_over_10 = int(
        np.sum(distances_mm > 10.0)
    )

    metrics = {

        "n_headshape_evaluated": int(n),

        "n_headshape_used_for_icp": int(n_used),

        "n_headshape_excluded_from_icp": int(n_excluded),

        "mean_mm": float(
            np.mean(distances_mm)
        ),

        "median_mm": float(
            np.median(distances_mm)
        ),

        "sd_mm": float(
            np.std(distances_mm)
        ),

        "p95_mm": float(
            np.percentile(distances_mm, 95)
        ),

        "max_mm": float(
            np.max(distances_mm)
        ),

        "n_over_5mm": n_over_5,

        "n_over_10mm": n_over_10,

        "fraction_over_5mm": float(
            n_over_5 / n
        ),

        "fraction_over_10mm": float(
            n_over_10 / n
        ),
    }

    return metrics, distances_mm


# ============================================================
# 9. NUMERICAL QC
# ============================================================

def evaluate_qc(metrics):

    reasons = []

    if (
        metrics["n_headshape_evaluated"]
        < QC_MIN_HEADSHAPE_POINTS
    ):

        reasons.append(
            "Insufficient headshape points."
        )

    if (
        metrics["median_mm"]
        > QC_MAX_MEDIAN_MM
    ):

        reasons.append(
            "Median exceeds 3 mm."
        )

    if (
        metrics["p95_mm"]
        > QC_MAX_P95_MM
    ):

        reasons.append(
            "P95 exceeds 5 mm."
        )

    if (
        metrics["fraction_over_5mm"]
        > QC_MAX_FRACTION_OVER_5MM
    ):

        reasons.append(
            "More than 5% of points exceed 5 mm."
        )

    if (
        metrics["max_mm"]
        > QC_HARD_MAX_POINT_MM
    ):

        reasons.append(
            "Maximum distance exceeds 20 mm."
        )

    return (
        len(reasons) == 0,
        reasons,
    )


# ============================================================
# 10. SAVE POINT DIAGNOSTICS
# ============================================================

def save_point_diagnostics(
    subject,
    info,
    distances_mm,
    output_dir,
):

    hsp = [
        p for p in info["dig"]
        if p["kind"] == FIFF.FIFFV_POINT_EXTRA
    ]

    coords = np.array([
        p["r"] * 1000
        for p in hsp
    ])

    output_file = (
        output_dir
        / f"{subject}_headshape_distances.csv"
    )

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "point_index",
            "x_head_mm",
            "y_head_mm",
            "z_head_mm",
            "distance_mm",
            "outlier_over_5mm",
            "outlier_over_10mm",
        ])

        for i in range(len(hsp)):

            writer.writerow([

                i + 1,

                round(coords[i, 0], 3),

                round(coords[i, 1], 3),

                round(coords[i, 2], 3),

                round(float(distances_mm[i]), 3),

                bool(distances_mm[i] > 5.0),

                bool(distances_mm[i] > 10.0),
            ])


# ============================================================
# 11. TEST A: EEG ABLATION
# ============================================================

def run_eeg_ablation(
    subject,
    info,
    output_dir,
):

    print("\n" + "-" * 60)

    print(
        f"{subject}: TEST A - EEG ABLATION"
    )

    print("-" * 60)

    # --------------------------------------------------------
    # A1: ORIGINAL INFO
    # --------------------------------------------------------

    print("\nA1: Original digitization")

    coreg_full, used_full, excluded_full = (
        run_coregistration(
            subject,
            info,
        )
    )

    metrics_full, distances_full = (
        calculate_metrics(
            subject,
            info,
            coreg_full,
            used_full,
            excluded_full,
        )
    )

    # --------------------------------------------------------
    # A2: REMOVE EEG DIGITIZATION
    # --------------------------------------------------------

    print("\nA2: EEG digitization removed")

    info_no_eeg = remove_eeg_digitization(
        info
    )

    coreg_no_eeg, used_no_eeg, excluded_no_eeg = (
        run_coregistration(
            subject,
            info_no_eeg,
        )
    )

    metrics_no_eeg, distances_no_eeg = (
        calculate_metrics(
            subject,
            info_no_eeg,
            coreg_no_eeg,
            used_no_eeg,
            excluded_no_eeg,
        )
    )

    # --------------------------------------------------------
    # COMPARE TRANSFORMATIONS
    # --------------------------------------------------------

    trans_full = np.asarray(
        coreg_full.trans["trans"]
    )

    trans_no_eeg = np.asarray(
        coreg_no_eeg.trans["trans"]
    )

    max_trans_difference = float(
        np.max(
            np.abs(
                trans_full - trans_no_eeg
            )
        )
    )

    transform_identical = bool(
        np.allclose(
            trans_full,
            trans_no_eeg,
            atol=1e-10,
            rtol=0,
        )
    )

    # --------------------------------------------------------
    # COMPARE DISTANCES
    # --------------------------------------------------------

    max_distance_difference = float(
        np.max(
            np.abs(
                distances_full - distances_no_eeg
            )
        )
    )

    metrics_identical = bool(
        all(
            np.isclose(
                metrics_full[key],
                metrics_no_eeg[key],
                atol=1e-10,
                rtol=0,
            )
            for key in metrics_full
        )
    )

    result = {

        "subject": subject,

        "n_eeg_dig": len([
            p for p in (info.get("dig") or [])
            if p["kind"] == FIFF.FIFFV_POINT_EEG
        ]),

        "transform_identical": transform_identical,

        "metrics_identical": metrics_identical,

        "max_trans_difference": max_trans_difference,

        "max_distance_difference_mm": (
            max_distance_difference
        ),

        "original_median_mm": (
            metrics_full["median_mm"]
        ),

        "without_eeg_median_mm": (
            metrics_no_eeg["median_mm"]
        ),

        "original_p95_mm": (
            metrics_full["p95_mm"]
        ),

        "without_eeg_p95_mm": (
            metrics_no_eeg["p95_mm"]
        ),
    }

    print("\nABLATION RESULTS")

    print(
        f"  EEG digitization points: "
        f"{result['n_eeg_dig']}"
    )

    print(
        f"  Transformation identical: "
        f"{transform_identical}"
    )

    print(
        f"  Metrics identical: "
        f"{metrics_identical}"
    )

    print(
        f"  Maximum transformation difference: "
        f"{max_trans_difference:.12f}"
    )

    print(
        f"  Maximum distance difference: "
        f"{max_distance_difference:.12f} mm"
    )

    if not (
        transform_identical
        and metrics_identical
    ):

        print(
            "[WARNING] Unexpected difference in EEG ablation."
        )

    return result


# ============================================================
# 12. PROCESS ONE SUBJECT
# ============================================================

def process_subject(subject):

    print("\n" + "=" * 70)

    print(f"SUBJECT: {subject}")

    print("=" * 70)

    output_dir = (
        EXPERIMENT_DIR / subject
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    record = {

        "subject": subject,

        "status": "ERROR",

        "has_eeg_digitization": None,

        "has_eeg_channels": None,

        "qc_pass": False,

        "qc_reasons": [],

        "surface_restored": "NOT_APPLICABLE",
    }

    try:

        paths = get_subject_paths(
            subject
        )

        subject_dir, raw_file, head_surface = (
            validate_subject_files(
                subject,
                paths,
            )
        )

        # ----------------------------------------------------
        # Load measurement information
        # ----------------------------------------------------

        info = read_info(
            raw_file,
            verbose=False,
        )

        # ----------------------------------------------------
        # Characterize digitization
        # ----------------------------------------------------

        dig_summary = classify_digitization(
            info,
            subject,
        )

        record.update(
            dig_summary
        )

        # ----------------------------------------------------
        # TEST A: EEG ABLATION
        # ----------------------------------------------------

        ablation = run_eeg_ablation(
            subject,
            info,
            output_dir,
        )

        record["ablation"] = ablation

        # ----------------------------------------------------
        # TEST B: ORIGINAL INFO COREgistration
        # ----------------------------------------------------

        print("\n" + "-" * 60)

        print(
            f"{subject}: TEST B - MAIN COREGISTRATION"
        )

        print("-" * 60)

        coreg, n_used, n_excluded = (
            run_coregistration(
                subject,
                info,
            )
        )

        metrics, distances_mm = (
            calculate_metrics(
                subject,
                info,
                coreg,
                n_used,
                n_excluded,
            )
        )

        record.update(
            metrics
        )

        # ----------------------------------------------------
        # Transformation information
        # ----------------------------------------------------

        record["trans_matrix"] = (
            coreg.trans["trans"].tolist()
        )

        record["trans_from"] = (
            coreg.trans.from_str
        )

        record["trans_to"] = (
            coreg.trans.to_str
        )

        # ----------------------------------------------------
        # QC
        # ----------------------------------------------------

        qc_pass, reasons = evaluate_qc(
            metrics
        )

        record["qc_pass"] = bool(
            qc_pass
        )

        record["qc_reasons"] = reasons

        record["status"] = (
            "QC_PASS"
            if qc_pass
            else "QC_FAIL"
        )

        # ----------------------------------------------------
        # Save point diagnostics
        # ----------------------------------------------------

        save_point_diagnostics(
            subject,
            info,
            distances_mm,
            output_dir,
        )

        # ----------------------------------------------------
        # Save subject report
        # ----------------------------------------------------

        report_file = (
            output_dir
            / f"{subject}_EEG_effect_QC.json"
        )

        with report_file.open(
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                record,
                f,
                indent=4,
                ensure_ascii=False,
            )

        print("\nFINAL SUBJECT RESULTS")

        print(
            f"  EEG digitization: "
            f"{record['n_eeg_dig']}"
        )

        print(
            f"  Headshape median: "
            f"{record['median_mm']:.2f} mm"
        )

        print(
            f"  Headshape P95: "
            f"{record['p95_mm']:.2f} mm"
        )

        print(
            f"  Points > 5 mm: "
            f"{record['fraction_over_5mm']:.1%}"
        )

        print(
            f"  QC: {record['status']}"
        )

    except Exception as e:

        print(
            f"\n[ERROR] {subject}: {e}"
        )

        traceback.print_exc()

        record["status"] = "ERROR"

        record["message"] = str(e)

    return record


# ============================================================
# 13. SAVE SUMMARY CSV
# ============================================================

def save_summary(results):

    fields = [

        "subject",
        "status",

        "has_eeg_digitization",
        "has_eeg_channels",

        "n_eeg_dig",
        "n_eeg_channels",

        "n_fiducials",
        "n_hpi",
        "n_headshape",

        "n_headshape_used_for_icp",
        "n_headshape_excluded_from_icp",

        "mean_mm",
        "median_mm",
        "sd_mm",
        "p95_mm",
        "max_mm",

        "n_over_5mm",
        "fraction_over_5mm",

        "qc_pass",
        "qc_reasons",

        "message",
    ]

    with SUMMARY_CSV.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="ignore",
        )

        writer.writeheader()

        for record in results:

            row = record.copy()

            row["qc_reasons"] = "; ".join(
                record.get("qc_reasons", [])
            )

            writer.writerow(row)


# ============================================================
# 14. SAVE ABLATION CSV
# ============================================================

def save_ablation_summary(results):

    fields = [

        "subject",

        "n_eeg_dig",

        "transform_identical",

        "metrics_identical",

        "max_trans_difference",

        "max_distance_difference_mm",

        "original_median_mm",

        "without_eeg_median_mm",

        "original_p95_mm",

        "without_eeg_p95_mm",
    ]

    with ABLATION_CSV.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="ignore",
        )

        writer.writeheader()

        for record in results:

            ablation = record.get(
                "ablation"
            )

            if ablation is not None:

                writer.writerow(
                    ablation
                )


# ============================================================
# 15. SAVE DIGITIZATION CSV
# ============================================================

def save_digitization_summary(results):

    fields = [

        "subject",

        "status",

        "has_eeg_digitization",

        "has_eeg_channels",

        "n_eeg_dig",

        "n_eeg_channels",

        "n_headshape",

        "n_hpi",

        "n_fiducials",
    ]

    with DIGITIZATION_CSV.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="ignore",
        )

        writer.writeheader()

        for record in results:

            writer.writerow(
                record
            )


# ============================================================
# 16. TEST B: GROUP COMPARISON
# ============================================================

def compare_groups(results):

    valid = [
        r for r in results
        if r["status"] in (
            "QC_PASS",
            "QC_FAIL",
        )
    ]

    eeg_group = [
        r for r in valid
        if r["has_eeg_digitization"]
    ]

    no_eeg_group = [
        r for r in valid
        if not r["has_eeg_digitization"]
    ]

    metrics_to_compare = [

        "median_mm",

        "p95_mm",

        "fraction_over_5mm",

        "mean_mm",

        "max_mm",

    ]

    output = {

        "n_total": len(valid),

        "n_eeg": len(eeg_group),

        "n_no_eeg": len(no_eeg_group),

        "groups": {},

        "comparisons": {},
    }

    print("\n" + "=" * 70)

    print("TEST B: EEG vs NO EEG")

    print("=" * 70)

    print(
        f"\nSubjects with EEG digitization: "
        f"{len(eeg_group)}"
    )

    print(
        f"Subjects without EEG digitization: "
        f"{len(no_eeg_group)}"
    )

    # --------------------------------------------------------
    # Descriptive statistics
    # --------------------------------------------------------

    for group_name, group in [

        ("EEG", eeg_group),

        ("NO_EEG", no_eeg_group),

    ]:

        output["groups"][group_name] = {

            "n": len(group),

        }

        print(f"\n{group_name}")

        for metric in metrics_to_compare:

            values = np.array([
                r[metric]
                for r in group
                if r.get(metric) is not None
            ], dtype=float)

            if len(values) == 0:

                continue

            stats = {

                "mean": float(
                    np.mean(values)
                ),

                "median": float(
                    np.median(values)
                ),

                "sd": float(
                    np.std(values)
                ),

                "min": float(
                    np.min(values)
                ),

                "max": float(
                    np.max(values)
                ),
            }

            output["groups"][group_name][metric] = (
                stats
            )

            print(
                f"  {metric}: "
                f"mean={stats['mean']:.3f}, "
                f"median={stats['median']:.3f}, "
                f"SD={stats['sd']:.3f}"
            )

    # --------------------------------------------------------
    # Mann-Whitney U
    # --------------------------------------------------------

    print("\nGROUP STATISTICAL COMPARISONS")

    for metric in metrics_to_compare:

        values_eeg = np.array([
            r[metric]
            for r in eeg_group
            if r.get(metric) is not None
        ], dtype=float)

        values_no_eeg = np.array([
            r[metric]
            for r in no_eeg_group
            if r.get(metric) is not None
        ], dtype=float)

        if (
            len(values_eeg) < 2
            or len(values_no_eeg) < 2
        ):

            print(
                f"  {metric}: insufficient group size."
            )

            continue

        test = mannwhitneyu(
            values_eeg,
            values_no_eeg,
            alternative="two-sided",
        )

        difference = float(
            np.median(values_eeg)
            - np.median(values_no_eeg)
        )

        comparison = {

            "n_eeg": len(values_eeg),

            "n_no_eeg": len(values_no_eeg),

            "median_difference_eeg_minus_no_eeg": (
                difference
            ),

            "U": float(test.statistic),

            "p_uncorrected": float(test.pvalue),
        }

        output["comparisons"][metric] = (
            comparison
        )

        print(
            f"\n  {metric}"
        )

        print(
            f"    EEG median: "
            f"{np.median(values_eeg):.3f}"
        )

        print(
            f"    No EEG median: "
            f"{np.median(values_no_eeg):.3f}"
        )

        print(
            f"    Difference: "
            f"{difference:+.3f}"
        )

        print(
            f"    Mann-Whitney p: "
            f"{test.pvalue:.5f}"
        )

    # --------------------------------------------------------
    # QC pass rates
    # --------------------------------------------------------

    output["qc_pass_rate"] = {

        "EEG": (
            float(
                np.mean([
                    r["qc_pass"]
                    for r in eeg_group
                ])
            )
            if eeg_group else None
        ),

        "NO_EEG": (
            float(
                np.mean([
                    r["qc_pass"]
                    for r in no_eeg_group
                ])
            )
            if no_eeg_group else None
        ),
    }

    with GROUP_JSON.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            output,
            f,
            indent=4,
            ensure_ascii=False,
        )

    return output


# ============================================================
# 17. MAIN
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 70)

    print("EEG DIGITIZATION AND COREGISTRATION EXPERIMENT")

    print("=" * 70)

    print(
        f"\nExpected surface: FWHM "
        f"{EXPECTED_FWHM_MM} mm"
    )

    print(
        "\nNo FreeSurfer surfaces or production "
        "transformations will be modified."
    )

    subjects = discover_subjects()

    print(
        f"\nDiscovered subjects: {len(subjects)}"
    )

    results = []

    # --------------------------------------------------------
    # Process subjects
    # --------------------------------------------------------

    for i, subject in enumerate(
        subjects,
        start=1,
    ):

        print("\n" + "=" * 70)

        print(
            f"[{i}/{len(subjects)}] {subject}"
        )

        print("=" * 70)

        record = process_subject(
            subject
        )

        results.append(
            record
        )

        # Incremental output saving.
        save_summary(results)

        save_ablation_summary(results)

        save_digitization_summary(results)

    # --------------------------------------------------------
    # Group comparison
    # --------------------------------------------------------

    group_results = compare_groups(
        results
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    n_pass = sum(
        r["status"] == "QC_PASS"
        for r in results
    )

    n_fail = sum(
        r["status"] == "QC_FAIL"
        for r in results
    )

    n_error = sum(
        r["status"] == "ERROR"
        for r in results
    )

    n_eeg = sum(
        r.get("has_eeg_digitization") is True
        for r in results
    )

    n_no_eeg = sum(
        r.get("has_eeg_digitization") is False
        for r in results
    )

    print("\n" + "=" * 70)

    print("FINAL EXPERIMENT SUMMARY")

    print("=" * 70)

    print(f"\nTotal subjects: {len(results)}")

    print(f"QC PASS: {n_pass}")

    print(f"QC FAIL: {n_fail}")

    print(f"ERROR: {n_error}")

    print(f"\nEEG digitization: {n_eeg}")

    print(f"No EEG digitization: {n_no_eeg}")

    print("\nOUTPUT FILES")

    print(f"\nMain summary:\n{SUMMARY_CSV}")

    print(f"\nEEG ablation:\n{ABLATION_CSV}")

    print(f"\nDigitization:\n{DIGITIZATION_CSV}")

    print(f"\nGroup comparison:\n{GROUP_JSON}")

    print(
        f"\nAll outputs:\n{EXPERIMENT_DIR}"
    )

    print("\n" + "=" * 70)

    print("EXPERIMENT FINISHED")

    print("=" * 70)

# %%
