#%%

from pathlib import Path

import mne
from mne.io.constants import FIFF

from blab_meeg.utils.paths import create_output_folders


# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

INROOT = Path(
    "/mnt/data/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE"
)

subject = "CA103"

# Obter os caminhos do participante
subject_paths = create_output_folders(
    subject=subject,
    inroot=INROOT,
)

raw_file = (
    subject_paths["03_ica"]
    / f"{subject}_03_ica_concat_raw.fif"
)

print("Raw file:", raw_file)

if not raw_file.is_file():
    raise FileNotFoundError(
        f"Não encontrei o ficheiro: {raw_file}"
    )


# ------------------------------------------------------------
# LOAD RAW
# ------------------------------------------------------------

raw = mne.io.read_raw_fif(
    raw_file,
    preload=False,
    verbose=False,
)

dig = raw.info.get("dig") or []


# ------------------------------------------------------------
# CLASSIFY DIGITIZATION POINTS
# ------------------------------------------------------------

fiducials = [
    p for p in dig
    if p["kind"] == FIFF.FIFFV_POINT_CARDINAL
]

hpi_points = [
    p for p in dig
    if p["kind"] == FIFF.FIFFV_POINT_HPI
]

eeg_points = [
    p for p in dig
    if p["kind"] == FIFF.FIFFV_POINT_EEG
]

headshape_points = [
    p for p in dig
    if p["kind"] == FIFF.FIFFV_POINT_EXTRA
]


# ------------------------------------------------------------
# SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("DIGITIZATION SUMMARY")
print("=" * 60)

print(f"Total digitization points: {len(dig)}")
print(f"Fiducials:                {len(fiducials)}")
print(f"HPI points:               {len(hpi_points)}")
print(f"EEG points:               {len(eeg_points)}")
print(f"Headshape points:         {len(headshape_points)}")


# ------------------------------------------------------------
# FIDUCIAL COORDINATES
# ------------------------------------------------------------

fid_names = {
    FIFF.FIFFV_POINT_NASION: "NASION",
    FIFF.FIFFV_POINT_LPA: "LPA",
    FIFF.FIFFV_POINT_RPA: "RPA",
}

print("\nFIDUCIAL COORDINATES (mm)")

for p in fiducials:

    name = fid_names.get(p["ident"], "UNKNOWN")

    coords = p["r"] * 1000

    print(
        f"  {name}: "
        f"X={coords[0]:.2f}, "
        f"Y={coords[1]:.2f}, "
        f"Z={coords[2]:.2f}"
    )


# ------------------------------------------------------------
# HPI COORDINATES
# ------------------------------------------------------------

print("\nHPI COORDINATES (mm)")

for p in hpi_points:

    coords = p["r"] * 1000

    print(
        f"  Coil {p['ident']}: "
        f"X={coords[0]:.2f}, "
        f"Y={coords[1]:.2f}, "
        f"Z={coords[2]:.2f}"
    )


# ------------------------------------------------------------
# HEADSHAPE COORDINATES
# ------------------------------------------------------------

print("\nHEADSHAPE")

print(
    f"  Total points: {len(headshape_points)}"
)

for p in headshape_points[:5]:

    coords = p["r"] * 1000

    print(
        f"  X={coords[0]:.2f}, "
        f"Y={coords[1]:.2f}, "
        f"Z={coords[2]:.2f}"
    )


# ------------------------------------------------------------
# HPI METADATA
# ------------------------------------------------------------

print("\nHPI METADATA")

for key in (
    "hpi_meas",
    "hpi_results",
    "hpi_subsystem",
):

    value = raw.info.get(key)

    if value is None:
        print(f"  {key}: None")

    elif isinstance(value, (list, tuple)):

        print(f"  {key}: {len(value)} entries")

        if value and isinstance(value[0], dict):
            print(
                f"    First entry keys: "
                f"{list(value[0].keys())}"
            )

    else:
        print(f"  {key}: available ({type(value).__name__})")


print("\nDEV_HEAD_T")

print(raw.info.get("dev_head_t"))

print("\n" + "=" * 60)

del raw

# %%
