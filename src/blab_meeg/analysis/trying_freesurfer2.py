# %%
from pathlib import Path

import mne

from blab_meeg.utils.paths import create_output_folders

# %gui qt
%matplotlib qt

import os
print(os.environ.get("QT_QPA_PLATFORM"))
os.environ["QT_QPA_PLATFORM"] = "xcb"

# import mne
# mne.viz.set_3d_backend("matplotlib")

def explore_single_stc(
    subject,
    epochs_file,
    inverse_file,
    paths,
    epoch_index=0,
    method="dSPM",
):

    subjects_dir = paths["freesurfer"]

    print("Loading epochs...")
    epochs = mne.read_epochs(
        epochs_file,
        preload=True,
    )

    print("Loading inverse operator...")
    inverse = mne.minimum_norm.read_inverse_operator(
        inverse_file
    )

    print(f"\nComputing STC for epoch {epoch_index}")

    stc = mne.minimum_norm.apply_inverse(
        epochs[epoch_index].average(),
        inverse,
        lambda2=1.0 / 9.0,
        method=method,
        pick_ori=None,
    )

    print("\nOpening interactive brain...")

    brain = stc.plot(
        backend='matplotlib',
        subject=subject,
        subjects_dir=subjects_dir,
        hemi="lh",
        surface="inflated",
        cortex="low_contrast",
        views="lat",
        time_viewer=True,
        clim="auto",
    )

    return brain


if __name__ == "__main__":

    subject = "CA118"

    paths = create_output_folders(subject)

    epochs_file = (
        paths["phase2_epochs"]
        / f"{subject}_04_epochs_meg_Phase2_epo.fif"
    )
    
    inverse_file = (
        paths["freesurfer"]
        / subject
        / "bem"
        / f"{subject}-meg-inv.fif"
    )

    brain = explore_single_stc(
        subject,
        epochs_file,
        inverse_file,
        paths,
        epoch_index=0,
        method="dSPM",
    )
# %%
