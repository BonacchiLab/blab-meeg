# ============================================================
# ENVIRONMENT: QT / PYVISTA
# ============================================================

import os

# Select the Qt binding actually installed in the environment.
# Must be set before importing MNE or QtPy.
os.environ["QT_API"] = "pyside6"

# Use X11 backend (useful on Linux/Wayland setups).
os.environ["QT_QPA_PLATFORM"] = "xcb"

import sys
import traceback
from pathlib import Path

import numpy as np
import mne

from qtpy import API_NAME
from qtpy.QtWidgets import QApplication

from blab_meeg.utils.paths import create_output_folders

# --- CONFIG ---
INROOT = Path("/mnt/data/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE")
OUTPUT_ROOT = Path("/mnt/data/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE_OUTPUT")
GROUP_DIR = OUTPUT_ROOT / "group_stcs"

VIEW_MODE = "group"       # "single" ou "group"
SINGLE_SUBJECT = "CA118"  # Usado se VIEW_MODE = "single"

CATEGORY = "faces"     
DURATION = "dur_500ms" 
RELEVANCE = "relevant"         # "target", "relevant", "irrelevant" ou "all"

SURFACE = "inflated"
HEMI = "both"
TIME_VIEWER = True


# ------------------------------------------------------------

def load_single_stc(subject, cat, dur, rel, subjects_dir):
    stc_dir = subjects_dir / subject / "stcs_mean"
    if rel == "all":
        pattern = f"{subject}_stc_{cat}_{dur}_*.h5"
    else:
        pattern = f"{subject}_stc_{cat}_{dur}_{rel}.h5"

    files = sorted(stc_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(f"Sem ficheiros para {subject} ({pattern})")

    stcs = [mne.read_source_estimate(f) for f in files]
    if len(stcs) == 1:
        return stcs[0]
    
    mean_stc = stcs[0].copy()
    mean_stc.data = np.mean([s.data for s in stcs], axis=0)
    return mean_stc

def load_group_stc(cat, dur, rel):
    """Carrega as médias de grupo pré-calculadas. Combina relevâncias se pedido."""
    if rel == "all":
        pattern = f"GROUP_stc_{cat}_{dur}_*.h5"
    else:
        pattern = f"GROUP_stc_{cat}_{dur}_{rel}.h5"
        
    files = sorted(GROUP_DIR.glob(pattern))
    if not files:
        raise FileNotFoundError(
            f"Nenhuma média de grupo encontrada para {pattern}.\n"
            "Correste o script 'generate_group_stcs.py' primeiro?"
        )
        
    stcs = [mne.read_source_estimate(f) for f in files]
    if len(stcs) == 1:
        return stcs[0]
        
    mean_stc = stcs[0].copy()
    mean_stc.data = np.mean([s.data for s in stcs], axis=0)
    return mean_stc

# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # Initialize Qt application
    # --------------------------------------------------------

    app = QApplication.instance()

    if app is None:
        app = QApplication(sys.argv)

    print("\nQT DIAGNOSTICS")
    print("-" * 60)

    print(f"Qt binding:       {API_NAME}")
    print(f"Qt platform:      {app.platformName()}")
    print(f"DISPLAY:          {os.environ.get('DISPLAY')}")
    print(f"WAYLAND_DISPLAY:  {os.environ.get('WAYLAND_DISPLAY')}")

    screens = app.screens()
    primary_screen = app.primaryScreen()

    print(f"Available screens: {len(screens)}")
    print(f"Primary screen:    {primary_screen}")

    for screen in screens:
        print(
            f"  {screen.name()} | "
            f"{screen.geometry()}"
        )

    if primary_screen is None:
        raise RuntimeError(
            "Qt initialized without a primary screen. "
            "Check the Linux display server / X11 configuration."
        )

    # --------------------------------------------------------
    # Output paths
    # --------------------------------------------------------

    paths = create_output_folders(
        subject="dummy",
        inroot=INROOT,
    )

    subjects_dir = paths["freesurfer"]

    # --------------------------------------------------------
    # Load STC
    # --------------------------------------------------------

    if VIEW_MODE == "single":

        title = (
            f"Subject: {SINGLE_SUBJECT} | "
            f"{CATEGORY} | {DURATION} | {RELEVANCE}"
        )

        print(f"\nA carregar {title}...")

        stc_to_plot = load_single_stc(
            SINGLE_SUBJECT,
            CATEGORY,
            DURATION,
            RELEVANCE,
            subjects_dir,
        )

        plot_subject = SINGLE_SUBJECT

    elif VIEW_MODE == "group":

        title = (
            f"GRAND AVERAGE (88 subjects) | "
            f"{CATEGORY} | {DURATION} | {RELEVANCE}"
        )

        print(f"\nA carregar {title}...")

        stc_to_plot = load_group_stc(
            CATEGORY,
            DURATION,
            RELEVANCE,
        )

        plot_subject = "fsaverage"

    else:
        raise ValueError(
            "VIEW_MODE deve ser 'single' ou 'group'."
        )

    # --------------------------------------------------------
    # Validate STC
    # --------------------------------------------------------

    print("\nSTC INFORMATION")
    print("-" * 60)

    print(f"Subject: {plot_subject}")
    print(f"Shape: {stc_to_plot.data.shape}")
    print(f"Time points: {len(stc_to_plot.times)}")
    print(
        f"Time range: "
        f"{stc_to_plot.times[0]:.3f} - "
        f"{stc_to_plot.times[-1]:.3f} s"
    )

    # --------------------------------------------------------
    # Set visualization backend
    # --------------------------------------------------------

    mne.viz.set_3d_backend("pyvistaqt")

    print("\nA abrir o cérebro...")

    # --------------------------------------------------------
    # Plot
    # --------------------------------------------------------
    brain = stc_to_plot.plot(
        subject=plot_subject,
        subjects_dir=subjects_dir,
        hemi=HEMI,
        surface=SURFACE,
        cortex="low_contrast",
        time_viewer=True,
        show_traces=False,
        clim="auto",
        title=title,
        backend="pyvistaqt",
        brain_kwargs={"theme": "light"},
    )

    print("\nBrain visualization initialized.")

    # Keep Qt event loop alive.
    return app.exec()


if __name__ == "__main__":

    try:
        main()

    except Exception:

        print("\n[ERRO] Full traceback:")
        traceback.print_exc()