# ============================================================
# Script 1 (batch noturno): SÓ anatomia
# DICOM → NIfTI → recon-all → watershed → BEM → source space
# Corre 2 sujeitos em paralelo, sem intervenção.
# ============================================================
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import gc
import subprocess
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import mne
from joblib import Parallel, delayed

from blab_meeg.utils.paths import create_output_folders


# -------------------- CONFIG --------------------
INROOT  = Path("/mnt/data/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE")

N_JOBS_BATCH = 1       # 2 sujeitos em paralelo
RECON_THREADS = 4       # openmp por recon-all

SUBJECTS = [
     "CB024"
]

"""
    SUBJECTS = [
        "CA103", "CA106", "CA107", "CA108", "CA109", "CA112", "CA113",
        "CA114", "CA116", "CA118", "CA121", "CA123", "CA124", "CA125",
        "CA126", "CA127", "CA128", "CA131", "CA132", "CA133", "CA134",
        "CA136", "CA138", "CA139", "CA140", "CA142", "CA144", "CA145",
        "CA146", "CA147", "CA148", "CA150", "CA151", "CA154", "CA158",
        "CA160", "CA163", "CA166", "CA167", "CA169", "CA170", "CA172",
        "CA173", "CA174", "CA176",
        "CB001", "CB002", "CB003", "CB006", "CB008", "CB009", "CB011",
        "CB012", "CB013", "CB015", "CB016", "CB019", "CB020", "CB022",
        "CB023", "CB024", "CB027", "CB028", "CB029", "CB030",
        "CB035", "CB036", "CB038", "CB039", "CB040", "CB041", "CB042",
        "CB044", "CB045", "CB049", "CB050", "CB051", "CB056", "CB060",
        "CB061", "CB063", "CB065", "CB069", "CB071", "CB072", "CB073",
        "CB074", "CB078", "CB081", "CB082", "CB084", "CB085", "CB999",
    ]

SUBJECTS = [
    "CA103", "CA106", "CA107", "CA109", "CA112", "CA113",
    "CA114", "CA116", "CA118", "CA121", "CA123", "CA124", "CA125",
    "CA126", "CA127", "CA128", "CA131", "CA132", "CA133", "CA134",
    "CA136", "CA138", "CA139", "CA140", "CA142", "CA144", "CA145",
    "CA146", "CA147", "CA148", "CA150", "CA151", "CA154", "CA158",
    "CA160", "CA163", "CA166", "CA167", "CA169", "CA170", "CA172",
    "CA173", "CA174", "CA176",
    "CB001", "CB002", "CB003", "CB006", "CB008", "CB011",
    "CB012", "CB013", "CB015", "CB016", "CB019", "CB020", "CB022",
    "CB023", "CB027", "CB028", "CB029", "CB030",
    "CB035", "CB036", "CB038", "CB039", "CB040", "CB041", "CB042",
    "CB044", "CB045", "CB049", "CB050", "CB051", "CB056", "CB060",
    "CB061", "CB063", "CB065", "CB069", "CB071", "CB072", "CB073",
    "CB074", "CB078", "CB081", "CB084", "CB085", "CB999",
]
"""

# -------------------- FUNÇÕES --------------------

def convert_dicom_to_nifti(subject, paths):
    nifti_folder = paths["freesurfer_input"]
    nifti_folder.mkdir(parents=True, exist_ok=True)
    final_file = nifti_folder / f"{subject}.nii.gz"

    if final_file.exists():
        return final_file

    dicom_folder = INROOT / subject / f"{subject}__MR"
    before = set(nifti_folder.glob("*.nii.gz"))

    import dicom2nifti
    dicom2nifti.convert_directory(
        str(dicom_folder), str(nifti_folder),
        compression=True, reorient=True,
    )
    created = list(set(nifti_folder.glob("*.nii.gz")) - before)
    if len(created) != 1:
        raise RuntimeError(f"{subject}: {len(created)} NIfTIs (esperado 1).")

    shutil.move(str(created[0]), str(final_file))
    return final_file


def run_recon_all(subject, nifti_file, paths, n_threads=4):
    """FIX: deteta orig.mgz e retoma sem -i."""
    env = os.environ.copy()
    env["SUBJECTS_DIR"] = str(paths["freesurfer"])

    subject_dir = paths["freesurfer"] / subject
    lh_white = subject_dir / "surf" / "lh.white"
    orig_mgz = subject_dir / "mri" / "orig.mgz"

    if lh_white.exists():
        print(f"{subject}: recon-all já concluído.")
        return

    if orig_mgz.exists():
        cmd = ["recon-all", "-subject", subject, "-all",
               "-openmp", str(n_threads)]
        print(f"{subject}: a retomar recon-all (sem -i)...")
        subprocess.run(cmd, env=env, check=True)
        return

    if subject_dir.exists():
        raise RuntimeError(
            f"{subject}: dir existe mas mri/orig.mgz em falta. "
            "Apaga o dir e relança."
        )

    cmd = ["recon-all", "-subject", subject,
           "-i", str(nifti_file), "-all",
           "-openmp", str(n_threads)]
    print(f"{subject}: recon-all com -i ({n_threads} threads)...")
    subprocess.run(cmd, env=env, check=True)


def run_watershed_bem(subject, paths):
    env = os.environ.copy()
    env["SUBJECTS_DIR"] = str(paths["freesurfer"])

    bem_folder = paths["freesurfer"] / subject / "bem"
    if (bem_folder / "inner_skull.surf").exists():
        print(f"{subject}: watershed_bem já existe.")
        return

    print(f"{subject}: watershed_bem...")
    subprocess.run(
        ["mne", "watershed_bem", "--subject", subject, "--overwrite"],
        env=env, check=True,
    )


def run_source_and_bem(subject, paths):
    subjects_dir = paths["freesurfer"]
    bem_folder = subjects_dir / subject / "bem"
    bem_folder.mkdir(parents=True, exist_ok=True)

    src_file = bem_folder / f"{subject}-oct6-src.fif"
    if src_file.exists():
        print(f"{subject}: source space já existe.")
    else:
        print(f"{subject}: source space (oct6)...")
        src = mne.setup_source_space(
            subject=subject, spacing="oct6",
            subjects_dir=subjects_dir, add_dist=False, n_jobs=1,
        )
        mne.write_source_spaces(src_file, src, overwrite=True)
        del src

    bem_sol_file = bem_folder / f"{subject}-5120-5120-5120-bem-sol.fif"
    if bem_sol_file.exists():
        print(f"{subject}: BEM solution já existe.")
        return

    print(f"{subject}: BEM model + solution...")
    bem_model = mne.make_bem_model(
        subject=subject, ico=4, conductivity=(0.3,),
        subjects_dir=subjects_dir,
    )
    bem_model_file = bem_folder / f"{subject}-5120-5120-5120-bem.fif"
    mne.write_bem_surfaces(bem_model_file, bem_model, overwrite=True)

    bem = mne.make_bem_solution(bem_model)
    mne.write_bem_solution(bem_sol_file, bem, overwrite=True)
    del bem, bem_model


def process_one_anatomy(subject):
    try:
        paths = create_output_folders(subject=subject, inroot=INROOT)
        nifti = convert_dicom_to_nifti(subject, paths)
        run_recon_all(subject, nifti, paths, n_threads=RECON_THREADS)
        run_watershed_bem(subject, paths)
        run_source_and_bem(subject, paths)
        return subject, "OK", None
    except Exception as e:
        return subject, "ERRO", str(e)
    finally:
        gc.collect()


# -------------------- MAIN --------------------
if __name__ == "__main__":
    print(f"Batch noturno: {len(SUBJECTS)} sujeitos, "
          f"{N_JOBS_BATCH} em paralelo, {RECON_THREADS} threads cada.\n")

    results = Parallel(n_jobs=N_JOBS_BATCH, verbose=10)(
        delayed(process_one_anatomy)(s) for s in SUBJECTS
    )

    print("\n" + "=" * 70)
    print("RESUMO ANATOMIA")
    print("=" * 70)
    ok = [r for r in results if r[1] == "OK"]
    err = [r for r in results if r[1] == "ERRO"]
    print(f"  OK     : {len(ok)}")
    print(f"  Erros  : {len(err)}")
    for s, _, e in err:
        print(f"    - {s}: {e}")