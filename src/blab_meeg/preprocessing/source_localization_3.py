# ============================================================
# Script 3 (corrigido): forward + inverse
# Procura o trans.fif primeiro no BIDS, depois no local.
# ============================================================
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import gc
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import mne
from mne.minimum_norm import make_inverse_operator
from joblib import Parallel, delayed

from blab_meeg.utils.paths import create_output_folders


# -------------------- CONFIG --------------------
INROOT  = Path("/mnt/data/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE")
OUTPUT_ROOT = Path("/mnt/data/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE_OUTPUT")
BIDS_COREG_ROOT = OUTPUT_ROOT / "coreg"

N_JOBS_BATCH = 2
MNE_JOBS     = 2

# COLAR A LISTA DO GRUPO AQUI
SUBJECTS = [
    # --- Coorte CA ---
    "CA103", "CA106", "CA107", "CA109", "CA112", "CA113", "CA114", 
    "CA116", "CA118", "CA121", "CA123", "CA124", "CA125", "CA126", 
    "CA127", "CA128", "CA131", "CA132", "CA133", "CA134", "CA136", 
    "CA138", "CA139", "CA140", "CA142", "CA144", "CA145", "CA146", 
    "CA147", "CA148", "CA150", "CA151", "CA154", "CA158", "CA160", 
    "CA163", "CA166", "CA167", "CA169", "CA170", "CA172", "CA173", 
    "CA174", "CA176",
    
    # --- Coorte CB ---
    "CB001", "CB002", "CB003", "CB006", "CB011", "CB012", 
    "CB013", "CB015", "CB016", "CB019", "CB020", "CB022", "CB023", 
    "CB027", "CB028", "CB029", "CB030", "CB035", "CB036", "CB038", 
    "CB039", "CB040", "CB041", "CB042", "CB044", "CB045", "CB049", 
    "CB050", "CB051", "CB056", "CB060", "CB061", "CB063", "CB065", 
    "CB069", "CB071", "CB072", "CB073", "CB074", "CB078", "CB081", 
    "CB084", "CB085", "CB999"
]



# -------------------- HELPERS --------------------

def resolve_trans_file(subject, paths):
    """Procura o trans.fif no BIDS; se não encontrar, tenta o local."""
    bids = sorted(BIDS_COREG_ROOT.glob(
        f"sub-{subject}/ses-*/meg/*_trans.fif"
    ))
    if bids:
        return bids[0]
    local = paths["freesurfer_coreg"] / f"{subject}-trans.fif"
    if local.exists():
        return local
    raise FileNotFoundError(f"{subject}: trans.fif não encontrado.")


def make_forward_solution(subject, raw_file, paths):
    subjects_dir = paths["freesurfer"]
    src_file  = subjects_dir / subject / "bem" / f"{subject}-oct6-src.fif"
    bem_file  = subjects_dir / subject / "bem" / f"{subject}-5120-5120-5120-bem-sol.fif"
    trans_file = resolve_trans_file(subject, paths)

    fwd_file = paths["freesurfer_forward"] / f"{subject}-fwd.fif"
    fwd_file.parent.mkdir(parents=True, exist_ok=True)

    if fwd_file.exists():
        print(f"{subject}: forward já existe.")
        return

    for label, p in [("trans", trans_file), ("BEM", bem_file), ("src", src_file)]:
        if not p.exists():
            raise FileNotFoundError(f"{subject}: {label} em falta ({p.name})")

    raw = mne.io.read_raw_fif(raw_file, preload=False)
    fwd = mne.make_forward_solution(
        info=raw.info,
        trans=str(trans_file),
        src=src_file,
        bem=bem_file,
        meg=True, eeg=False,
        mindist=5.0,
        n_jobs=MNE_JOBS,
    )
    mne.write_forward_solution(fwd_file, fwd, overwrite=True)
    del raw, fwd


def make_inverse_operator_fn(subject, raw_file, paths):
    subjects_dir = paths["freesurfer"]
    fwd_file = paths["freesurfer_forward"] / f"{subject}-fwd.fif"
    cov_file = subjects_dir / subject / "bem" / f"{subject}-noise-cov.fif"
    inv_file = subjects_dir / subject / "bem" / f"{subject}-meg-inv.fif"

    if inv_file.exists():
        print(f"{subject}: inverse já existe.")
        return

    if not cov_file.exists():
        raise FileNotFoundError(f"{subject}: noise-cov em falta.")

    raw = mne.io.read_raw_fif(raw_file, preload=False)
    fwd = mne.read_forward_solution(fwd_file)
    noise_cov = mne.read_cov(cov_file)

    inverse = make_inverse_operator(
        info=raw.info,
        forward=fwd,
        noise_cov=noise_cov,
        loose=0.2,
        depth=0.8,
        verbose=True,
    )
    mne.minimum_norm.write_inverse_operator(inv_file, inverse, overwrite=True)
    del raw, fwd, noise_cov, inverse


def process_one(subject):
    try:
        paths = create_output_folders(subject=subject, inroot=INROOT)
        raw_file = paths["03_ica"] / f"{subject}_03_ica_concat_raw.fif"
        if not raw_file.exists():
            raise FileNotFoundError(f"ICA concat em falta: {raw_file.name}")
        make_forward_solution(subject, raw_file, paths)
        make_inverse_operator_fn(subject, raw_file, paths)
        return subject, "OK", None
    except Exception as e:
        return subject, "ERRO", str(e)
    finally:
        gc.collect()


# -------------------- MAIN --------------------
if __name__ == "__main__":
    print(f"A processar forward+inverse de {len(SUBJECTS)} sujeitos, "
          f"{N_JOBS_BATCH} em paralelo.\n")

    results = Parallel(n_jobs=N_JOBS_BATCH, verbose=10)(
        delayed(process_one)(s) for s in SUBJECTS
    )

    print("\n" + "=" * 70)
    print("RESUMO FORWARD + INVERSE")
    print("=" * 70)
    ok  = [r for r in results if r[1] == "OK"]
    err = [r for r in results if r[1] == "ERRO"]
    print(f"  OK     : {len(ok)}")
    print(f"  Erros  : {len(err)}")
    for s, _, e in err:
        print(f"    - {s}: {e}")