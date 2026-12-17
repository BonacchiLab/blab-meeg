import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import mne
import gc
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from blab_meeg.utils.paths import create_output_folders


def preprocess_rnoise(
    subject,
    inroot,
    out_paths,
    l_freq=1.0,
    h_freq=35.0,
    overwrite=False,
):
    bem_folder = out_paths["freesurfer"] / subject / "bem"
    bem_folder.mkdir(parents=True, exist_ok=True)
    cov_file = bem_folder / f"{subject}-noise-cov.fif"

    if cov_file.exists() and not overwrite:
        print(f"{subject}: noise-cov já existe → skip.")
        return mne.read_cov(cov_file)

    # --- Carregar o raw da tarefa (concat) ---
    concat_file = out_paths["03_ica"] / f"{subject}_03_ica_concat_raw.fif"
    if not concat_file.exists():
        raise FileNotFoundError(concat_file)

    raw_task = mne.io.read_raw_fif(concat_file, preload=False)
    destination = raw_task.info["dev_head_t"]
    final_bads  = list(raw_task.info["bads"])
    print(f"{subject}: bads = {final_bads}")

    # --- Caminhos ---
    noise_file = (
        inroot / subject / f"{subject}_RNoise_MEEG"
        / f"{subject}_MEEG_1_Rnoise.fif"
    )
    cal_file = (
        inroot / subject / "metadata" / "calibration_crosstalk_coreg"
        / f"{subject}_ses-1_acq-calibration_meg.dat"
    )
    ct_file = (
        inroot / subject / "metadata" / "calibration_crosstalk_coreg"
        / f"{subject}_ses-1_acq-crosstalk_meg.fif"
    )

    # --- Carregar empty room (suprimindo warning do nome) ---
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        raw_noise = mne.io.read_raw_fif(
            noise_file, preload=True, allow_maxshield=True,
        )

    raw_noise.fix_mag_coil_types()

    # >>> FIX: o empty room do COGITATE tem canais EEG;
    # a maxwell_filter_prepare_emptyroom falha com montagem vazia.
    # Como só precisamos de MEG para a noise_cov, descartamos o resto.
    raw_noise.pick("meg", exclude=())   # ou raw_noise.pick_types(meg=True, exclude=[])

    # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
    # SOLUÇÃO: preparar o empty room com a informação da tarefa
    # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
    # Esta função injeta o dev_head_t e o montage (dig) da tarefa
    # no empty room, resolvendo o erro "Cannot fit headshape".
    raw_noise = mne.preprocessing.maxwell_filter_prepare_emptyroom(
        raw_er=raw_noise,
        raw=raw_task,
        bads="from_raw",      # copia os bads da tarefa
        annotations="from_raw",
        emit_warning=False,
    )

    # --- Maxwell filter (agora com dig e dev_head_t consistentes) ---
    raw_noise_sss = mne.preprocessing.maxwell_filter(
        raw_noise,
        calibration=cal_file,
        cross_talk=ct_file,
        origin="auto",
        st_duration=None,
        destination=destination,
        coord_frame="head",
        verbose=True,
    )
    del raw_noise

    # --- Filtro igual aos epochs ---
    raw_noise_sss.filter(l_freq=l_freq, h_freq=h_freq, verbose=True)

    # --- Noise covariance (Ledoit-Wolf) ---
    noise_cov = mne.compute_raw_covariance(
        raw_noise_sss,
        method="auto",
        rank="info",
        verbose=True,
    )
    mne.write_cov(cov_file, noise_cov, overwrite=True)
    print(f"{subject}: noise-cov → {cov_file}")

    del raw_noise_sss, raw_task
    gc.collect()
    return noise_cov

# ============================================================
# Batch
# ============================================================
if __name__ == "__main__":

    inroot = Path("/mnt/data/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE")
    outroot = Path("/mnt/data/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE_OUTPUT")
    
    SUBJECTS = [
        "CA103", "CA106", "CA107", "CA109", "CA112", "CA113",
        "CA114", "CA116", "CA118", "CA121", "CA123", "CA124", "CA125",
        "CA126", "CA127", "CA128", "CA131", "CA132", "CA133", "CA134",
        "CA136", "CA138", "CA139", "CA140", "CA142", "CA144", "CA145",
        "CA146", "CA147", "CA148", "CA150", "CA151", "CA154", "CA158",
        "CA160", "CA163", "CA166", "CA167", "CA169", "CA170", "CA172",
        "CA173", "CA174", "CA176",
        "CB001", "CB002", "CB003", "CB006", "CB011",
        "CB012", "CB013", "CB015", "CB016", "CB019", "CB020", "CB022",
        "CB023", "CB024", "CB027", "CB028", "CB029", "CB030", "CB031",
        "CB035", "CB036", "CB038", "CB039", "CB040", "CB041", "CB042",
        "CB044", "CB045", "CB049", "CB050", "CB051", "CB056", "CB060",
        "CB061", "CB063", "CB065", "CB069", "CB071", "CB072", "CB073",
        "CB074", "CB078", "CB081", "CB084", "CB085", "CB999",
    ]


            
    failed = {}

    for i, subject in enumerate(SUBJECTS, start=1):
        print(f"\n{'='*70}")
        print(f"  [{i}/{len(SUBJECTS)}] {subject} — RNoise")
        print(f"{'='*70}")
        try:
            out_paths = create_output_folders(subject=subject, inroot=inroot)
            preprocess_rnoise(subject, inroot, out_paths)
        except Exception as e:
            print(f"[ERRO] {subject}: {e}")
            failed[subject] = str(e)
        finally:
            plt.close("all")
            gc.collect()

    print("\nFalhados:", list(failed))