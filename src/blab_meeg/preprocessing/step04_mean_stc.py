# ============================================================
# Computar e guardar as STCs médias (36 combinações por sujeito)
# Resolução total e precisão original (float64).
# ============================================================
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import gc
from pathlib import Path
import numpy as np
import mne
from joblib import Parallel, delayed

from blab_meeg.utils.paths import create_output_folders

# -------------------- CONFIG --------------------
INROOT = Path("/mnt/data/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE")
N_JOBS_BATCH = 2       # 2 sujeitos em paralelo
LAMBDA2 = 1.0 / 9.0    # Regularização (SNR=3)
METHOD = "dSPM"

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

def process_subject(subject):
    try:
        paths = create_output_folders(subject=subject, inroot=INROOT)
        epochs_file = paths["phase2_epochs"] / f"{subject}_04_epochs_meg_Phase2_epo.fif"
        inverse_file = paths["freesurfer"] / subject / "bem" / f"{subject}-meg-inv.fif"
        
        # Pasta de output
        out_dir = paths["freesurfer"] / subject / "stcs_mean"
        out_dir.mkdir(parents=True, exist_ok=True)

        # Se já fez tudo, salta
        if len(list(out_dir.glob("*.h5"))) >= 30: 
            print(f"{subject}: STCs médias já existem.")
            return subject, "OK", None

        # Carregar epochs e inverse
        epochs = mne.read_epochs(epochs_file, preload=True)
        inverse = mne.minimum_norm.read_inverse_operator(inverse_file)

        # Extrair as categorias reais do metadata
        cats = epochs.metadata["category"].unique()
        durs = epochs.metadata["duration"].unique()
        rels = epochs.metadata["relevance"].unique()

        n_saved = 0
        
        for cat in cats:
            for dur in durs:
                for rel in rels:
                    # Filtrar epochs
                    mask = (
                        (epochs.metadata["category"] == cat) &
                        (epochs.metadata["duration"] == dur) &
                        (epochs.metadata["relevance"] == rel)
                    )
                    ep = epochs[mask]
                    
                    if len(ep) == 0:
                        continue  # Combinação não existe para este sujeito
                    
                    # 1. Fazer a média dos epochs (Evoked)
                    evoked = ep.average()
                    
                    # 2. Aplicar a inverse solution ao Evoked
                    stc = mne.minimum_norm.apply_inverse(
                        evoked, inverse,
                        lambda2=LAMBDA2,
                        method=METHOD,
                        pick_ori=None,
                    )
                    
                    # 3. Guardar em formato HDF5 (.h5) que é comprimido
                    # Sem conversão de tipo, mantém o float64 original do MNE
                    fname = out_dir / f"{subject}_stc_{cat}_{dur}_{rel}.h5"
                    stc.save(fname, ftype="h5", overwrite=True)
                    n_saved += 1
                    
                    del ep, evoked, stc

        return subject, "OK", f"{n_saved} STCs"
        
    except Exception as e:
        return subject, "ERRO", str(e)
    finally:
        gc.collect()

if __name__ == "__main__":
    print(f"A calcular STCs médias para {len(SUBJECTS)} sujeitos...\n")
    
    results = Parallel(n_jobs=N_JOBS_BATCH, verbose=10)(
        delayed(process_subject)(s) for s in SUBJECTS
    )

    print("\n" + "=" * 70)
    print("RESUMO STCs MÉDIAS")
    print("=" * 70)
    ok = [r for r in results if r[1] == "OK"]
    err = [r for r in results if r[1] == "ERRO"]
    print(f"  OK     : {len(ok)}")
    print(f"  Erros  : {len(err)}")
    for s, _, e in err:
        print(f"    - {s}: {e}")