# ============================================================
# Pré-calcular as 36 Médias de Grupo (Memory-Safe)
# Usa soma incremental para não esgotar a RAM.
# ============================================================
import os
import gc
import warnings
from pathlib import Path
import numpy as np
import mne
from blab_meeg.utils.paths import create_output_folders

INROOT = Path("/mnt/data/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE")
OUTPUT_ROOT = Path("/mnt/data/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE_OUTPUT")
GROUP_DIR = OUTPUT_ROOT / "group_stcs"
GROUP_DIR.mkdir(parents=True, exist_ok=True)

# A tua lista dos 88 sujeitos
SUBJECTS_LIST = [
    "CA103", "CA106", "CA107", "CA109", "CA112", "CA113", "CA114", 
    "CA116", "CA118", "CA121", "CA123", "CA124", "CA125", "CA126", 
    "CA127", "CA128", "CA131", "CA132", "CA133", "CA134", "CA136", 
    "CA138", "CA139", "CA140", "CA142", "CA144", "CA145", "CA146", 
    "CA147", "CA148", "CA150", "CA151", "CA154", "CA158", "CA160", 
    "CA163", "CA166", "CA167", "CA169", "CA170", "CA172", "CA173", 
    "CA174", "CA176",
    "CB001", "CB002", "CB003", "CB006", "CB011", "CB012", 
    "CB013", "CB015", "CB016", "CB019", "CB020", "CB022", "CB023", 
    "CB027", "CB028", "CB029", "CB030", "CB035", "CB036", "CB038", 
    "CB039", "CB040", "CB041", "CB042", "CB044", "CB045", "CB049", 
    "CB050", "CB051", "CB056", "CB060", "CB061", "CB063", "CB065", 
    "CB069", "CB071", "CB072", "CB073", "CB074", "CB078", "CB081", 
    "CB084", "CB085", "CB999"
]

CATEGORIES = ["faces", "objects", "fonts", "false_fonts"]
DURATIONS  = ["dur_500ms", "dur_1000ms", "dur_1500ms"]
RELEVANCES = ["target", "relevant", "irrelevant"]

def get_subjects_dir():
    paths = create_output_folders(subject="fsaverage", inroot=INROOT)
    return paths["freesurfer"]

def process_condition(cat, dur, rel, subjects_dir):
    out_name = GROUP_DIR / f"GROUP_stc_{cat}_{dur}_{rel}.h5"
    if out_name.exists():
        print(f"Já existe: {out_name.name} (saltar)")
        return

    print(f"\nA calcular: {cat} | {dur} | {rel}...")
    
    sum_data = None
    template_stc = None
    n_subjects = 0
    
    for i, sub in enumerate(SUBJECTS_LIST, start=1):
        paths = create_output_folders(subject=sub, inroot=INROOT)
        fname = paths["freesurfer"] / sub / "stcs_mean" / f"{sub}_stc_{cat}_{dur}_{rel}.h5"
        
        if not fname.exists():
            continue
            
        try:
            stc = mne.read_source_estimate(fname)
            
            # Ignorar os warnings de suavização para não encher o terminal
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                morph = mne.compute_source_morph(
                    stc, subject_from=sub, subject_to="fsaverage",
                    subjects_dir=subjects_dir, smooth=5, verbose=False
                )
            
            stc_fs = morph.apply(stc)
            
            # SOMA INCREMENTAL: Se for o primeiro, cria a matriz. Se não, soma.
            if sum_data is None:
                sum_data = stc_fs.data.copy()
                template_stc = stc_fs.copy() # Guarda um "molde" para os metadados (tempos, vértices)
            else:
                sum_data += stc_fs.data
                
            n_subjects += 1
            
            # Limpar a memória RAM IMEDIATAMENTE após cada sujeito
            del stc, morph, stc_fs
            gc.collect()
            
            if i % 10 == 0:
                print(f"  Progresso: {n_subjects} sujeitos somados...")
                
        except Exception as e:
            print(f"  [AVISO] Falha no sujeito {sub}: {e}")

    # No fim, divide a soma total pelo número de sujeitos
    if sum_data is not None and n_subjects > 0:
        template_stc.data = sum_data / n_subjects
        template_stc.save(out_name, ftype="h5", overwrite=True)
        print(f"  ✅ Guardado: {out_name.name} (Média de {n_subjects} sujeitos)")
    else:
        print(f"  ❌ Nenhum sujeito válido para esta condição.")

if __name__ == "__main__":
    subjects_dir = get_subjects_dir()
    
    # Loop pelas 36 condições
    for cat in CATEGORIES:
        for dur in DURATIONS:
            for rel in RELEVANCES:
                process_condition(cat, dur, rel, subjects_dir)