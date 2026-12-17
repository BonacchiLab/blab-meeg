# ============================================================
# SANITY CHECK FINAL: Verificação de todos os ficheiros
# Verifica ICA, Epochs, Anatomia, Noise, Coreg, Forward e Inverse
# ============================================================
import os
from pathlib import Path
import pandas as pd

# Configuração de paths (ajusta se o teu create_output_folders for diferente)
from blab_meeg.utils.paths import create_output_folders

INROOT = Path("/mnt/data/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE")
OUTPUT_ROOT = Path("/mnt/data/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE_OUTPUT")
BIDS_COREG_ROOT = OUTPUT_ROOT / "coreg"

# A tua lista final de 89 sujeitos
SUBJECTS_READY = [
    "CA103", "CA106", "CA107", "CA109", "CA112", "CA113", "CA114", 
    "CA116", "CA118", "CA121", "CA123", "CA124", "CA125", "CA126", 
    "CA127", "CA128", "CA131", "CA132", "CA133", "CA134", "CA136", 
    "CA138", "CA139", "CA140", "CA142", "CA144", "CA145", "CA146", 
    "CA147", "CA148", "CA150", "CA151", "CA154", "CA158", "CA160", 
    "CA163", "CA166", "CA167", "CA169", "CA170", "CA172", "CA173", 
    "CA174", "CA176",
    "CB001", "CB002", "CB003", "CB006", "CB008", "CB011", "CB012", 
    "CB013", "CB015", "CB016", "CB019", "CB020", "CB022", "CB023", 
    "CB027", "CB028", "CB029", "CB030", "CB035", "CB036", "CB038", 
    "CB039", "CB040", "CB041", "CB042", "CB044", "CB045", "CB049", 
    "CB050", "CB051", "CB056", "CB060", "CB061", "CB063", "CB065", 
    "CB069", "CB071", "CB072", "CB073", "CB074", "CB078", "CB081", 
    "CB084", "CB085", "CB999"
]

def check_files():
    results = []
    
    for subject in SUBJECTS_READY:
        paths = create_output_folders(subject=subject, inroot=INROOT)
        
        # 1. Definição dos caminhos esperados
        files_to_check = {
            "1_ICA": paths["03_ica"] / f"{subject}_03_ica_concat_raw.fif",
            "2_Epochs": paths["phase2_epochs"] / f"{subject}_04_epochs_meg_Phase2_epo.fif",
            "3_FS_Anatomia": paths["freesurfer"] / subject / "surf" / "lh.white",
            "4_NoiseCov": paths["freesurfer"] / subject / "bem" / f"{subject}-noise-cov.fif",
            "5_SourceSpace": paths["freesurfer"] / subject / "bem" / f"{subject}-oct6-src.fif",
            "6_BEM": paths["freesurfer"] / subject / "bem" / f"{subject}-5120-5120-5120-bem-sol.fif",
            "7_TransFif": BIDS_COREG_ROOT / f"sub-{subject}" / "ses-1" / "meg" / f"sub-{subject}_ses-1_trans.fif",
            "8_Forward": paths["freesurfer_forward"] / f"{subject}-fwd.fif",
            "9_Inverse": paths["freesurfer"] / subject / "bem" / f"{subject}-meg-inv.fif"
        }
        
        # 2. Verificar existência
        row = {"Sujeito": subject}
        missing = []
        
        for step, path in files_to_check.items():
            if path.exists():
                row[step] = "✅"
            else:
                row[step] = "❌"
                missing.append(step)
                
        row["Status"] = "OK" if len(missing) == 0 else f"Falta: {', '.join(missing)}"
        results.append(row)
        
    return pd.DataFrame(results)

if __name__ == "__main__":
    print("A verificar ficheiros para 89 sujeitos...\n")
    
    df = check_files()
    
    # --- Resumo Estatístico ---
    n_ok = len(df[df["Status"] == "OK"])
    n_fail = len(df[df["Status"] != "OK"])
    
    print("=" * 80)
    print("RESUMO DO SANITY CHECK")
    print("=" * 80)
    print(f"Total de sujeitos verificados: {len(df)}")
    print(f"Sujeitos 100% Prontos        : {n_ok}")
    print(f"Sujeitos com falhas          : {n_fail}")
    print("-" * 80)
    
    # Contagem de falhas por categoria (ex: quantos não têm Inverse?)
    for col in df.columns[1:-1]:
        n_faltam = len(df[df[col] == "❌"])
        if n_faltam > 0:
            print(f"⚠️  Faltam {col:<15}: em {n_faltam} sujeitos")
            
    print("\n" + "=" * 80)
    print("DETALHES DE FALHAS (Apenas sujeitos com problemas)")
    print("=" * 80)
    
    if n_fail == 0:
        print("🎉 TUDO PERFEITO! Todos os sujeitos têm todos os ficheiros.")
    else:
        df_fail = df[df["Status"] != "OK"]
        # Mostrar apenas a tabela simplificada de quem falhou
        print(df_fail[["Sujeito", "Status"]].to_string(index=False))
        
        # Opção: guardar o CSV para consultares depois
        csv_out = OUTPUT_ROOT / "coreg_validation" / "sanity_check_final.csv"
        df.to_csv(csv_out, index=False)
        print(f"\nTabela completa guardada em: {csv_out}")