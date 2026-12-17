import mne
import os
import subprocess
from pathlib import Path

# O teu SUBJECTS_DIR
subjects_dir = Path("/mnt/data/COGITATE/DATA/COG_MEEG_EXP1_RELEASE_OUTPUT/FreeSurfer")
os.environ["SUBJECTS_DIR"] = str(subjects_dir)

# 1. Descarregar o atlas base para o fsaverage
print("A descarregar o atlas HCP-MMP...")
mne.datasets.fetch_hcp_mmp_parcellation(subjects_dir=str(subjects_dir), combine=True, verbose=True)

# A tua lista de sujeitos
SUBJECTS = [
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

# 2. Aplicar o atlas aos sujeitos (Morphing)
print("\nA aplicar o atlas aos sujeitos...")
for subject in SUBJECTS:
    label_path = subjects_dir / subject / "label" / "lh.HCPMMP1.annot"
    
    # Se já existir, salta
    if label_path.exists():
        continue
        
    print(f"  -> {subject}...")
    try:
        # Usar a ferramenta do FreeSurfer para morfar o atlas do fsaverage para o sujeito
        subprocess.run([
            "mri_surf2surf",
            "--srcsubject", "fsaverage",
            "--trgsubject", subject,
            "--hemi", "lh",
            "--sval-annot", str(subjects_dir / "fsaverage" / "label" / "lh.HCPMMP1.annot"),
            "--tval", str(subjects_dir / subject / "label" / "lh.HCPMMP1.annot")
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        subprocess.run([
            "mri_surf2surf",
            "--srcsubject", "fsaverage",
            "--trgsubject", subject,
            "--hemi", "rh",
            "--sval-annot", str(subjects_dir / "fsaverage" / "label" / "rh.HCPMMP1.annot"),
            "--tval", str(subjects_dir / subject / "label" / "rh.HCPMMP1.annot")
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
    except Exception as e:
        print(f"     [ERRO] Falhou: {e}")

print("\nConcluído! O atlas HCP-MMP foi aplicado a todos os sujeitos.")