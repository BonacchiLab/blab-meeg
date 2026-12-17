# ============================================================
# Limpeza total dos sujeitos de teste
# Remove: NIfTI, recon-all, watershed, BEM, source space,
#         forward, inverse, trans, noise-cov.
# NÃO remove: ICA concat, epochs, nada do Preproc.
# ============================================================
from pathlib import Path
import shutil
from blab_meeg.utils.paths import create_output_folders

INROOT = Path("/mnt/data/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE")

TEST_SUBJECTS = ["CA107", "CA108", "CA118"]

# ------------------------------------------------------------
# 1) Inventário — mostra tudo o que vai ser apagado
# ------------------------------------------------------------
print("=" * 70)
print("INVENTÁRIO DE LIMPEZA")
print("=" * 70)

to_delete = []

for subject in TEST_SUBJECTS:
    paths = create_output_folders(subject=subject, inroot=INROOT)

    targets = [
        paths["freesurfer_input"] / f"{subject}.nii.gz",
        paths["freesurfer"] / subject,                    # recon-all + bem + stcs
        paths["freesurfer_coreg"] / f"{subject}-trans.fif",
        paths["freesurfer_forward"] / f"{subject}-fwd.fif",
    ]

    print(f"\n{subject}:")
    for p in targets:
        exists = p.exists()
        size = ""
        if exists and p.is_file():
            size = f"  ({p.stat().st_size / 1e6:.1f} MB)"
        elif exists and p.is_dir():
            total = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
            size = f"  ({total / 1e9:.1f} GB)"
        marker = "→ APAGAR" if exists else "  (não existe)"
        print(f"  {marker}  {p}{size}")
        if exists:
            to_delete.append(p)

print("\n" + "=" * 70)
print(f"Total: {len(to_delete)} entradas a apagar")
print("=" * 70)

# ------------------------------------------------------------
# 2) Confirmação
# ------------------------------------------------------------
confirm = input("\nEscreve 'SIM' para apagar: ").strip()
if confirm != "SIM":
    print("Cancelado. Nada foi apagado.")
    raise SystemExit(0)

# ------------------------------------------------------------
# 3) Apagar
# ------------------------------------------------------------
for p in to_delete:
    try:
        if p.is_file():
            p.unlink()
        elif p.is_dir():
            shutil.rmtree(p)
        print(f"Apagado: {p}")
    except Exception as e:
        print(f"[ERRO] {p}: {e}")

print("\nLimpeza concluída.")
for subject in TEST_SUBJECTS:
    paths = create_output_folders(subject=subject, inroot=INROOT)
    sd = paths["freesurfer"]

    checks = {
        "recon-all completo":    (sd / subject / "surf" / "lh.white").exists(),
        "watershed_bem":         (sd / subject / "bem" / "inner_skull.surf").exists(),
        "source space oct6":     (sd / subject / "bem" / f"{subject}-oct6-src.fif").exists(),
        "BEM solution":          (sd / subject / "bem" / f"{subject}-5120-5120-5120-bem-sol.fif").exists(),
        "noise-cov (novo)":      (sd / subject / "bem" / f"{subject}-noise-cov.fif").exists(),
        "trans.fif":             (paths["freesurfer_coreg"] / f"{subject}-trans.fif").exists(),
        "forward (a apagar)":    (paths["freesurfer_forward"] / f"{subject}-fwd.fif").exists(),
        "inverse (a apagar)":    (sd / subject / "bem" / f"{subject}-meg-inv.fif").exists(),
    }
    print(f"\n{subject}:")
    for k, v in checks.items():
        print(f"  {'✓' if v else '✗'} {k}")
    