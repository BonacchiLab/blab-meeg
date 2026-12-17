# ============================================================
# visual_check.py
# Abre plot_alignment por sujeito. Tu decides [p]ass / [f]ail.
# No fim, imprime a lista dos que passaram (colar no Script 3).
# ============================================================
import os
os.environ["QT_QPA_PLATFORM"] = "xcb"  # Wayland (Omarchy)

import sys
from pathlib import Path

import mne
from qtpy.QtWidgets import QApplication

from blab_meeg.utils.paths import create_output_folders


INROOT = Path("/mnt/data/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE")
OUTPUT_ROOT = Path("/mnt/data/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE_OUTPUT")
BIDS_COREG_ROOT = OUTPUT_ROOT / "coreg"
REPORT_DIR = OUTPUT_ROOT / "coreg_validation"


# ------------------------------------------------------------
# ESCOLHE A LISTA AQUI
# ------------------------------------------------------------

SUBJECTS = [
    # C1 (Borderline - ver todos)
    #"CA123", "CA133", "CA150", "CA154", "CA169", "CA170",
    
    # C2 (Baixo N / Concentrados - ver todos)
    #"CB056", "CB085",
    
    # B2 (Amostra - se estes 3 passarem, os restantes 21 do B2 também passam)
    "CA109", "CA116", "CA142"
]


def resolve_trans(subject, paths):
    bids = sorted(BIDS_COREG_ROOT.glob(f"sub-{subject}/ses-*/meg/*_trans.fif"))
    if bids:
        return bids[0]
    return paths["freesurfer_coreg"] / f"{subject}-trans.fif"


if __name__ == "__main__":
    app = QApplication.instance() or QApplication(sys.argv)

    passed, failed, skipped = [], [], []

    print(f"\nA verificar {len(SUBJECTS)} sujeitos.\n")
    print("Em cada janela, avalia:")
    print("  ✓ Sensores FORA do cérebro (por cima do crânio)")
    print("  ✓ Nuvem de pontos assenta na pele")
    print("  ✓ Helmet envolve a cabeça simetricamente")
    print()

    for i, subject in enumerate(SUBJECTS, start=1):
        print(f"\n{'=' * 60}\n  [{i}/{len(SUBJECTS)}] {subject}\n{'=' * 60}")

        try:
            paths = create_output_folders(subject=subject, inroot=INROOT)
            raw_file = paths["03_ica"] / f"{subject}_03_ica_concat_raw.fif"
            if not raw_file.exists():
                print(f"  ✗ raw em falta: {raw_file.name} — saltar.")
                skipped.append(subject)
                continue

            trans = resolve_trans(subject, paths)
            raw = mne.io.read_raw_fif(raw_file, preload=False)

            fig = mne.viz.plot_alignment(
                raw.info,
                trans=str(trans),
                subject=subject,
                subjects_dir=paths["freesurfer"],
                surfaces="head-dense",
                dig=True,
                meg=["sensors", "helmet"],
                show_axes=True,
                interaction="terrain",
            )

            decision = input(
                "\n  [p]ass / [f]ail / [s]kip / [q]uit: "
            ).strip().lower()

            if decision == "p":
                passed.append(subject)
            elif decision == "f":
                failed.append(subject)
            elif decision == "s":
                skipped.append(subject)
            elif decision == "q":
                print("  Interrompido pelo utilizador.")
                break

            try:
                fig.close()
            except Exception:
                pass

        except Exception as e:
            print(f"  ✗ erro: {e}")
            skipped.append(subject)

    # ---- Guardar listas em ficheiros ----
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    pass_file   = REPORT_DIR / "visual_pass.txt"
    fail_file   = REPORT_DIR / "visual_fail.txt"
    skip_file   = REPORT_DIR / "visual_skip.txt"

    with pass_file.open("w") as f:
        f.write("# Sujeitos que passaram na verificação visual\n")
        for s in passed:
            f.write(f"{s}\n")
    with fail_file.open("w") as f:
        f.write("# Sujeitos que falharam\n")
        for s in failed:
            f.write(f"{s}\n")
    with skip_file.open("w") as f:
        f.write("# Sujeitos saltados / com erro\n")
        for s in skipped:
            f.write(f"{s}\n")

    # ---- Resumo ----
    print(f"\n{'=' * 60}\nRESUMO\n{'=' * 60}")
    print(f"  Passaram: {len(passed)}")
    print(f"  Falharam: {len(failed)}")
    print(f"  Saltados: {len(skipped)}")

    if passed:
        print(f"\nLista de PASS (copiar para o Script 3):")
        print("  SUBJECTS = [")
        for s in passed:
            print(f'      "{s}",')
        print("  ]")

    if failed:
        print(f"\nSujeitos que falharam — precisam de coreg manual ou exclusão:")
        for s in failed:
            print(f"  - {s}")

    print(f"\nFicheiros guardados:")
    print(f"  {pass_file}")
    print(f"  {fail_file}")
    print(f"  {skip_file}")