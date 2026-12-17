#!/usr/bin/env python3
"""
Verifica se o rank do noise-cov bate certo com o rank dos epochs.
Uso:
    python verificar_rank.py CA103
    python verificar_rank.py            # corre para todos os sujeitos com cov gerado
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import mne
from pathlib import Path

# ---- caminhos base (ajusta se for preciso) ----
OUTROOT = Path("/mnt/data/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE_OUTPUT")

# ---- lista completa de sujeitos (a mesma do teu preprocess_rnoise.py) ----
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


# pasta dos epochs usada para comparar (a mesma que o inverse vai usar)
EPOCHS_REL = Path("Preproc/04_epochs/Phase2_onset_-200_2000ms")


def verificar_sujeito(subj: str) -> dict:
    """Devolve dicionário com os ranks e o veredito para um sujeito."""
    base = OUTROOT 

    cov_file = base / "FreeSurfer" / subj / "bem" / f"{subj}-noise-cov.fif"
    # fallback: se o inverse procurar em 04_noise_cov
    if not cov_file.exists():
        alt = base / "Preproc/04_noise_cov" / f"{subj}-noise-cov.fif"
        if alt.exists():
            cov_file = alt

    epo_file = base / subj / EPOCHS_REL / f"{subj}_04_epochs_meg_Phase2_epo.fif"

    res = {
        "subj": subj,
        "cov_file": cov_file,
        "epo_file": epo_file,
        "cov_rank": None,
        "epo_rank": None,
        "ok": False,
        "erro": None,
    }

    if not cov_file.exists():
        res["erro"] = "noise-cov em falta"
        return res
    if not epo_file.exists():
        res["erro"] = "epochs em falta"
        return res

    # dentro do verificar_sujeito, substitui o bloco try por este:

    try:
        cov = mne.read_cov(cov_file, verbose="ERROR")
        epo = mne.read_epochs(epo_file, preload=False, verbose="ERROR")

        # o Covariance não tem Info → passamos o Info dos epochs
        res["cov_rank"] = mne.compute_rank(
            cov, rank="info", info=epo.info, verbose="ERROR"
        )
        res["epo_rank"] = mne.compute_rank(
            epo, rank="info", verbose="ERROR"
        )

        # veredito
        res["ok"] = res["cov_rank"] == res["epo_rank"]

        # extra: rank dos DADOS (sem depender do Info) para diagnóstico
        res["cov_rank_data"] = mne.compute_rank(
            cov, rank=None, info=epo.info, verbose="ERROR"
        )
        res["epo_rank_data"] = mne.compute_rank(
            epo, rank=None, verbose="ERROR"
        )
    except Exception as e:
        res["erro"] = f"{type(e).__name__}: {e}"

    return res


def main():
    # se passares um sujeito na linha de comandos, corre só esse
    if len(sys.argv) > 1:
        sujeitos = sys.argv[1:]
    else:
        sujeitos = SUBJECTS

    resultados = []
    for i, subj in enumerate(sujeitos, start=1):
        print(f"\n[{i}/{len(sujeitos)}] {subj}")
        r = verificar_sujeito(subj)
        resultados.append(r)

        if r["erro"]:
            print(f"   ERRO: {r['erro']}")
            continue

        print(f"   cov file : {r['cov_file']}")
        print(f"   epo file : {r['epo_file']}")
        print(f"   cov rank : {r['cov_rank']}")
        print(f"   epo rank : {r['epo_rank']}")
        print(f"   -> {'OK ✅' if r['ok'] else 'MISMATCH ⚠️'}")

    # ---- resumo final ----
    print("\n" + "=" * 70)
    print(" RESUMO")
    print("=" * 70)
    ok = [r for r in resultados if r["ok"]]
    mismatch = [r for r in resultados if not r["ok"] and not r["erro"]]
    erros = [r for r in resultados if r["erro"]]

    print(f"  OK       : {len(ok)}")
    print(f"  MISMATCH : {len(mismatch)}")
    print(f"  ERROS    : {len(erros)}")

    if mismatch:
        print("\n  Sujeitos com mismatch de rank:")
        for r in mismatch:
            print(f"    - {r['subj']}: cov={r['cov_rank']}  epo={r['epo_rank']}")

    if erros:
        print("\n  Sujeitos com erro:")
        for r in erros:
            print(f"    - {r['subj']}: {r['erro']}")

    print("=" * 70)


if __name__ == "__main__":
    main()