# ============================================================
# PIPELINE COMBINADO (v2)
#   - Lista de sujeitos MANUAL (editas aqui)
#   - Gera head-dense.fif se faltar (via make_scalp_surfaces)
#   - Valida + diagnostica + classifica
# ============================================================
import os
os.environ["SUBJECTS_DIR"] = (
    "/mnt/data/home/blab/COGITATE/DATA/"
    "COG_MEEG_EXP1_RELEASE_OUTPUT/FreeSurfer"
)

import csv
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import mne
import mne.bem  # FIX: necessário para make_scalp_surfaces
from mne.bem import make_scalp_surfaces
from mne.io import read_info
from mne.io.constants import FIFF

from blab_meeg.utils.paths import create_output_folders


# ============================================================
# 1. CONFIG — LISTA MANUAL (editas aqui)
# ============================================================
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
    "CB023", "CB024", "CB027", "CB028", "CB029", "CB030", "CB031",
    "CB035", "CB036", "CB038", "CB039", "CB040", "CB041", "CB042",
    "CB044", "CB045", "CB049", "CB050", "CB051", "CB056", "CB060",
    "CB061", "CB063", "CB065", "CB069", "CB071", "CB072", "CB073",
    "CB074", "CB078", "CB081", "CB082", "CB084", "CB085", "CB999",
]

INROOT = Path("/mnt/data/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE")
OUTPUT_ROOT = Path("/mnt/data/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE_OUTPUT")
BIDS_COREG_ROOT = OUTPUT_ROOT / "coreg"
SUBJECTS_DIR = OUTPUT_ROOT / "FreeSurfer"

REPORT_DIR = OUTPUT_ROOT / "coreg_validation"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Opções
GENERATE_SCALP_IF_MISSING = True   # se True, tenta criar head-dense.fif em falta
SKIP_IF_SCALP_GEN_FAILS    = True  # se True, marca como ERROR e continua

# Thresholds de classificação
FILTER_THRESHOLD_MM = 5.0
MIN_N_AFTER_FILTER  = 30

# Outputs
FINAL_CSV   = REPORT_DIR / "final_classification.csv"
FINAL_JSON  = REPORT_DIR / "final_classification.json"
VERIFY_TXT  = REPORT_DIR / "subjects_to_verify_visually.txt"
USE_ASIS_TXT = REPORT_DIR / "subjects_use_asis.txt"


# ============================================================
# 2. PATH HELPERS
# ============================================================
def get_subject_paths(subject):
    return create_output_folders(subject=subject, inroot=INROOT)

def get_raw_file(subject, paths):
    return paths["03_ica"] / f"{subject}_03_ica_concat_raw.fif"

def get_bids_trans_file(subject):
    candidates = sorted(BIDS_COREG_ROOT.glob(f"sub-{subject}/ses-*/meg/*_trans.fif"))
    if not candidates:
        raise FileNotFoundError(f"No BIDS trans.fif for {subject}")
    return candidates[0]

def get_head_surface_file(subject):
    return SUBJECTS_DIR / subject / "bem" / f"{subject}-head-dense.fif"


# ============================================================
# 3. HEAD SURFACE GENERATION (NOVO)
# ============================================================
def ensure_head_surface(subject):
    """
    Garante que head-dense.fif existe.

    Returns
    -------
    (bool, str)
        (True, None) se existe ou foi criado com sucesso
        (False, reason) se não foi possível criar
    """
    hs = get_head_surface_file(subject)
    if hs.exists():
        return True, None

    if not GENERATE_SCALP_IF_MISSING:
        return False, "head-dense.fif missing (generation disabled)"

    # Verificar pré-requisitos mínimos
    if not (SUBJECTS_DIR / subject / "surf" / "lh.white").exists():
        return False, "anatomy incomplete (no lh.white)"

    print(f"    generating scalp surfaces...", end=" ", flush=True)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            make_scalp_surfaces(
                subject=subject,
                subjects_dir=str(SUBJECTS_DIR),
                force=True,
                overwrite=True,
                no_decimate=False,
                verbose=False,
            )
    except Exception as e:
        return False, f"make_scalp_surfaces failed: {e}"

    if not hs.exists():
        return False, "make_scalp_surfaces ran but produced no output"

    return True, None


# ============================================================
# 4. VALIDATION HELPERS
# ============================================================
def get_dig_points(info, kind):
    return [p for p in (info.get("dig") or []) if p["kind"] == kind]

def validate_digitization(info, subject):
    dig = info.get("dig") or []
    if not dig:
        raise RuntimeError("no digitization points")
    fiducials = get_dig_points(info, FIFF.FIFFV_POINT_CARDINAL)
    headshape = get_dig_points(info, FIFF.FIFFV_POINT_EXTRA)

    required = {FIFF.FIFFV_POINT_NASION, FIFF.FIFFV_POINT_LPA, FIFF.FIFFV_POINT_RPA}
    if required - {p["ident"] for p in fiducials}:
        raise RuntimeError("missing cardinal fiducials")
    if len(headshape) == 0:
        raise RuntimeError("no headshape points")

    return {"n_headshape": len(headshape)}

def validate_transform(trans):
    if trans["from"] != FIFF.FIFFV_COORD_HEAD or trans["to"] != FIFF.FIFFV_COORD_MRI:
        raise RuntimeError(f"wrong frames: {trans.from_str} -> {trans.to_str}")

    m = np.asarray(trans["trans"], dtype=float)
    if m.shape != (4, 4):
        raise RuntimeError(f"matrix shape {m.shape}")
    if not np.allclose(m[3], [0, 0, 0, 1], atol=1e-7):
        raise RuntimeError("bad homogeneous row")

    R = m[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-3):
        raise RuntimeError("rotation not orthogonal")
    det = float(np.linalg.det(R))
    if not np.isclose(det, 1.0, atol=1e-3):
        raise RuntimeError(f"det={det}")

def calculate_distances(info, trans, subject):
    extra = get_dig_points(info, FIFF.FIFFV_POINT_EXTRA)
    coords_m = np.asarray([p["r"] for p in extra], dtype=float)

    d_mm = mne.dig_mri_distances(
        info=info, trans=trans, subject=subject,
        subjects_dir=str(SUBJECTS_DIR),
        dig_kinds="extra", exclude_frontal=False, verbose=False,
    ) * 1000.0

    if len(d_mm) != len(extra):
        raise RuntimeError("distance count mismatch")

    rows = [
        {
            "point_index": i + 1,
            "x_head_mm": float(c[0] * 1000),
            "y_head_mm": float(c[1] * 1000),
            "z_head_mm": float(c[2] * 1000),
            "distance_to_scalp_mm": float(d),
            "over_5mm": bool(d > 5.0),
            "over_10mm": bool(d > 10.0),
        }
        for i, (c, d) in enumerate(zip(coords_m, d_mm))
    ]
    return d_mm, rows

def save_point_csv(rows, path):
    fields = ["point_index", "x_head_mm", "y_head_mm", "z_head_mm",
              "distance_to_scalp_mm", "over_5mm", "over_10mm"]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


# ============================================================
# 5. CLASSIFICATION
# ============================================================
def classify(overall_median, filtered_median, filtered_p95, filtered_n):
    if filtered_n < MIN_N_AFTER_FILTER:
        return "C_INSUFFICIENT", f"only {filtered_n} points after filter"

    drop = overall_median - filtered_median

    if filtered_median <= 3.0 and filtered_p95 <= 5.0 and drop >= 1.5:
        return "A_OUTLIERS", (
            f"filtered median {filtered_median:.2f}mm, P95 {filtered_p95:.2f}mm, "
            f"N={filtered_n}, drop={drop:.2f}mm — BIDS trans good"
        )
    if filtered_median <= 3.5 and filtered_p95 <= 5.5:
        return "B_MARGINAL_OK", (
            f"filtered median {filtered_median:.2f}mm, P95 {filtered_p95:.2f}mm, "
            f"N={filtered_n} — acceptable with visual check"
        )
    if filtered_median <= 4.5 and filtered_p95 <= 6.5:
        return "C_BORDERLINE_REVIEW", (
            f"filtered median {filtered_median:.2f}mm, P95 {filtered_p95:.2f}mm, "
            f"N={filtered_n} — visual check required"
        )
    return "D_MISMATCH", (
        f"filtered median {filtered_median:.2f}mm, P95 {filtered_p95:.2f}mm, "
        f"N={filtered_n} — do not use"
    )


# ============================================================
# 6. PROCESS ONE SUBJECT
# ============================================================
def process_one_subject(subject):
    r = {
        "subject": subject,
        "status": "ERROR",
        "message": None,
        "n_headshape": None,
        "overall_median": None,
        "overall_p95": None,
        "filtered_median": None,
        "filtered_p95": None,
        "filtered_n": None,
        "code": None,
        "reason": None,
        "action": None,
        "csv_file": None,
    }

    # --- Pré-requisitos ---
    try:
        paths = get_subject_paths(subject)
        raw_file = get_raw_file(subject, paths)
        if not raw_file.is_file():
            raise FileNotFoundError(f"raw missing ({raw_file.name})")

        trans_file = get_bids_trans_file(subject)

        ok, reason = ensure_head_surface(subject)
        if not ok:
            if SKIP_IF_SCALP_GEN_FAILS:
                raise RuntimeError(f"head surface: {reason}")
            else:
                raise
    except Exception as e:
        r["message"] = str(e)
        return r

    # --- Validação ---
    try:
        info = read_info(raw_file, verbose=False)
        dig = validate_digitization(info, subject)
        r["n_headshape"] = dig["n_headshape"]

        trans = mne.read_trans(trans_file, verbose=False)
        validate_transform(trans)

        d_mm, rows = calculate_distances(info, trans, subject)

        csv_file = REPORT_DIR / f"sub-{subject}_headshape-distances.csv"
        save_point_csv(rows, csv_file)
        r["csv_file"] = str(csv_file)
        r["overall_median"] = float(np.median(d_mm))
        r["overall_p95"] = float(np.percentile(d_mm, 95))
        r["status"] = "VALIDATED"
    except Exception as e:
        r["message"] = str(e)
        return r

    # --- Diagnóstico ---
    try:
        df = pd.read_csv(r["csv_file"])
        d = df["distance_to_scalp_mm"].to_numpy(dtype=float)
        filt = d[d <= FILTER_THRESHOLD_MM]

        r["filtered_median"] = float(np.median(filt))
        r["filtered_p95"] = float(np.percentile(filt, 95))
        r["filtered_n"] = int(len(filt))

        code, reason = classify(
            r["overall_median"], r["filtered_median"],
            r["filtered_p95"], r["filtered_n"],
        )
        r["code"] = code
        r["reason"] = reason
        r["action"] = {
            "A_OUTLIERS":          "USE AS-IS",
            "B_MARGINAL_OK":       "USE + visual check",
            "C_BORDERLINE_REVIEW": "VISUAL CHECK REQUIRED",
            "C_INSUFFICIENT":      "CHECK — too few points",
            "D_MISMATCH":          "DO NOT USE — refaz ou fsaverage",
        }.get(code, "UNKNOWN")
    except Exception as e:
        r["code"] = "DIAGNOSTIC_ERROR"
        r["reason"] = str(e)
        r["action"] = "CHECK"

    return r


# ============================================================
# 7. MAIN
# ============================================================
if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("BIDS trans.fif VALIDATION + OUTLIER DIAGNOSTIC")
    print("=" * 80)
    print(f"Subjects in list: {len(SUBJECTS)}")
    print(f"Generate scalp if missing: {GENERATE_SCALP_IF_MISSING}")
    print(f"Output: {REPORT_DIR}")
    print(f"\nFirst run may take ~40 min (scalp generation).")
    print(f"Subsequent runs: ~10 min.\n")

    results = []
    for i, subject in enumerate(SUBJECTS, start=1):
        print(f"[{i}/{len(SUBJECTS)}] {subject}", end="  ", flush=True)
        r = process_one_subject(subject)
        results.append(r)

        if r["status"] != "VALIDATED":
            print(f"✗ {r['message']}")
            continue

        print(
            f"global={r['overall_median']:.2f}  "
            f"filtered={r['filtered_median']:.2f}  "
            f"N={r['filtered_n']:>3}  → {r['code']}"
        )

    # ---- Guardar ----
    with FINAL_CSV.open("w", newline="", encoding="utf-8") as f:
        fields = ["subject", "status", "n_headshape",
                  "overall_median", "overall_p95",
                  "filtered_median", "filtered_p95", "filtered_n",
                  "code", "action", "reason", "message", "csv_file"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)

    with FINAL_JSON.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # ---- Listas ----
    use_asis     = [r["subject"] for r in results if r["code"] == "A_OUTLIERS"]
    use_check    = [r["subject"] for r in results if r["code"] == "B_MARGINAL_OK"]
    needs_check  = [r["subject"] for r in results
                    if r["code"] in {"C_BORDERLINE_REVIEW", "C_INSUFFICIENT", "DIAGNOSTIC_ERROR"}]
    mismatch     = [r["subject"] for r in results if r["code"] == "D_MISMATCH"]
    errors       = [r["subject"] for r in results if r["status"] != "VALIDATED"]

    with USE_ASIS_TXT.open("w") as f:
        f.write("# A_OUTLIERS — BIDS trans.fif good, use directly\n")
        f.write(f"# Total: {len(use_asis)}\n\n")
        for s in use_asis:
            f.write(f"{s}\n")

    with VERIFY_TXT.open("w") as f:
        f.write("# Subjects needing visual verification (plot_alignment)\n\n")
        f.write(f"## B_MARGINAL_OK — visual check recommended ({len(use_check)})\n")
        for s in use_check:
            f.write(f"{s}\n")
        f.write(f"\n## C_BORDERLINE / C_INSUFFICIENT / DIAGNOSTIC_ERROR ({len(needs_check)})\n")
        for s in needs_check:
            f.write(f"{s}\n")
        f.write(f"\n## D_MISMATCH — do not use without intervention ({len(mismatch)})\n")
        for s in mismatch:
            f.write(f"{s}\n")
        if errors:
            f.write(f"\n## Validation errors — check missing files ({len(errors)})\n")
            for s in errors:
                f.write(f"{s}\n")

    # ---- Resumo final ----
    print("\n" + "=" * 80)
    print("FINAL CLASSIFICATION")
    print("=" * 80)

    counts = {}
    for r in results:
        c = r["code"] or "ERROR"
        counts[c] = counts.get(c, 0) + 1

    for c in ["A_OUTLIERS", "B_MARGINAL_OK", "C_BORDERLINE_REVIEW",
              "C_INSUFFICIENT", "D_MISMATCH", "DIAGNOSTIC_ERROR", "ERROR"]:
        if c in counts:
            print(f"  {c:<24} {counts[c]:>4}")

    print(f"\n{'='*80}")
    print("ACTION PLAN")
    print(f"{'='*80}")
    print(f"  Use as-is:                    {len(use_asis)} subjects")
    print(f"  Use + visual check:           {len(use_check)} subjects")
    print(f"  Visual check required:        {len(needs_check)} subjects")
    print(f"  Do not use:                   {len(mismatch)} subjects")
    if errors:
        print(f"  Errors:                       {len(errors)} subjects")

    print(f"\nFiles:")
    print(f"  {FINAL_CSV}")
    print(f"  {FINAL_JSON}")
    print(f"  {USE_ASIS_TXT}")
    print(f"  {VERIFY_TXT}")