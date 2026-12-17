# %%
"""
Two-table summary of epochs.

Table 1 — Rejections per question (global, from the drop_log):
    question, phase, n_total, n_rejected, pct_rejected

Table 2 — Used trials per condition (from the filtered epochs):
    question, phase, category, duration, relevance, n_used

Both saved as CSV + printed in the terminal.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import mne

sys.path.append(str(Path(__file__).resolve().parent.parent))

from utils.paths import create_output_folders


# ============================================================
# 1. CONFIG
# ============================================================

METHOD = "grad"

ALL_CATEGORIES = ["faces", "objects", "fonts", "false_fonts"]
DURATIONS = [500, 1000, 1500]
RELEVANCES = ["target", "relevant", "irrelevant"]

INROOT = Path("/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE")
OUTROOT = INROOT.parent / f"{INROOT.name}_OUTPUT"

OUT_DIR = OUTROOT / "Cohort_Results" / "Group_Tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_T1 = OUT_DIR / "table1_rejections_by_question.csv"
OUT_T1_PER_SUBJECT = OUT_DIR / "table1_rejections_by_question_per_subject.csv"
OUT_T2 = OUT_DIR / "table2_nused_by_condition.csv"
OUT_T2_PER_SUBJECT = OUT_DIR / "table2_nused_by_condition_per_subject.csv"


# ============================================================
# 2. SUBJECTS
# ============================================================

def resolve_subjects():
    subs = sorted(
        p.name for p in OUTROOT.iterdir()
        if p.is_dir() and p.name.startswith(("CA", "CB"))
    )
    return subs


# ============================================================
# 3. LOADERS
# ============================================================

def load_phase1_epochs(subject, out_paths):
    path = (out_paths["phase1_epochs"]
            / f"{subject}_04_epochs_{METHOD}_Phase1_epo.fif")
    if not path.exists():
        return None
    return mne.read_epochs(path, preload=False, verbose=False)


def load_phase2_epochs(subject, out_paths):
    path = (out_paths["phase2_epochs"]
            / f"{subject}_04_epochs_{METHOD}_Phase2_epo.fif")
    if not path.exists():
        return None
    return mne.read_epochs(path, preload=False, verbose=False)


def load_phase3_epochs(subject, out_paths):
    """Return {duration: epochs} — one per offset file."""
    out = {}
    for duration in DURATIONS:
        path = (out_paths["phase3_epochs"]
                / f"{subject}_04_epochs_offset_{METHOD}_offset{duration}_epo.fif")
        if not path.exists():
            continue
        out[duration] = mne.read_epochs(path, preload=False, verbose=False)
    return out


# ============================================================
# 4. HELPERS
# ============================================================

def rejection_global(epochs):
    """n_total / n_rejected / pct_rejected from the full drop_log."""
    drop_log = epochs.drop_log
    n_total = len(drop_log)
    n_rejected = sum(1 for entry in drop_log if len(entry) > 0)
    pct = (100.0 * n_rejected / n_total) if n_total else 0.0
    return {"n_total": int(n_total),
            "n_rejected": int(n_rejected),
            "pct_rejected": float(pct)}


def mask_metadata(epochs, **filters):
    if epochs.metadata is None:
        return None
    md = epochs.metadata
    mask = np.ones(len(md), dtype=bool)
    for col, val in filters.items():
        if col not in md.columns:
            return None
        if isinstance(val, (list, tuple, set)):
            mask &= md[col].isin(val).to_numpy()
        else:
            mask &= (md[col] == val).to_numpy()
    return mask


def normalize_duration_int(epochs):
    """Convert phase 2 'dur_500ms' -> 500 in metadata (in place)."""
    if epochs.metadata is None or "duration" not in epochs.metadata.columns:
        return epochs

    md = epochs.metadata.copy()
    dur_series = md["duration"].astype(str).str.extract(r"(\d+)")[0]
    valid = dur_series.notna().to_numpy()

    if not valid.all():
        epochs = epochs[valid].copy()
        md = epochs.metadata.copy()
        dur_series = md["duration"].astype(str).str.extract(r"(\d+)")[0]

    epochs.metadata["duration"] = dur_series.astype(int).to_numpy()
    return epochs


# ============================================================
# 5. PER-SUBJECT COMPUTATION
# ============================================================

def compute_subject(subject):
    """
    Returns two DataFrames for this subject:
      df_rej : rows for Table 1 (per question)
      df_used: rows for Table 2 (per condition)
    """
    out_paths = create_output_folders(subject=subject)

    rej_rows = []
    used_rows = []

    # ========================================================
    # PHASE 1 — used by Q1
    # ========================================================
    ep1 = load_phase1_epochs(subject, out_paths)
    if ep1 is not None:
        r = rejection_global(ep1)
        rej_rows.append({"subject": subject, "question": "Q1",
                         "phase": "Phase1", **r})
        for cat in ALL_CATEGORIES:
            m = mask_metadata(ep1, category=cat)
            if m is None or not m.any():
                continue
            used_rows.append({
                "subject": subject, "question": "Q1", "phase": "Phase1",
                "category": cat, "duration": "", "relevance": "",
                "n_used": int(m.sum()),
            })
        del ep1
        gc.collect()

    # ========================================================
    # PHASE 2 — used by Q2
    # ========================================================
    ep2 = load_phase2_epochs(subject, out_paths)
    if ep2 is not None:
        ep2 = normalize_duration_int(ep2)
        r = rejection_global(ep2)
        rej_rows.append({"subject": subject, "question": "Q2",
                         "phase": "Phase2", **r})
        for cat in ALL_CATEGORIES:
            for dur in DURATIONS:
                m = mask_metadata(ep2, category=cat, duration=dur)
                if m is None or not m.any():
                    continue
                used_rows.append({
                    "subject": subject, "question": "Q2", "phase": "Phase2",
                    "category": cat, "duration": dur, "relevance": "",
                    "n_used": int(m.sum()),
                })
        del ep2
        gc.collect()

    # ========================================================
    # PHASE 3 — used by Q3, Q4, Q5, Q6
    # ========================================================
    p3 = load_phase3_epochs(subject, out_paths)

    # ---- Q3: rejection global = sum of all 3 durations ----
    # ---- Q4, Q5, Q6: same 3 files are reused ----
    # So we record the rejection once per question (all questions
    # in Phase 3 share the same underlying epochs)
    total_all = 0
    rej_all = 0
    for dur, ep in p3.items():
        r = rejection_global(ep)
        total_all += r["n_total"]
        rej_all += r["n_rejected"]
    pct_all = (100.0 * rej_all / total_all) if total_all else 0.0

    for q in ["Q3", "Q4", "Q5", "Q6"]:
        rej_rows.append({
            "subject": subject, "question": q, "phase": "Phase3",
            "n_total": int(total_all),
            "n_rejected": int(rej_all),
            "pct_rejected": float(pct_all),
        })

    # ---- Q3: n_used by category (summed over durations) ----
    for cat in ALL_CATEGORIES:
        n_used = 0
        for dur, ep in p3.items():
            m = mask_metadata(ep, category=cat)
            if m is None:
                continue
            n_used += int(m.sum())
        used_rows.append({
            "subject": subject, "question": "Q3", "phase": "Phase3",
            "category": cat, "duration": "", "relevance": "",
            "n_used": n_used,
        })

    # ---- Q4: n_used by category × duration ----
    for cat in ALL_CATEGORIES:
        for dur, ep in p3.items():
            m = mask_metadata(ep, category=cat)
            if m is None or not m.any():
                continue
            used_rows.append({
                "subject": subject, "question": "Q4", "phase": "Phase3",
                "category": cat, "duration": dur, "relevance": "",
                "n_used": int(m.sum()),
            })

    # ---- Q5: n_used by category × relevance (summed over durations) ----
    for cat in ALL_CATEGORIES:
        for rel in RELEVANCES:
            n_used = 0
            for dur, ep in p3.items():
                m = mask_metadata(ep, category=cat, relevance=rel)
                if m is None:
                    continue
                n_used += int(m.sum())
            used_rows.append({
                "subject": subject, "question": "Q5", "phase": "Phase3",
                "category": cat, "duration": "", "relevance": rel,
                "n_used": n_used,
            })

    # ---- Q6: n_used by category × duration × relevance ----
    for cat in ALL_CATEGORIES:
        for dur, ep in p3.items():
            for rel in RELEVANCES:
                m = mask_metadata(ep, category=cat, relevance=rel)
                if m is None or not m.any():
                    continue
                used_rows.append({
                    "subject": subject, "question": "Q6", "phase": "Phase3",
                    "category": cat, "duration": dur, "relevance": rel,
                    "n_used": int(m.sum()),
                })

    for ep in p3.values():
        del ep
    del p3
    gc.collect()

    return pd.DataFrame(rej_rows), pd.DataFrame(used_rows)


# ============================================================
# 6. AGGREGATION
# ============================================================

def aggregate_rejections(df_per_subject):
    """
    Table 1 aggregated: mean ± SD of n_total, n_rejected, pct_rejected
    per (question, phase).
    """
    keys = ["question", "phase"]
    cols = ["n_total", "n_rejected", "pct_rejected"]

    grp = (df_per_subject
           .groupby(keys, dropna=False)[cols]
           .agg(["mean", "std"])
           .reset_index())

    # Flatten
    new_cols = []
    for c in grp.columns:
        if isinstance(c, tuple):
            new_cols.append(c[0] if c[1] == "" else f"{c[0]}_{c[1]}")
        else:
            new_cols.append(c)
    grp.columns = new_cols

    rename = {
        "n_total_mean": "n_total_mean", "n_total_std": "n_total_sd",
        "n_rejected_mean": "n_rejected_mean", "n_rejected_std": "n_rejected_sd",
        "pct_rejected_mean": "pct_rejected_mean",
        "pct_rejected_std": "pct_rejected_sd",
    }
    grp = grp.rename(columns=rename)

    for c in ["n_total_mean", "n_total_sd",
              "n_rejected_mean", "n_rejected_sd"]:
        if c in grp.columns:
            grp[c] = grp[c].round(1)
    for c in ["pct_rejected_mean", "pct_rejected_sd"]:
        if c in grp.columns:
            grp[c] = grp[c].round(2)

    ordered = ["question", "phase",
               "n_total_mean", "n_total_sd",
               "n_rejected_mean", "n_rejected_sd",
               "pct_rejected_mean", "pct_rejected_sd"]
    grp = grp[[c for c in ordered if c in grp.columns]]
    return grp


def aggregate_nused(df_per_subject):
    """
    Table 2 aggregated: mean ± SD of n_used per
    (question, phase, category, duration, relevance).
    """
    keys = ["question", "phase", "category", "duration", "relevance"]

    grp = (df_per_subject
           .groupby(keys, dropna=False)["n_used"]
           .agg(["mean", "std", "count"])
           .reset_index())

    grp = grp.rename(columns={
        "mean": "n_used_mean",
        "std": "n_used_sd",
        "count": "n_subjects",
    })
    grp["n_used_mean"] = grp["n_used_mean"].round(1)
    grp["n_used_sd"] = grp["n_used_sd"].round(1)

    ordered = ["question", "phase", "category", "duration", "relevance",
               "n_used_mean", "n_used_sd", "n_subjects"]
    grp = grp[[c for c in ordered if c in grp.columns]]
    return grp


# ============================================================
# 7. MAIN
# ============================================================

if __name__ == "__main__":

    subjects = resolve_subjects()
    print("=" * 70)
    print("EPOCH SUMMARY — REJECTIONS (T1) + USED TRIALS (T2)")
    print("=" * 70)
    print(f"Subjects: {len(subjects)}")

    rej_all = []
    used_all = []

    for i, s in enumerate(subjects, start=1):
        print(f"[{i}/{len(subjects)}] {s}")
        try:
            df_rej, df_used = compute_subject(s)
            rej_all.append(df_rej)
            used_all.append(df_used)
        except Exception as e:
            print(f"  ERROR for {s}: {e}")
            continue

    if not rej_all:
        print("No data collected. Exiting.")
        sys.exit(0)

    # --- Per subject CSVs ---
    df_rej_ps = pd.concat(rej_all, ignore_index=True)
    df_used_ps = pd.concat(used_all, ignore_index=True)
    df_rej_ps.to_csv(OUT_T1_PER_SUBJECT, index=False)
    df_used_ps.to_csv(OUT_T2_PER_SUBJECT, index=False)

    # --- Aggregated tables ---
    t1 = aggregate_rejections(df_rej_ps)
    t2 = aggregate_nused(df_used_ps)

    t1.to_csv(OUT_T1, index=False)
    t2.to_csv(OUT_T2, index=False)

    # ========================================================
    # PRINT TABLE 1 — REJECTIONS
    # ========================================================
    print()
    print("=" * 70)
    print("TABLE 1 — REJECTIONS PER QUESTION (mean ± SD across subjects)")
    print("=" * 70)
    print(t1.to_string(index=False))

    # ========================================================
    # PRINT TABLE 2 — N_USED BY CONDITION
    # ========================================================
    print()
    print("=" * 70)
    print("TABLE 2 — N_USED PER CONDITION (mean ± SD across subjects)")
    print("=" * 70)

    for q in ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6"]:
        sub = t2[t2["question"] == q]
        if sub.empty:
            continue
        print()
        print(f"--- {q} ({len(sub)} rows) ---")
        show = ["category", "duration", "relevance",
                "n_used_mean", "n_used_sd"]
        show = [c for c in show if c in sub.columns]
        print(sub[show].to_string(index=False))

    print()
    print("=" * 70)
    print("Saved:")
    print(f"  T1 (aggregate)  : {OUT_T1}")
    print(f"  T1 (per subject): {OUT_T1_PER_SUBJECT}")
    print(f"  T2 (aggregate)  : {OUT_T2}")
    print(f"  T2 (per subject): {OUT_T2_PER_SUBJECT}")
    print("=" * 70)
# %%
# %%
"""
Visualisation of Table 2 — n_used per condition per subject.

Reads:
  Cohort_Results/Group_Tables/table2_nused_by_condition_per_subject.csv

Produces one plot per question:
  Q1 : 4 bars      (category)
  Q2 : 12 bars     (category × duration)
  Q3 : 4 bars      (category)
  Q4 : 12 bars     (category × duration)
  Q5 : 12 bars     (category × relevance)
  Q6 : 4 subplots  (one per category, each with 3×3 bars)

Each bar = mean across subjects; error bar = SD across subjects.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")


# ============================================================
# CONFIG
# ============================================================

INROOT = Path("/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE")
OUTROOT = INROOT.parent / f"{INROOT.name}_OUTPUT"

INPUT_CSV = OUTROOT / "Cohort_Results" / "Group_Tables" / "table2_nused_by_condition_per_subject.csv"
FIG_DIR = OUTROOT / "Cohort_Results" / "Figures" / "N_used_by_question"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CATEGORY_ORDER = ["faces", "objects", "fonts", "false_fonts"]
CATEGORY_LABELS = {
    "faces": "Faces",
    "objects": "Objects",
    "fonts": "Fonts",
    "false_fonts": "False Fonts",
}
DURATION_ORDER = [500, 1000, 1500]
RELEVANCE_ORDER = ["target", "relevant", "irrelevant"]


# ============================================================
# LOAD
# ============================================================

def load_table():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Missing:\n{INPUT_CSV}")
    df = pd.read_csv(INPUT_CSV)

    # duration can come as int or float; normalize
    df["duration"] = df["duration"].astype(str).replace("nan", "").replace("", np.nan)
    df["duration"] = pd.to_numeric(df["duration"], errors="coerce")
    df["relevance"] = df["relevance"].fillna("").astype(str)
    df["category"] = df["category"].fillna("").astype(str)

    return df


def get_question(df, q):
    return df[df["question"] == q].copy()


# ============================================================
# PLOT HELPERS
# ============================================================

def _bar_with_sd(ax, labels, means, sds, colors, ylabel="n_used"):
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=sds, capsize=3, color=colors,
           edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel(ylabel)


def _plot_q_simple(df_q, labels, means, sds, title, out_path,
                   colors=None, ylabel="n_used"):
    if colors is None:
        colors = sns.color_palette("colorblind", n_colors=len(labels))

    fig, ax = plt.subplots(figsize=(max(6, 1.2 * len(labels)), 5))
    _bar_with_sd(ax, labels, means, sds, colors, ylabel=ylabel)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {out_path.name}")


def _plot_q_grouped(df_q, group_col, group_order, inner_col, inner_order,
                    title, out_path, ylabel="n_used"):
    """
    Grouped bar plot: one group per value of group_col, one bar per
    value of inner_col.
    """
    n_groups = len(group_order)
    n_inner = len(inner_order)
    width = 0.8 / n_inner

    fig, ax = plt.subplots(figsize=(max(7, 1.4 * n_groups), 5))
    palette = sns.color_palette("colorblind", n_colors=n_inner)

    for j, inner_val in enumerate(inner_order):
        means, sds, positions = [], [], []
        for i, gval in enumerate(group_order):
            sub = df_q[
                (df_q[group_col] == gval) &
                (df_q[inner_col] == inner_val)
            ]
            if sub.empty:
                continue
            means.append(sub["n_used"].mean())
            sds.append(sub["n_used"].std(ddof=1))
            positions.append(i + (j - (n_inner - 1) / 2) * width)
        ax.bar(positions, means, width=width, yerr=sds, capsize=2,
               color=palette[j], edgecolor="black", linewidth=0.5,
               label=str(inner_val))

    ax.set_xticks(range(n_groups))
    ax.set_xticklabels([str(g) for g in group_order], rotation=0)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(title=inner_col, fontsize=8, loc="best",
              frameon=True, ncol=min(n_inner, 4))
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {out_path.name}")


# ============================================================
# PER-QUESTION PLOTS
# ============================================================

def plot_q1(df):
    q = get_question(df, "Q1")
    labels, means, sds = [], [], []
    for cat in CATEGORY_ORDER:
        sub = q[q["category"] == cat]
        if sub.empty:
            continue
        labels.append(CATEGORY_LABELS[cat])
        means.append(sub["n_used"].mean())
        sds.append(sub["n_used"].std(ddof=1))
    _plot_q_simple(q, labels, means, sds,
                   title="Q1 — n_used by category (mean ± SD across subjects)",
                   out_path=FIG_DIR / "Q1_nused_by_category.png")


def plot_q2(df):
    q = get_question(df, "Q2")
    _plot_q_grouped(
        q,
        group_col="category", group_order=CATEGORY_ORDER,
        inner_col="duration", inner_order=DURATION_ORDER,
        title="Q2 — n_used by category × duration (mean ± SD across subjects)",
        out_path=FIG_DIR / "Q2_nused_by_category_duration.png",
    )


def plot_q3(df):
    q = get_question(df, "Q3")
    labels, means, sds = [], [], []
    for cat in CATEGORY_ORDER:
        sub = q[q["category"] == cat]
        if sub.empty:
            continue
        labels.append(CATEGORY_LABELS[cat])
        means.append(sub["n_used"].mean())
        sds.append(sub["n_used"].std(ddof=1))
    _plot_q_simple(q, labels, means, sds,
                   title="Q3 — n_used by category (mean ± SD across subjects)",
                   out_path=FIG_DIR / "Q3_nused_by_category.png")


def plot_q4(df):
    q = get_question(df, "Q4")
    _plot_q_grouped(
        q,
        group_col="category", group_order=CATEGORY_ORDER,
        inner_col="duration", inner_order=DURATION_ORDER,
        title="Q4 — n_used by category × duration (mean ± SD across subjects)",
        out_path=FIG_DIR / "Q4_nused_by_category_duration.png",
    )


def plot_q5(df):
    q = get_question(df, "Q5")
    _plot_q_grouped(
        q,
        group_col="category", group_order=CATEGORY_ORDER,
        inner_col="relevance", inner_order=RELEVANCE_ORDER,
        title="Q5 — n_used by category × relevance (mean ± SD across subjects)",
        out_path=FIG_DIR / "Q5_nused_by_category_relevance.png",
    )


def plot_q6(df):
    """
    Q6 has 4 categories × 3 durations × 3 relevances = 36 conditions.
    We split into 4 subplots (one per category). Within each, 3 groups
    (duration) × 3 bars (relevance).
    """
    q = get_question(df, "Q6")
    if q.empty:
        print("  Q6 empty — skipping")
        return

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey=True)
    axes = axes.flatten()

    for ax, cat in zip(axes, CATEGORY_ORDER):
        sub_cat = q[q["category"] == cat]

        n_groups = len(DURATION_ORDER)
        n_inner = len(RELEVANCE_ORDER)
        width = 0.8 / n_inner
        palette = sns.color_palette("colorblind", n_colors=n_inner)

        for j, rel in enumerate(RELEVANCE_ORDER):
            means, sds, positions = [], [], []
            for i, dur in enumerate(DURATION_ORDER):
                s = sub_cat[
                    (sub_cat["duration"] == dur) &
                    (sub_cat["relevance"] == rel)
                ]
                if s.empty:
                    continue
                means.append(s["n_used"].mean())
                sds.append(s["n_used"].std(ddof=1))
                positions.append(i + (j - (n_inner - 1) / 2) * width)
            ax.bar(positions, means, width=width, yerr=sds, capsize=2,
                   color=palette[j], edgecolor="black", linewidth=0.5,
                   label=rel)

        ax.set_xticks(range(n_groups))
        ax.set_xticklabels([f"{d} ms" for d in DURATION_ORDER])
        ax.set_title(CATEGORY_LABELS[cat])
        ax.set_ylabel("n_used")
        ax.legend(title="relevance", fontsize=8, ncol=3, loc="best")

    fig.suptitle("Q6 — n_used by category × duration × relevance "
                 "(mean ± SD across subjects)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_path = FIG_DIR / "Q6_nused_by_category_duration_relevance.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {out_path.name}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("N_USED PER QUESTION — bar plots (mean ± SD across subjects)")
    print("=" * 70)
    print(f"Input : {INPUT_CSV}")
    print(f"Output: {FIG_DIR}")

    df = load_table()
    print(f"Loaded {len(df)} rows | "
          f"questions: {sorted(df['question'].unique())} | "
          f"subjects: {df['subject'].nunique()}")

    print("\nGenerating plots...")
    plot_q1(df)
    plot_q2(df)
    plot_q3(df)
    plot_q4(df)
    plot_q5(df)
    plot_q6(df)

    print()
    print("=" * 70)
    print("Done.")
    print("=" * 70)
# %%
# %%
