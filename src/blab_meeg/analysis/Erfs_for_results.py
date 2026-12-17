# %%
"""
Phase 2 — ERP analysis (gradiometers) + Grand Average.

Flow:
  1) PER SUBJECT — process_subject() writes report/fif/csv/trials
     and returns only lightweight metadata (paths + counts).
  2) GROUP — grand_average() re-reads .fif from disk, one at a time,
     computes per-subject curves and aggregates into mean ± SEM
     across subjects.

Stage selection via RUN_STAGE1 / RUN_STAGE2 flags.

Steps:
  1. epoch.average         → butterfly (all sensors)
  2. Global response       → mean ERF + RMS, separate plots
  3. Category              → RMS by category (−100 to 500 ms)
  4. Duration              → RMS per duration (500/1000/1500, onset/offset)
  5. Relevance             → RMS by relevance (0–2000 ms)
  5b. Orientation          → RMS by orientation (−200 to 2000 ms)
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import gc
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import mne
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------
# Project modules
# ---------------------------------------------------------
sys.path.append(str(Path(__file__).resolve().parent.parent))

from utils.paths import create_output_folders

sns.set_theme(style="whitegrid", context="notebook")

# ============================================================
# 1. CONFIG
# ============================================================
METHOD = "grad"
PHASE_NAME = "Phase2"
FACTORS = ["category", "relevance", "duration", "orientation"]
SCALE = 1e13  # fT/cm

PRE_STIM = -0.1   # s
POST_STIM = 0.5   # s

INROOT = Path("/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE")
OUTROOT = INROOT.parent / f"{INROOT.name}_OUTPUT"

# --- Stage selection ---
RUN_STAGE1 = False    # True = process subjects; False = skip to group
RUN_STAGE2 = True     # True = compute group;   False = subjects only

# --- Subject selection ---
SUBJECTS = None       # None = auto-detect CA*/CB* under OUTROOT
START_FROM = None     # e.g. "CA132"
RUN_ONLY = None       # e.g. ["CA124", "CA140"]


# ============================================================
# 2. SUBJECT SELECTION
# ============================================================
def resolve_subjects():
    if SUBJECTS is not None:
        subs = list(SUBJECTS)
    else:
        subs = sorted(
            p.name for p in OUTROOT.iterdir()
            if p.is_dir() and p.name.startswith(("CA", "CB"))
        )
    if RUN_ONLY is not None:
        subs = [s for s in subs if s in RUN_ONLY]
    if START_FROM is not None:
        if START_FROM not in subs:
            raise ValueError(f"{START_FROM} not found in {subs}")
        subs = subs[subs.index(START_FROM):]
    return subs


# ============================================================
# 3. HELPERS
# ============================================================
def load_phase2_epochs(subject, out_paths):
    path = (out_paths["phase2_epochs"]
            / f"{subject}_04_epochs_{METHOD}_{PHASE_NAME}_epo.fif")
    if not path.exists():
        raise FileNotFoundError(path)
    return mne.read_epochs(path, preload=True, verbose=False)


def rms_of(evoked):
    """RMS across channels (1D time series)."""
    return np.sqrt((evoked.data ** 2).mean(axis=0))


def mean_across_channels(evoked):
    """Mean across channels (1D time series)."""
    return evoked.data.mean(axis=0)


def rejection_stats(epochs):
    total = len(epochs.drop_log)
    n_rej = sum(1 for entry in epochs.drop_log if len(entry) > 0)
    n_kept = len(epochs)
    pct = (100.0 * n_rej / total) if total else 0.0
    return {"n_total": total, "n_rejected": n_rej,
            "n_kept": n_kept, "pct_rejected": pct}


def trial_table(epochs, subject):
    md = epochs.metadata.copy()
    cols = [c for c in ["category", "duration", "relevance", "orientation"]
            if c in md.columns]
    counts = md.groupby(cols, observed=True).size().reset_index(name="n_trials")
    counts.insert(0, "subject", subject)
    return counts


def counts_table(epochs):
    """Single combined counts table across all factors."""
    rows = []
    for f in FACTORS:
        if f not in epochs.metadata.columns:
            continue
        vc = epochs.metadata[f].value_counts()
        for lvl, n in vc.items():
            rows.append({"Factor": f, "Level": str(lvl), "N_epochs": int(n)})
    return pd.DataFrame(rows)


def collect_evokeds(epochs, factor):
    if factor not in epochs.metadata.columns:
        return {}
    out = {}
    for lvl in epochs.metadata[factor].dropna().unique().tolist():
        sub = epochs[f"{factor} == '{lvl}'"]
        if len(sub) > 0:
            out[str(lvl)] = sub.average()
    return out


def safe_name(x):
    return str(x).replace("/", "-").replace(" ", "_")


def _add_baseline(ax, label="baseline"):
    ax.axhline(0, color="gray", ls=":", lw=1.0, alpha=0.8, label=label)


def _extract_number(lvl):
    try:
        return float(lvl)
    except (ValueError, TypeError):
        m = re.search(r"(\d+\.?\d*)", str(lvl))
        return float(m.group(1)) if m else None


def _duration_sort_key(lvl):
    v = _extract_number(lvl)
    if v is None:
        return (1, str(lvl))
    return (0, v)


def _duration_offset_ms(lvl):
    v = _extract_number(lvl)
    if v is None:
        return None
    return v * 1000 if v < 10 else v


# ============================================================
# 4. PER-SUBJECT FIGURES
# ============================================================
def fig_step1(evoked, subject, tmax=0.5):
    """Step 1 — butterfly, all sensors, 0–500 ms."""
    ev = evoked.copy().crop(0, tmax)
    return ev.plot(spatial_colors=True, show=False,
                   titles=f"{subject} — Evoked (0–{int(tmax*1000)} ms)")


def fig_step2_erf(evoked, subject, tmin=PRE_STIM, tmax=POST_STIM):
    """Step 2a — global mean ERF (single line)."""
    ev = evoked.copy().crop(tmin, tmax)
    t = ev.times
    erf = mean_across_channels(ev) * SCALE

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(t * 1000, erf, color="black", lw=1.5, label="mean ERF")
    _add_baseline(ax)
    ax.axvline(0, color="k", ls="--", alpha=0.6, label="stimulus onset")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Amplitude (fT/cm) — mean across channels")
    ax.set_title(f"{subject} — Global mean ERF "
                 f"({int(tmin*1000)}–{int(tmax*1000)} ms)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_step2_rms(evoked, subject, tmin=PRE_STIM, tmax=POST_STIM):
    """Step 2b — global RMS (single line)."""
    ev = evoked.copy().crop(tmin, tmax)
    t = ev.times
    rms = rms_of(ev) * SCALE

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(t * 1000, rms, color="tab:blue", lw=1.5, label="RMS")
    _add_baseline(ax)
    ax.axvline(0, color="k", ls="--", alpha=0.6, label="stimulus onset")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("RMS (fT/cm)")
    ax.set_title(f"{subject} — Global RMS "
                 f"({int(tmin*1000)}–{int(tmax*1000)} ms)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_step3(epochs, subject, factor="category",
              tmin=PRE_STIM, tmax=POST_STIM):
    """Step 3 — RMS by category, single line per level."""
    evk = collect_evokeds(epochs, factor)
    if not evk:
        return None
    rows = []
    for lvl, ev in evk.items():
        ev_c = ev.copy().crop(tmin, tmax)
        rows.append(pd.DataFrame({
            "time_ms": ev_c.times * 1000,
            "rms": rms_of(ev_c) * SCALE,
            "condition": str(lvl),
        }))
    df = pd.concat(rows, ignore_index=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.lineplot(data=df, x="time_ms", y="rms",
                 hue="condition", errorbar=None, ax=ax)
    _add_baseline(ax)
    ax.axvline(0, color="k", ls="--", alpha=0.6, label="stimulus onset")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("RMS (fT/cm)")
    ax.set_title(f"{subject} — RMS by {factor} "
                 f"({int(tmin*1000)}–{int(tmax*1000)} ms)")
    ax.legend(title=factor, fontsize=8)
    fig.tight_layout()
    return fig


def fig_step4(epochs, subject, factor="duration"):
    """Step 4 — RMS per duration, ordered 500 / 1000 / 1500, onset/offset."""
    levels = sorted(
        epochs.metadata[factor].dropna().unique().tolist(),
        key=_duration_sort_key,
    )
    if not levels:
        return None
    fig, axes = plt.subplots(1, len(levels), figsize=(5 * len(levels), 4),
                             sharey=True, squeeze=False)
    axes = axes[0]
    for ax, lvl in zip(axes, levels):
        sub = epochs[f"{factor} == '{lvl}'"]
        if len(sub) == 0:
            continue
        ev = sub.average()
        ax.plot(ev.times * 1000, rms_of(ev) * SCALE, color="black", lw=1.4)
        _add_baseline(ax)
        ax.axvline(0, color="forestgreen", ls="--", alpha=0.8, label="onset")

        off_ms = _duration_offset_ms(lvl)
        if off_ms is not None:
            ax.axvline(off_ms, color="crimson", ls="--", alpha=0.8,
                       label="offset")

        ax.set_title(f"{factor} = {lvl}")
        ax.set_xlabel("Time (ms)")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("RMS (fT/cm)")
    fig.suptitle(f"{subject} — Duration effect (RMS)")
    fig.tight_layout()
    return fig


def fig_step5(epochs, subject, factor="relevance"):
    """Step 5 — RMS by relevance, 0–2000 ms."""
    levels = sorted(epochs.metadata[factor].dropna().unique().tolist())
    rows = []
    for lvl in levels:
        sub = epochs[f"{factor} == '{lvl}'"]
        if len(sub) == 0:
            continue
        ev = sub.average()
        rows.append(pd.DataFrame({
            "time_ms": ev.times * 1000,
            "rms": rms_of(ev) * SCALE,
            "condition": str(lvl),
        }))
    if not rows:
        return None
    df = pd.concat(rows, ignore_index=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.lineplot(data=df, x="time_ms", y="rms",
                 hue="condition", errorbar=None, ax=ax)
    _add_baseline(ax)
    ax.axvline(0, color="k", ls="--", alpha=0.6, label="stimulus onset")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("RMS (fT/cm)")
    ax.set_title(f"{subject} — Relevance (RMS, 0–2000 ms)")
    ax.legend(title=factor, fontsize=8)
    fig.tight_layout()
    return fig


def fig_step5b(epochs, subject, factor="orientation",
               tmin=-0.2, tmax=2.0):
    """Step 5b — RMS by orientation, −200 to 2000 ms."""
    if factor not in epochs.metadata.columns:
        return None
    levels = sorted(epochs.metadata[factor].dropna().unique().tolist())
    rows = []
    for lvl in levels:
        sub = epochs[f"{factor} == '{lvl}'"]
        if len(sub) == 0:
            continue
        ev = sub.average().crop(tmin, tmax)
        rows.append(pd.DataFrame({
            "time_ms": ev.times * 1000,
            "rms": rms_of(ev) * SCALE,
            "condition": str(lvl),
        }))
    if not rows:
        return None
    df = pd.concat(rows, ignore_index=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.lineplot(data=df, x="time_ms", y="rms",
                 hue="condition", errorbar=None, ax=ax)
    _add_baseline(ax)
    ax.axvline(0, color="k", ls="--", alpha=0.6, label="stimulus onset")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("RMS (fT/cm)")
    ax.set_title(f"{subject} — Orientation (RMS, "
                 f"{int(tmin*1000)}–{int(tmax*1000)} ms)")
    ax.legend(title=factor, fontsize=8)
    fig.tight_layout()
    return fig


# ============================================================
# 5. PROCESS SUBJECT
# ============================================================
def process_subject(subject):
    """
    Stage 1 — everything for one subject.
    Writes to disk (report, fif, csv, trials, meta) and returns
    ONLY a lightweight metadata dict — never Evoked/arrays.
    """
    print(f"\n{'='*60}\n{subject}\n{'='*60}")
    out_paths = create_output_folders(subject=subject)
    epochs = load_phase2_epochs(subject, out_paths)
    print(f"  Epochs: {len(epochs)}  |  channels: {epochs.info['nchan']}")

    report_dir = out_paths["phase2_reports"]
    figs_dir   = report_dir / "figs"
    evoked_dir = report_dir / "evoked"
    curves_dir = report_dir / "curves"
    for d in (figs_dir, evoked_dir, curves_dir):
        d.mkdir(parents=True, exist_ok=True)

    report = mne.Report(title=f"{subject} — Phase 2 (grad)")

    # --- Single combined counts table ---
    counts_df = counts_table(epochs)
    report.add_html(counts_df.to_html(index=False),
                    title="Epoch counts by factor")

    # --- Rejections ---
    rej = rejection_stats(epochs)
    report.add_html(
        f"<p><b>Total epochs:</b> {rej['n_total']}<br>"
        f"<b>Rejected:</b> {rej['n_rejected']} "
        f"({rej['pct_rejected']:.1f}%)<br>"
        f"<b>Kept:</b> {rej['n_kept']}</p>",
        title="Rejections",
    )

    # --- Step 1: butterfly ---
    evoked_all = epochs.average()
    fig1 = fig_step1(evoked_all, subject, tmax=POST_STIM)
    fig1.savefig(figs_dir / "01_epoch_average.png", dpi=120, bbox_inches="tight")
    report.add_figure(fig1, title="1. epoch.average (signal per sensor, 500 ms)")
    plt.close(fig1)

    # --- Step 2a: global mean ERF ---
    fig2a = fig_step2_erf(evoked_all, subject, tmin=PRE_STIM, tmax=POST_STIM)
    fig2a.savefig(figs_dir / "02a_global_mean_ERF.png", dpi=120, bbox_inches="tight")
    report.add_figure(fig2a, title="2a. Global mean ERF (500 ms)")
    plt.close(fig2a)

    # --- Step 2b: global RMS ---
    fig2b = fig_step2_rms(evoked_all, subject, tmin=PRE_STIM, tmax=POST_STIM)
    fig2b.savefig(figs_dir / "02b_global_RMS.png", dpi=120, bbox_inches="tight")
    report.add_figure(fig2b, title="2b. Global RMS (500 ms)")
    plt.close(fig2b)

    # --- Step 3: RMS by category ---
    fig3 = fig_step3(epochs, subject, "category",
                     tmin=PRE_STIM, tmax=POST_STIM)
    if fig3 is not None:
        fig3.savefig(figs_dir / "03_category_RMS.png", dpi=120, bbox_inches="tight")
        report.add_figure(fig3, title="3. Category — RMS (500 ms)")
        plt.close(fig3)

    # --- Step 4: RMS by duration ---
    fig4 = fig_step4(epochs, subject, "duration")
    if fig4 is not None:
        fig4.savefig(figs_dir / "04_duration_RMS.png", dpi=120, bbox_inches="tight")
        report.add_figure(fig4, title="4. Duration — RMS (onset/offset)")
        plt.close(fig4)

    # --- Step 5: RMS by relevance ---
    fig5 = fig_step5(epochs, subject, "relevance")
    if fig5 is not None:
        fig5.savefig(figs_dir / "05_relevance_RMS.png", dpi=120, bbox_inches="tight")
        report.add_figure(fig5, title="5. Relevance — RMS (0–2000 ms)")
        plt.close(fig5)

    # --- Step 5b: RMS by orientation ---
    fig5b = fig_step5b(epochs, subject, "orientation", tmin=-0.2, tmax=2.0)
    if fig5b is not None:
        fig5b.savefig(figs_dir / "05b_orientation_RMS.png",
                      dpi=120, bbox_inches="tight")
        report.add_figure(fig5b, title="5b. Orientation — RMS (−200 to 2000 ms)")
        plt.close(fig5b)

    # --- Save report ---
    report.save(report_dir / f"{subject}_report.html",
                overwrite=True, open_browser=False)
    print(f"  Report: {report_dir / f'{subject}_report.html'}")

    # --- Save global evoked (no factor split) for group Step 1/2 ---
    global_fif = evoked_dir / "global_ave.fif"
    mne.write_evokeds(global_fif, evoked_all, overwrite=True)

    # --- Save full Evoked + CSV curves per factor/level ---
    subject_evoked_paths = {}

    for f in FACTORS:
        if f not in epochs.metadata.columns:
            continue
        subject_evoked_paths[f] = {}
        for lvl in epochs.metadata[f].dropna().unique().tolist():
            sub = epochs[f"{f} == '{lvl}'"]
            if len(sub) == 0:
                continue
            lvl_safe = safe_name(lvl)

            ev = sub.average()

            # (a) Full Evoked (all channels) → .fif
            fif_path = evoked_dir / f"{f}_{lvl_safe}_ave.fif"
            mne.write_evokeds(fif_path, ev, overwrite=True)
            subject_evoked_paths[f][str(lvl)] = fif_path

            # (b) CSV: mean across channels + RMS
            df = pd.DataFrame({
                "time_s": ev.times,
                "time_ms": ev.times * 1000,
                "mean_across_channels": mean_across_channels(ev) * SCALE,
                "rms_across_channels":  rms_of(ev) * SCALE,
            })
            df.to_csv(curves_dir / f"{f}_{lvl_safe}_curves.csv", index=False)

            del ev

    # --- Trial table ---
    trials = trial_table(epochs, subject)
    trials.to_csv(report_dir / f"{subject}_trial_counts.csv", index=False)

    # --- Small meta.json for Stage 2 rebuild ---
    meta_path = report_dir / "meta.json"
    with open(meta_path, "w") as fh:
        json.dump({
            "subject": subject,
            "rejection": rej,
            "global_evoked": str(global_fif),
        }, fh, indent=2)

    # --- Cleanup ---
    del epochs, evoked_all
    gc.collect()

    return {
        "subject": subject,
        "rejection": rej,
        "trials": trials,
        "evoked_paths": subject_evoked_paths,
        "global_evoked": global_fif,
    }


# ============================================================
# 6. REBUILD all_data FROM DISK (when RUN_STAGE1=False)
# ============================================================
def rebuild_all_data_from_disk(subjects):
    """Reconstruct lightweight dict per subject from what's on disk."""
    all_data = []
    for s in subjects:
        out_paths = create_output_folders(subject=s)
        report_dir = out_paths["phase2_reports"]
        evoked_dir = report_dir / "evoked"

        meta_path = report_dir / "meta.json"
        if not meta_path.exists():
            print(f"  [{s}] no meta.json — skipped (run Stage 1 first)")
            continue
        with open(meta_path) as fh:
            meta = json.load(fh)

        evoked_paths = {}
        for fif in sorted(evoked_dir.glob("*_ave.fif")):
            stem = fif.stem
            if stem == "global_ave":
                continue
            body = stem[:-len("_ave")]
            for f in FACTORS:
                prefix = f"{f}_"
                if body.startswith(prefix):
                    lvl = body[len(prefix):]
                    evoked_paths.setdefault(f, {})[lvl] = fif
                    break

        trials_path = report_dir / f"{s}_trial_counts.csv"
        trials = pd.read_csv(trials_path) if trials_path.exists() else None

        all_data.append({
            "subject": s,
            "rejection": meta.get("rejection"),
            "trials": trials,
            "evoked_paths": evoked_paths,
            "global_evoked": Path(meta["global_evoked"]),
        })
    print(f"  Rebuilt {len(all_data)} subjects from disk.")
    return all_data


# ============================================================
# 7. GRAND AVERAGE — read from disk, one evoked at a time
# ============================================================
def _read_evoked(path):
    return mne.read_evokeds(str(path), verbose=False)[0]


def _subject_curves(paths):
    """Returns times, stack of mean-across-ch, stack of RMS-across-ch."""
    means, rmss, times = [], [], None
    for p in paths:
        ev = _read_evoked(p)
        if times is None:
            times = ev.times
        means.append(mean_across_channels(ev))
        rmss.append(rms_of(ev))
        del ev
    return times, np.stack(means, axis=0), np.stack(rmss, axis=0)


def _aggregate(means_stack, rmss_stack, times):
    n = means_stack.shape[0]
    return {
        "times": times,
        "erf_mean": means_stack.mean(axis=0),
        "erf_sem":  means_stack.std(axis=0, ddof=1) / np.sqrt(n),
        "rms_mean": rmss_stack.mean(axis=0),
        "rms_sem":  rmss_stack.std(axis=0, ddof=1) / np.sqrt(n),
        "n_subj": n,
    }


def grand_average(subject_data):
    """Stage 2 — group per factor/level."""
    ga = {}
    for factor in FACTORS:
        ga[factor] = {}
        levels = set()
        for d in subject_data:
            levels.update(d["evoked_paths"].get(factor, {}).keys())

        for lvl in levels:
            paths = [d["evoked_paths"][factor][lvl]
                     for d in subject_data
                     if lvl in d["evoked_paths"].get(factor, {})]
            if len(paths) < 2:
                continue
            times, means_stack, rmss_stack = _subject_curves(paths)
            ga[factor][lvl] = _aggregate(means_stack, rmss_stack, times)
    return ga


def grand_average_global(subject_data):
    """Stage 2 — group global (no factor split)."""
    paths = [d["global_evoked"] for d in subject_data if d.get("global_evoked")]
    if len(paths) < 2:
        return None
    times, means_stack, rmss_stack = _subject_curves(paths)
    return _aggregate(means_stack, rmss_stack, times)


def grand_average_full(subject_data):
    """
    Stage 2 — full grand average Evoked (all channels preserved),
    built with mne.grand_average so we can plot a butterfly like
    the per-subject Step 1.
    """
    paths = [d["global_evoked"] for d in subject_data if d.get("global_evoked")]
    if len(paths) < 2:
        return None
    evokeds = [mne.read_evokeds(str(p), verbose=False)[0] for p in paths]
    ga_evoked = mne.grand_average(evokeds, drop_bads=True)
    del evokeds
    return ga_evoked


# ============================================================
# 8. GROUP FIGURES
# ============================================================
def _band(ax, t_ms, mean, sem, color, label):
    ax.plot(t_ms, mean, color=color, lw=1.6, label=label)
    ax.fill_between(t_ms, mean - sem, mean + sem, color=color, alpha=0.20)


def group_fig_step1(ga_evoked, tmax=0.5):
    """Group step 1 — butterfly of the grand-average evoked."""
    if ga_evoked is None:
        return None
    ev = ga_evoked.copy().crop(0, tmax)
    return ev.plot(spatial_colors=True, show=False,
                   titles=f"Group — Grand-average butterfly")


def group_fig_step2_erf(ga_global, tmin=PRE_STIM, tmax=POST_STIM):
    """Group step 2a — global mean ERF with SEM band."""
    if ga_global is None:
        return None
    t = ga_global["times"]
    m = (t >= tmin) & (t <= tmax)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    _band(ax, t[m] * 1000,
          ga_global["erf_mean"][m] * SCALE,
          ga_global["erf_sem"][m] * SCALE,
          "black", f"mean ERF (n={ga_global['n_subj']})")
    _add_baseline(ax)
    ax.axvline(0, color="k", ls="--", alpha=0.6, label="stimulus onset")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Amplitude (fT/cm) — mean across channels")
    ax.set_title(f"Group — Global mean ERF "
                 f"({int(tmin*1000)}–{int(tmax*1000)} ms, "
                 f"mean ± SEM across subjects)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def group_fig_step2_rms(ga_global, tmin=PRE_STIM, tmax=POST_STIM):
    """Group step 2b — global RMS with SEM band."""
    if ga_global is None:
        return None
    t = ga_global["times"]
    m = (t >= tmin) & (t <= tmax)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    _band(ax, t[m] * 1000,
          ga_global["rms_mean"][m] * SCALE,
          ga_global["rms_sem"][m] * SCALE,
          "tab:blue", f"RMS (n={ga_global['n_subj']})")
    _add_baseline(ax)
    ax.axvline(0, color="k", ls="--", alpha=0.6, label="stimulus onset")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("RMS (fT/cm)")
    ax.set_title(f"Group — Global RMS "
                 f"({int(tmin*1000)}–{int(tmax*1000)} ms, "
                 f"mean ± SEM across subjects)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def group_fig_rms_by_factor(ga, factor, tmin=PRE_STIM, tmax=POST_STIM):
    """Group — RMS by factor level with SEM bands."""
    levels = sorted(ga[factor].keys())
    if not levels:
        return None
    fig, ax = plt.subplots(figsize=(11, 5))
    palette = sns.color_palette("colorblind", n_colors=len(levels))
    for lvl, color in zip(levels, palette):
        d = ga[factor][lvl]
        t = d["times"]
        m = (t >= tmin) & (t <= tmax)
        _band(ax, t[m] * 1000, d["rms_mean"][m] * SCALE,
              d["rms_sem"][m] * SCALE, color, f"{lvl} (n={d['n_subj']})")
    _add_baseline(ax)
    ax.axvline(0, color="k", ls="--", alpha=0.6, label="stimulus onset")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("RMS (fT/cm)")
    ax.set_title(f"Group — RMS by {factor} "
                 f"({int(tmin*1000)}–{int(tmax*1000)} ms, "
                 f"mean ± SEM across subjects)")
    ax.legend(title=factor, fontsize=8)
    fig.tight_layout()
    return fig


def group_fig_rms_by_duration(ga, factor="duration"):
    levels = sorted(ga[factor].keys(), key=_duration_sort_key)
    if not levels:
        return None
    fig, axes = plt.subplots(1, len(levels), figsize=(5 * len(levels), 4),
                             sharey=True, squeeze=False)
    axes = axes[0]
    for ax, lvl in zip(axes, levels):
        d = ga[factor][lvl]
        t = d["times"]
        _band(ax, t * 1000, d["rms_mean"] * SCALE, d["rms_sem"] * SCALE,
              "black", f"{lvl} (n={d['n_subj']})")
        _add_baseline(ax)
        ax.axvline(0, color="forestgreen", ls="--", alpha=0.8, label="onset")

        off_ms = _duration_offset_ms(lvl)
        if off_ms is not None:
            ax.axvline(off_ms, color="crimson", ls="--", alpha=0.8,
                       label="offset")

        ax.set_title(f"{factor} = {lvl}")
        ax.set_xlabel("Time (ms)")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("RMS (fT/cm)")
    fig.suptitle("Group — Duration effect (RMS, mean ± SEM across subjects)")
    fig.tight_layout()
    return fig


# ============================================================
# 9. STAGE 2 — GROUP
# ============================================================
def run_group_stage(all_data):
    group_dir     = OUTROOT / "Cohort_Results" / "Group_Data_Files"
    group_figs    = OUTROOT / "Cohort_Results" / "Figures"
    group_tables  = OUTROOT / "Cohort_Results" / "Group_Tables"
    group_reports = OUTROOT / "Cohort_Results" / "Group_Reports"
    for d in (group_dir, group_figs, group_tables, group_reports):
        d.mkdir(parents=True, exist_ok=True)

    # --- Clean old group figures (commented while debugging) ---
    # for old_png in group_figs.glob("group_step*.png"):
    #     old_png.unlink()

    # --- Tables ---
    summary = pd.DataFrame([{
        "subject": d["subject"],
        "n_total": d["rejection"]["n_total"],
        "n_rejected": d["rejection"]["n_rejected"],
        "n_kept": d["rejection"]["n_kept"],
        "pct_rejected": d["rejection"]["pct_rejected"],
    } for d in all_data if d.get("rejection") is not None])
    summary.to_csv(group_tables / "summary_rejections.csv", index=False)

    trials_all = pd.concat(
        [d["trials"] for d in all_data if d.get("trials") is not None],
        ignore_index=True,
    )
    trials_all.to_csv(group_tables / "trial_counts_all_subjects.csv", index=False)

    group_cols = [c for c in ["category", "duration", "relevance", "orientation"]
                  if c in trials_all.columns]
    grp = (trials_all
           .groupby(group_cols, observed=True)["n_trials"]
           .agg(["mean", "std", "min", "max", "count"])
           .reset_index())
    grp.to_csv(group_tables / "trial_counts_summary.csv", index=False)

    # --- Grand averages ---
    print("\nComputing grand averages...")
    ga = grand_average(all_data)
    ga_global = grand_average_global(all_data)
    ga_evoked_butterfly = grand_average_full(all_data)

    # --- Group figures ---
    figs_to_save = [
        ("group_step2a_global_ERF",
         group_fig_step2_erf(ga_global, PRE_STIM, POST_STIM)),
        ("group_step2b_global_RMS",
         group_fig_step2_rms(ga_global, PRE_STIM, POST_STIM)),
        ("group_step3_category_rms",
         group_fig_rms_by_factor(ga, "category", -0.1, 0.5)),
        ("group_step4_duration",
         group_fig_rms_by_duration(ga, "duration")),
        ("group_step5_relevance",
         group_fig_rms_by_factor(ga, "relevance", 0.0, 2.0)),
        ("group_step5b_orientation",
         group_fig_rms_by_factor(ga, "orientation", -0.2, 2.0)),
    ]
    for name, fig in figs_to_save:
        if fig is not None:
            fig.savefig(group_figs / f"{name}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

    # --- Group Step 1 (butterfly) ---
    fig1g = group_fig_step1(ga_evoked_butterfly, tmax=POST_STIM)
    if fig1g is not None:
        fig1g.savefig(group_figs / "group_step1_butterfly.png",
                      dpi=150, bbox_inches="tight")
        plt.close(fig1g)

    # --- GA curves (mean ± SEM) as CSV ---
    ga_csv_dir = group_dir / "GA_curves"
    ga_csv_dir.mkdir(exist_ok=True)
    for factor, levels in ga.items():
        for lvl, d in levels.items():
            df = pd.DataFrame({
                "time_s":   d["times"],
                "time_ms":  d["times"] * 1000,
                "erf_mean": d["erf_mean"] * SCALE,
                "erf_sem":  d["erf_sem"]  * SCALE,
                "rms_mean": d["rms_mean"] * SCALE,
                "rms_sem":  d["rms_sem"]  * SCALE,
                "n_subj":   d["n_subj"],
            })
            df.to_csv(ga_csv_dir / f"GA_{factor}_{safe_name(lvl)}.csv",
                      index=False)

    if ga_global is not None:
        pd.DataFrame({
            "time_s":   ga_global["times"],
            "time_ms":  ga_global["times"] * 1000,
            "erf_mean": ga_global["erf_mean"] * SCALE,
            "erf_sem":  ga_global["erf_sem"]  * SCALE,
            "rms_mean": ga_global["rms_mean"] * SCALE,
            "rms_sem":  ga_global["rms_sem"]  * SCALE,
            "n_subj":   ga_global["n_subj"],
        }).to_csv(ga_csv_dir / "GA_global.csv", index=False)

    # ========================================================
    # GROUP REPORT
    # ========================================================
    print("\nBuilding group report...")
    grp_report = mne.Report(
        title=f"Group — Phase 2 ({METHOD}) — {len(all_data)} subjects"
    )

    n_subj = len(all_data)
    subj_list = ", ".join(d["subject"] for d in all_data)
    grp_report.add_html(
        f"<p><b>Subjects (n={n_subj}):</b> {subj_list}</p>"
        f"<p><b>Method:</b> {METHOD}<br>"
        f"<b>Phase:</b> {PHASE_NAME}<br>"
        f"<b>Dispersion:</b> SEM across subjects</p>",
        title="Overview",
    )

    grp_report.add_html(summary.to_html(index=False),
                        title="Rejections (per subject)")

    grp_report.add_html(grp.to_html(index=False),
                        title="Trial counts (mean ± SD across subjects)")

    titles = {
        "group_step1_butterfly":
            "1. Grand-average butterfly (group, 0–500 ms)",
        "group_step2a_global_ERF":
            "2a. Global mean ERF (group, −100 to 500 ms)",
        "group_step2b_global_RMS":
            "2b. Global RMS (group, −100 to 500 ms)",
        "group_step3_category_rms":
            "3. Category — RMS (group, −100 to 500 ms)",
        "group_step4_duration":
            "4. Duration — RMS (group, onset/offset)",
        "group_step5_relevance":
            "5. Relevance — RMS (group, 0–2000 ms)",
        "group_step5b_orientation":
            "5b. Orientation — RMS (group, −200 to 2000 ms)",
    }

    # Order in the report
    ordered_names = [
        "group_step1_butterfly",
        "group_step2a_global_ERF",
        "group_step2b_global_RMS",
        "group_step3_category_rms",
        "group_step4_duration",
        "group_step5_relevance",
        "group_step5b_orientation",
    ]
    for name in ordered_names:
        png = group_figs / f"{name}.png"
        if png.exists():
            grp_report.add_image(png, title=titles.get(name, name))

    grp_report_path = group_reports / f"Group_{PHASE_NAME}_{METHOD}_report.html"
    grp_report.save(grp_report_path, overwrite=True, open_browser=False)
    print(f"  Group report: {grp_report_path}")

#%%
# ============================================================
# 10. MAIN
# ============================================================
if __name__ == "__main__":

    subjects = resolve_subjects()
    print(f"Subjects to run ({len(subjects)}): {subjects}")

    # --- STAGE 1 — PER SUBJECT ---
    if RUN_STAGE1:
        all_data = [process_subject(s) for s in subjects]
    else:
        print("RUN_STAGE1=False — rebuilding state from disk.")
        all_data = rebuild_all_data_from_disk(subjects)
        if not all_data:
            raise RuntimeError(
                "No subjects found on disk. Run with RUN_STAGE1=True first."
            )

    # --- STAGE 2 — GROUP ---
    if not RUN_STAGE2:
        print("\nRUN_STAGE2=False — skipping group analysis.")
    else:
        run_group_stage(all_data)
        print(f"\nAll done. Outputs in: {OUTROOT}")
# %%
# ============================================================
# Q5_1 — RMS by relevance, split by duration
# (descriptive; no decoder, no direction inference)
# ============================================================

def fig_q5_1_per_duration(epochs, subject, duration_lvl,
                          tmin=None, tmax=None):
    """
    One figure: RMS by relevance for a fixed duration.
    Reuses per-subject epochs; filters duration == duration_lvl,
    then splits by relevance.
    """
    if "duration" not in epochs.metadata.columns:
        return None
    if "relevance" not in epochs.metadata.columns:
        return None

    sub_dur = epochs[f"duration == '{duration_lvl}'"]
    if len(sub_dur) == 0:
        return None

    levels_rel = sorted(sub_dur.metadata["relevance"].dropna().unique().tolist())
    if len(levels_rel) < 2:
        return None

    rows = []
    for lvl in levels_rel:
        sub = sub_dur[f"relevance == '{lvl}'"]
        if len(sub) == 0:
            continue
        ev = sub.average().crop(tmin, tmax)
        rows.append(pd.DataFrame({
            "time_ms":   ev.times * 1000,
            "rms":       rms_of(ev) * SCALE,
            "relevance": str(lvl),
        }))

    if not rows:
        return None
    df = pd.concat(rows, ignore_index=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.lineplot(data=df, x="time_ms", y="rms",
                 hue="relevance", errorbar=None, ax=ax)
    _add_baseline(ax)
    ax.axvline(0, color="k", ls="--", alpha=0.6, label="stimulus onset")

    off_ms = _duration_offset_ms(duration_lvl)
    if off_ms is not None:
        ax.axvline(off_ms, color="crimson", ls="--", alpha=0.8, label="offset")

    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("RMS (fT/cm)")
    ax.set_title(f"{subject} — RMS by relevance | duration = {duration_lvl}")
    ax.legend(title="relevance", fontsize=8)
    fig.tight_layout()
    return fig


def process_subject_q5_1(subject):
    """
    Standalone pass for Q5_1:
      - loads the same Phase2 epochs
      - produces ONE figure per duration level
      - saves only those 3 figures (per subject) into
        <report_dir>/figs/q5_1/
    Nothing else is written.
    """
    out_paths  = create_output_folders(subject=subject)
    epochs     = load_phase2_epochs(subject, out_paths)
    report_dir = out_paths["phase2_reports"]
    q51_dir    = report_dir / "figs" / "q5_1"
    q51_dir.mkdir(parents=True, exist_ok=True)

    if "duration" not in epochs.metadata.columns:
        print(f"  [{subject}] no 'duration' in metadata — skipping Q5_1")
        del epochs
        return

    durations = sorted(
        epochs.metadata["duration"].dropna().unique().tolist(),
        key=_duration_sort_key,
    )

    for dur in durations:
        fig = fig_q5_1_per_duration(epochs, subject, dur,
                                    tmin=PRE_STIM, tmax=POST_STIM)
        if fig is None:
            print(f"  [{subject}] duration={dur}: not enough relevance levels")
            continue
        fname = f"Q5_1_{subject}_dur{safe_name(dur)}_relevance_RMS.png"
        fig.savefig(q51_dir / fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  [{subject}] saved {fname}")

    del epochs
    gc.collect()


def run_q5_1_stage(subjects):
    """Loop subjects for Q5_1 only."""
    print(f"\n{'#'*60}\nQ5_1 — RMS by relevance within each duration\n{'#'*60}")
    for s in subjects:
        print(f"\nQ5_1 — {s}")
        try:
            process_subject_q5_1(s)
        except FileNotFoundError as e:
            print(f"  [{s}] missing epochs: {e}")
        except Exception as e:
            print(f"  [{s}] error: {e}")


# ============================================================
# MAIN (Q5_1 only)
# ============================================================
if __name__ == "__main__":
    subjects = resolve_subjects()
    print(f"Q5_1 subjects ({len(subjects)}): {subjects}")
    run_q5_1_stage(subjects)
    print("\nQ5_1 done. Figures in <subject>/phase2_reports/figs/q5_1/")
# %%
