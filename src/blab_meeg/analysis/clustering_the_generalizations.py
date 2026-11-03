# %%
# ============================================================
# Q7 significance - cluster-based permutation on TGM matrices
# ============================================================
#
# Two modes:
#
#   "vs_chance" -> one-sample test against 0.5 (one-tailed)
#                  on the 2D (train_time x test_time) matrix
#
#   "contrast"  -> paired test between two TGM matrices
#                  (two-tailed), after offset-alignment
#
# Clustering is done on the 2D grid with adjacency in both
# dimensions (train time and test time).
#
# Parallelism:
#   - Analyses are parallelized at the outer level
#     (N_ANALYSES_IN_PARALLEL workers).
#   - Permutations inside each analysis are parallelized at
#     the inner level (N_JOBS_PERMUTATIONS).
#   - Set one of them to 1 depending on which strategy you want.
#
# NEW (relative to previous version):
#   - analysis_part is a PER-JOB parameter, not global.
#     This allows mixing part 1 (Q7a: duration, relevance
#     collapsed) and part 2 (Q7b: relevance) in the same run.
#   - VS_CHANCE_SPECS and Q7_CONTRASTS define exactly which
#     analyses to run, in filename-identical form to the decoder.
#   - Target is excluded from Q7b (low trials + motor confound).
#   - Q7b now runs at all three durations (500, 1000, 1500 ms).
#   - OFFSET ALIGNMENT for contrasts:
#       * vs_chance: full matrices (train = test = [-200,
#         duration + 500] ms).
#       * contrast : each matrix is cropped to its own last
#         POST_STIMULUS_TEST_MS ms (= the post-offset window
#         [offset, offset + POST_STIMULUS_TEST_MS]) and time
#         axes are re-aligned so that 0 = offset. After this,
#         all durations have the same shape and the same
#         offset-relative time axis, making them directly
#         comparable. The contrasts therefore ask whether the
#         post-offset representational structure generalises
#         differently across durations / relevance levels.
#   - REPORTING TABLES:
#       * Per-analysis cluster detail CSV (one row per cluster).
#       * Per-analysis summary CSV (one row per analysis):
#         n_significant_clusters, best_cluster_p,
#         best_cluster_train_ms, best_cluster_test_ms,
#         best_cluster_peak_T, best_cluster_direction.
#       * Master tables combined across analyses:
#         ALL_Q7_clusters_table.csv
#         ALL_Q7_analyses_summary.csv
#       * Contrast tables now include a `signed_direction`
#         column ("A > B" / "A < B") derived from the mean
#         t-value inside the cluster, to make interpretation
#         unambiguous.
# ============================================================

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from scipy.stats import t
from scipy import sparse

from mne.stats import (
    permutation_cluster_1samp_test,
    combine_adjacency,
)

from joblib import Parallel, delayed

sys.path.append(str(Path(__file__).resolve().parent.parent))
from utils.paths import create_output_folders


# ============================================================
# 1. USER SETTINGS
# ============================================================

N_PERMUTATIONS = 10000
CLUSTER_FORMING_ALPHA = 0.05
CLUSTER_ALPHA = 0.05
RANDOM_STATE = 19

# ------------------------------------------------------------
# Parallelism
# ------------------------------------------------------------
# Strategy A: parallelize analyses (recommended when you have
# many analyses). Set N_JOBS_PERMUTATIONS=1 in that case.
#
# Strategy B: parallelize permutations inside one analysis
# (recommended when you have few analyses). Set
# N_ANALYSES_IN_PARALLEL=1 in that case.
#
# Do not enable both at full capacity.
#
# With 32 cores but limited RAM, Strategy B is recommended:
# only one analysis is alive at a time, so peak RAM stays
# low (~2 GB) regardless of n_jobs.
# ------------------------------------------------------------

N_ANALYSES_IN_PARALLEL = 1     
N_JOBS_PERMUTATIONS = 6      

# ------------------------------------------------------------
# Decoder configuration (must match the decoder)
# ------------------------------------------------------------
# NOTE: ANALYSIS_PART is no longer used globally. Each job
# declares its own analysis_part via VS_CHANCE_SPECS /
# Q7_CONTRASTS below. Kept here only as documentation of the
# default value.
# ------------------------------------------------------------
ANALYSIS_PART = 1               # (legacy default, unused)

PRE_STIMULUS_MS = -200
POST_STIMULUS_TEST_MS = 500
TGM_MODE = "matrix"             # only "matrix" is supported here

# Modo de significancia:
# "vs_chance" -> one-sample against 0.5
# "contrast"  -> paired between two TGM matrices
RUN_MODES = ["contrast"]


# ============================================================
# 2. COMPARISONS LIBRARY
# ============================================================

ALL_CATEGORIES = ["faces", "objects", "fonts", "false_fonts"]
DURATIONS = [500, 1000, 1500]
RELEVANCES = ["target", "relevant", "irrelevant"]


def make_1v1(category_a, category_b, name=None):
    if name is None:
        name = f"{category_a}_vs_{category_b}"
    return {
        "name": name,
        "condition_a": {"category": category_a},
        "condition_b": {"category": category_b},
    }


def make_1vrest(category_a, name=None):
    rest = [c for c in ALL_CATEGORIES if c != category_a]
    if name is None:
        name = f"{category_a}_vs_rest"
    return {
        "name": name,
        "condition_a": {"category": category_a},
        "condition_b": {"category": rest},
    }


CATEGORY_COMPARISONS = [
    make_1v1("faces", "objects"),
    make_1v1("faces", "fonts"),
    make_1v1("faces", "false_fonts"),
    make_1v1("objects", "fonts"),
    make_1v1("objects", "false_fonts"),
    make_1v1("fonts", "false_fonts"),
    make_1vrest("faces"),
    make_1vrest("objects"),
    make_1vrest("fonts"),
    make_1vrest("false_fonts"),
]


# ============================================================
# 3. Q7 NAME BUILDER
# ============================================================
#
# Must match the decoder's build_q7_analyses exactly.
#
# analysis_part is now a required argument so that every call
# is explicit and mixing part1/part2 in the same run is safe.
# ============================================================


def build_q7_analysis_name(
    comparison_name,
    duration,
    relevance,
    train_window,
    test_window,
    analysis_part,
):
    base = (
        f"part{analysis_part}_"
        f"{comparison_name}"
        f"_duration_{duration}ms"
    )
    if analysis_part == 2 and relevance is not None:
        base += f"_relevance_{relevance}"

    return (
        f"{base}"
        f"_train_{int(train_window[0] * 1000)}"
        f"_to_{int(train_window[1] * 1000)}"
        f"_test_{int(test_window[0] * 1000)}"
        f"_to_{int(test_window[1] * 1000)}"
    )


def duration_to_windows(duration, post_stimulus_test_ms=POST_STIMULUS_TEST_MS):
    """
    In 'full_window' mode, train and test windows are the same:
    [-200 ms, duration + post_stimulus_test_ms]
    """
    start_s = PRE_STIMULUS_MS / 1000.0
    end_s = (duration + post_stimulus_test_ms) / 1000.0
    return (start_s, end_s), (start_s, end_s)


# ============================================================
# 3b. OFFSET ALIGNMENT (used only by the contrasts)
# ============================================================


def align_matrix_to_offset(
    X,
    times_train,
    times_test,
    duration_ms,
    offset_window_ms=POST_STIMULUS_TEST_MS,
):
    """
    Crop a TGM matrix to the post-offset window and re-align
    times relative to the offset (0 = offset).

    In 'full_window' mode the decoder produces matrices with:
        train = test = [-200 ms, duration + post_stimulus_test_ms]

    so the offset (stimulus disappearance) is at `duration_ms`.
    The last `offset_window_ms` of the matrix is exactly the
    window [offset, offset + offset_window_ms].

    After cropping, matrices from different durations have the
    SAME shape and the SAME offset-relative time axis, making
    them directly comparable in a paired contrast.

    Parameters
    ----------
    X : (n_subjects, n_train, n_test)
    times_train, times_test : 1D arrays in SECONDS
    duration_ms : stimulus duration (ms)
    offset_window_ms : length of post-offset window (ms)

    Returns
    -------
    X_cropped : (n_subjects, n_off_train, n_off_test)
    times_train_off : 1D array in SECONDS relative to offset
    times_test_off  : 1D array in SECONDS relative to offset
    """
    times_train_ms = times_train * 1000.0
    times_test_ms = times_test * 1000.0

    start_ms = float(duration_ms)
    end_ms = float(duration_ms + offset_window_ms)

    train_mask = (times_train_ms >= start_ms) & (times_train_ms <= end_ms)
    test_mask = (times_test_ms >= start_ms) & (times_test_ms <= end_ms)

    if train_mask.sum() == 0 or test_mask.sum() == 0:
        raise ValueError(
            f"No samples in offset window [{start_ms}, {end_ms}] ms "
            f"for duration {duration_ms}. "
            f"Train range: [{times_train_ms[0]:.1f}, {times_train_ms[-1]:.1f}], "
            f"Test range : [{times_test_ms[0]:.1f}, {times_test_ms[-1]:.1f}]"
        )

    X_cropped = X[:, train_mask, :][:, :, test_mask]

    # Convert back to seconds (consistent with loaders/plotters)
    times_train_off_s = (times_train_ms[train_mask] - duration_ms) / 1000.0
    times_test_off_s = (times_test_ms[test_mask] - duration_ms) / 1000.0

    return X_cropped, times_train_off_s, times_test_off_s


# ============================================================
# 4. LOADING
# ============================================================


def get_subject_decoding_folder(subjects_root, subject):
    return (
        Path(subjects_root)
        / subject
        / "Docs"
        / "Analysis"
        / "Decoding"
        / "Data_Files"
    )


def load_subject_tgm_matrix(
    subjects_root,
    subject,
    analysis_name,
):
    """
    Load one subject's TGM matrix.

    The decoder writes:
        {subject}_Q7_{TGM_MODE}_{analysis_name}.npz
    """
    folder = get_subject_decoding_folder(subjects_root, subject)
    filename = f"{subject}_Q7_{TGM_MODE}_{analysis_name}.npz"
    path = folder / filename

    if not path.exists():
        raise FileNotFoundError(f"Missing file:\n{path}")

    data = np.load(path, allow_pickle=True)

    if "times_train" not in data.files:
        raise RuntimeError(
            f"{path} does not contain times_train. "
            "The Q7 decoder must be run with TGM_MODE='matrix'."
        )

    times_train = data["times_train"].astype(float)
    times_test = data["times_test"].astype(float)
    mean_scores = data["mean_scores"].astype(float)
    chance = float(data["chance"]) if "chance" in data.files else 0.5

    return times_train, times_test, mean_scores, chance


def load_group_tgm_matrices(
    subjects,
    subjects_root,
    analysis_name,
):
    """
    Stack one matrix per subject.

    Returns
    -------
    X : (n_subjects, n_train_times, n_test_times)
    times_train, times_test : 1D arrays
    chance : float
    kept_subjects : list of str
    """
    X_list = []
    kept_subjects = []
    times_train_ref = None
    times_test_ref = None
    chance_ref = None

    for subject in subjects:
        try:
            tt_train, tt_test, mat, chance = load_subject_tgm_matrix(
                subjects_root=subjects_root,
                subject=subject,
                analysis_name=analysis_name,
            )
        except FileNotFoundError as e:
            print(f"Skipping {subject}: {e}")
            continue

        if times_train_ref is None:
            times_train_ref = tt_train
            times_test_ref = tt_test
            chance_ref = chance
        else:
            if not np.allclose(tt_train, times_train_ref):
                raise ValueError(
                    f"times_train mismatch for subject {subject}."
                )
            if not np.allclose(tt_test, times_test_ref):
                raise ValueError(
                    f"times_test mismatch for subject {subject}."
                )

        X_list.append(mat)
        kept_subjects.append(subject)

    if not X_list:
        raise RuntimeError(
            f"No subjects with matrix '{analysis_name}'."
        )

    X = np.stack(X_list, axis=0)

    return X, times_train_ref, times_test_ref, chance_ref, kept_subjects


# ============================================================
# 5. ADJACENCY (2D grid)
# ============================================================


def build_2d_adjacency(n_train, n_test):
    """
    Build a sparse adjacency matrix for a 2D grid of shape
    (n_train, n_test) with 4-connectivity (no diagonal edges).
    """
    adj_train = np.zeros((n_train, n_train))
    for i in range(n_train - 1):
        adj_train[i, i + 1] = 1
        adj_train[i + 1, i] = 1

    adj_test = np.zeros((n_test, n_test))
    for i in range(n_test - 1):
        adj_test[i, i + 1] = 1
        adj_test[i + 1, i] = 1

    adjacency = combine_adjacency(adj_train, adj_test)
    return sparse.csr_matrix(adjacency)


# ============================================================
# 6. CLUSTER TEST DISPATCHER
# ============================================================


def cluster_test_vs_chance(
    X,
    chance=0.5,
    n_permutations=1000,
    cluster_forming_alpha=0.05,
    random_state=19,
    n_jobs=1,
):
    """
    One-sample, one-tailed cluster test against chance.

    X : (n_subjects, n_train, n_test)
    """

    n_subjects, n_train, n_test = X.shape

    X_flat = X.reshape(n_subjects, n_train * n_test) - chance

    adjacency = build_2d_adjacency(n_train, n_test)

    df = n_subjects - 1
    threshold = float(t.ppf(1 - cluster_forming_alpha, df))

    print()
    print("=" * 70)
    print("CLUSTER TEST vs CHANCE (one-tailed)")
    print("=" * 70)
    print(f"n_subjects        : {n_subjects}")
    print(f"matrix shape      : {n_train} x {n_test}")
    print(f"chance            : {chance}")
    print(f"t threshold       : {threshold:.4f}")
    print(f"permutations      : {n_permutations}")
    print(f"cluster alpha     : {cluster_forming_alpha}")
    print(f"n_jobs            : {n_jobs}")
    print("=" * 70)

    T_obs, clusters, cluster_pv, H0 = permutation_cluster_1samp_test(
        X_flat,
        threshold=threshold,
        n_permutations=n_permutations,
        tail=1,
        adjacency=adjacency,
        n_jobs=n_jobs,
        seed=random_state,
        verbose=True,
    )

    T_obs = T_obs.reshape(n_train, n_test)

    return {
        "T_obs": T_obs,
        "clusters": clusters,
        "cluster_p_values": np.asarray(cluster_pv),
        "H0": H0,
        "threshold": threshold,
        "n_subjects": n_subjects,
        "n_permutations": n_permutations,
        "chance": chance,
        "tail": "one-tailed",
        "direction": "AUC > chance",
        "n_train": n_train,
        "n_test": n_test,
    }


def cluster_test_paired(
    X_a,
    X_b,
    n_permutations=1000,
    cluster_forming_alpha=0.05,
    random_state=19,
    n_jobs=1,
):
    """
    Paired, two-tailed cluster test between two TGM matrices.

    For each subject, compute the paired difference
    D = X_a - X_b, then run a one-sample cluster-based sign
    permutation test on D against zero (two-tailed). This
    preserves the within-subject pairing: the null distribution
    is built by randomly flipping the sign of each subject's
    difference vector.

    X_a, X_b : (n_subjects, n_train, n_test)
    """

    if X_a.shape != X_b.shape:
        raise ValueError(
            f"A and B shapes differ: {X_a.shape} vs {X_b.shape}"
        )

    n_subjects, n_train, n_test = X_a.shape

    D = X_a - X_b
    D_flat = D.reshape(n_subjects, n_train * n_test)

    adjacency = build_2d_adjacency(n_train, n_test)

    df = n_subjects - 1
    threshold = float(t.ppf(1 - cluster_forming_alpha / 2, df))

    print()
    print("=" * 70)
    print("CLUSTER TEST PAIRED (two-tailed, sign permutation)")
    print("=" * 70)
    print(f"n_subjects        : {n_subjects}")
    print(f"matrix shape      : {n_train} x {n_test}")
    print(f"t threshold       : {threshold:.4f}")
    print(f"permutations      : {n_permutations}")
    print(f"cluster alpha     : {cluster_forming_alpha}")
    print(f"n_jobs            : {n_jobs}")
    print("=" * 70)

    T_obs, clusters, cluster_pv, H0 = permutation_cluster_1samp_test(
        D_flat,
        threshold=threshold,
        n_permutations=n_permutations,
        tail=0,                     # 0 = two-tailed
        adjacency=adjacency,
        n_jobs=n_jobs,
        seed=random_state,
        verbose=True,
    )

    T_obs = T_obs.reshape(n_train, n_test)

    return {
        "T_obs": T_obs,
        "clusters": clusters,
        "cluster_p_values": np.asarray(cluster_pv),
        "H0": H0,
        "threshold": threshold,
        "n_subjects": n_subjects,
        "n_permutations": n_permutations,
        "tail": "two-tailed",
        "direction": "A - B differs from 0",
        "n_train": n_train,
        "n_test": n_test,
    }


# ============================================================
# 7. CLUSTER INFO EXTRACTION
# ============================================================


def extract_cluster_2d(cluster, n_train, n_test):
    """
    Convert a cluster (MNE format) into a 2D boolean mask.
    """
    if isinstance(cluster, tuple):
        flat = cluster[0]
    else:
        flat = cluster
    flat = np.asarray(flat).ravel()
    mask = np.zeros(n_train * n_test, dtype=bool)
    mask[flat] = True
    return mask.reshape(n_train, n_test)


def build_cluster_information(
    results,
    times_train,
    times_test,
    cluster_alpha=0.05,
):
    """
    Build a list of dicts with cluster bounds and stats.
    """
    n_train = results["n_train"]
    n_test = results["n_test"]
    T_obs = results["T_obs"]

    info_list = []

    for i, (cluster, p_val) in enumerate(
        zip(results["clusters"], results["cluster_p_values"]),
        start=1,
    ):
        if p_val >= cluster_alpha:
            continue

        mask = extract_cluster_2d(cluster, n_train, n_test)

        tr_idx, te_idx = np.where(mask)

        tr_min, tr_max = int(tr_idx.min()), int(tr_idx.max())
        te_min, te_max = int(te_idx.min()), int(te_idx.max())

        T_sub = T_obs[tr_min : tr_max + 1, te_min : te_max + 1]
        peak_local = np.unravel_index(
            np.argmax(np.abs(T_sub)), T_sub.shape
        )
        peak_tr = tr_min + peak_local[0]
        peak_te = te_min + peak_local[1]

        mass = float(np.abs(T_obs[mask]).sum())

        info_list.append(
            {
                "cluster_id": i,
                "train_start_ms": float(times_train[tr_min]) * 1000,
                "train_end_ms": float(times_train[tr_max]) * 1000,
                "test_start_ms": float(times_test[te_min]) * 1000,
                "test_end_ms": float(times_test[te_max]) * 1000,
                "peak_train_ms": float(times_train[peak_tr]) * 1000,
                "peak_test_ms": float(times_test[peak_te]) * 1000,
                "peak_T": float(T_obs[peak_tr, peak_te]),
                "mass": mass,
                "p_value": float(p_val),
                "n_points": int(mask.sum()),
                "mask": mask,
            }
        )

    return info_list


# ============================================================
# 8. PLOT
# ============================================================


def plot_tgm_with_clusters(
    matrix,
    times_train,
    times_test,
    cluster_info,
    title,
    output_path=None,
    chance=0.5,
    vmin=None,
    vmax=None,
):

    times_train_ms = times_train * 1000
    times_test_ms = times_test * 1000

    if vmin is None:
        vmin = chance - 0.1
    if vmax is None:
        vmax = chance + 0.1

    fig, ax = plt.subplots(figsize=(9, 7))

    im = ax.imshow(
        matrix,
        origin="lower",
        aspect="auto",
        extent=[
            times_test_ms[0],
            times_test_ms[-1],
            times_train_ms[0],
            times_train_ms[-1],
        ],
        cmap="RdBu_r",
        vmin=vmin,
        vmax=vmax,
    )

    ax.axhline(0, linestyle=":", color="gray", linewidth=1)
    ax.axvline(0, linestyle=":", color="gray", linewidth=1)

    for info in cluster_info:
        mask = info["mask"]
        ax.contour(
            times_test_ms,
            times_train_ms,
            mask.astype(float),
            levels=[0.5],
            colors="lime",
            linewidths=2,
        )
        tr_idx, te_idx = np.where(mask)
        cx = times_test_ms[int(te_idx.mean())]
        cy = times_train_ms[int(tr_idx.mean())]
        ax.text(
            cx,
            cy,
            f"p={info['p_value']:.3f}",
            ha="center",
            va="center",
            fontsize=8,
            color="black",
            bbox=dict(
                boxstyle="round,pad=0.2",
                facecolor="lime",
                alpha=0.7,
                edgecolor="none",
            ),
        )

    ax.set_xlabel("Test time (ms)")
    ax.set_ylabel("Train time (ms)")
    ax.set_title(title)

    fig.colorbar(im, ax=ax, label="AUC")
    fig.tight_layout()

    if output_path is not None:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to:\n{output_path}")

    plt.close(fig)


# ============================================================
# 9. SAVE
# ============================================================


def save_cluster_npz(
    output_path,
    results,
    times_train,
    times_test,
    X,
    cluster_info,
    analysis_name,
    extra_meta=None,
):

    clusters_summary = []
    for info in cluster_info:
        clusters_summary.append(
            {k: v for k, v in info.items() if k != "mask"}
        )

    payload = {
        "times_train": times_train,
        "times_test": times_test,
        "X": X,
        "T_obs": results["T_obs"],
        "threshold": results["threshold"],
        "cluster_p_values": results["cluster_p_values"],
        "cluster_information": np.array(clusters_summary, dtype=object),
        "H0": results["H0"],
        "n_subjects": results["n_subjects"],
        "n_permutations": results["n_permutations"],
        "tail": results["tail"],
        "direction": results["direction"],
        "chance": results.get("chance", 0.5),
        "analysis_name": analysis_name,
    }

    if extra_meta is not None:
        payload.update(extra_meta)

    np.savez(output_path, **payload)
    print(f"Cluster results saved to:\n{output_path}")


def signed_direction_label(mean_T):
    """
    For contrast clusters: interpret the sign of mean T inside
    the cluster as the direction of the effect (A vs B).
    """
    if mean_T > 0:
        return "A > B"
    elif mean_T < 0:
        return "A < B"
    return "A == B"


def build_cluster_table(
    results,
    cluster_info,
    analysis_name,
    run_mode,
    comparison_name="",
    duration="",
    relevance="",
    analysis_part="",
    label_a="",
    label_b="",
):
    """
    One row per significant cluster.

    Columns include:
      run_mode, comparison_name, duration_ms, relevance,
      analysis_part, analysis_name, label_a, label_b,
      cluster_id, train/test start/end/peak ms, peak_T, mean_T,
      sum_T, mass, p_value, n_points, n_subjects, tail,
      direction, signed_direction.

    `signed_direction` is only meaningful for contrasts
    ("A > B" / "A < B"); for vs_chance it is left empty.
    """
    rows = []
    T_obs = results["T_obs"]

    for info in cluster_info:
        mask = info["mask"]
        mean_T = float(T_obs[mask].mean())
        sum_T = float(T_obs[mask].sum())

        rows.append(
            {
                "run_mode": run_mode,
                "comparison_name": comparison_name,
                "duration_ms": duration,
                "relevance": "" if relevance is None else relevance,
                "analysis_part": analysis_part,
                "analysis_name": analysis_name,
                "label_a": label_a,
                "label_b": label_b,
                "cluster_id": info["cluster_id"],
                "train_start_ms": info["train_start_ms"],
                "train_end_ms": info["train_end_ms"],
                "test_start_ms": info["test_start_ms"],
                "test_end_ms": info["test_end_ms"],
                "peak_train_ms": info["peak_train_ms"],
                "peak_test_ms": info["peak_test_ms"],
                "peak_T": info["peak_T"],
                "mean_T": mean_T,
                "sum_T": sum_T,
                "mass": info["mass"],
                "p_value": info["p_value"],
                "n_points": info["n_points"],
                "n_subjects": results["n_subjects"],
                "tail": results["tail"],
                "direction": results["direction"],
                "signed_direction": (
                    signed_direction_label(mean_T)
                    if run_mode == "contrast"
                    else ""
                ),
            }
        )

    return pd.DataFrame(rows)


def build_analysis_summary(
    results,
    cluster_info,
    run_mode,
    analysis_name,
    comparison_name="",
    duration="",
    relevance="",
    analysis_part="",
    label_a="",
    label_b="",
):
    """
    One row per analysis. Reports:
      - n_significant_clusters
      - best (smallest p, tie-break on mass) cluster:
          * p
          * train/test window (as strings)
          * peak_T
          * direction (signed for contrasts, "AUC > chance"
            for vs_chance)
    """
    base = {
        "run_mode": run_mode,
        "comparison_name": comparison_name,
        "duration_ms": duration,
        "relevance": "" if relevance is None else relevance,
        "analysis_part": analysis_part,
        "analysis_name": analysis_name,
        "label_a": label_a,
        "label_b": label_b,
        "n_subjects": results["n_subjects"],
        "tail": results["tail"],
    }

    if not cluster_info:
        base.update(
            {
                "n_significant_clusters": 0,
                "best_cluster_p": np.nan,
                "best_cluster_train_ms": "",
                "best_cluster_test_ms": "",
                "best_cluster_peak_T": np.nan,
                "best_cluster_direction": "",
            }
        )
        return base

    best = min(cluster_info, key=lambda x: (x["p_value"], -x["mass"]))
    T_obs = results["T_obs"]
    mean_T = float(T_obs[best["mask"]].mean())

    base.update(
        {
            "n_significant_clusters": len(cluster_info),
            "best_cluster_p": best["p_value"],
            "best_cluster_train_ms": (
                f"{best['train_start_ms']:.0f}–{best['train_end_ms']:.0f}"
            ),
            "best_cluster_test_ms": (
                f"{best['test_start_ms']:.0f}–{best['test_end_ms']:.0f}"
            ),
            "best_cluster_peak_T": best["peak_T"],
            "best_cluster_direction": (
                signed_direction_label(mean_T)
                if run_mode == "contrast"
                else "AUC > chance"
            ),
        }
    )
    return base


# ============================================================
# 10. RUN ONE VS-CHANCE ANALYSIS
# ============================================================


def run_vs_chance_for_analysis(
    comparison_name,
    duration,
    relevance,
    analysis_part,
    subjects,
    subjects_root,
    group_data_dir,
    figures_dir,
    table_dir,
):

    train_window, test_window = duration_to_windows(duration)
    analysis_name = build_q7_analysis_name(
        comparison_name=comparison_name,
        duration=duration,
        relevance=relevance,
        train_window=train_window,
        test_window=test_window,
        analysis_part=analysis_part,
    )

    print()
    print("#" * 70)
    print(f"# vs_chance | {analysis_name}")
    print("#" * 70)

    try:
        X, tt_train, tt_test, chance, kept_subjects = load_group_tgm_matrices(
            subjects=subjects,
            subjects_root=subjects_root,
            analysis_name=analysis_name,
        )
    except (FileNotFoundError, RuntimeError) as e:
        print(f"Skipping: {e}")
        return None

    print(f"Subjects loaded: {len(kept_subjects)}")
    print(f"X shape       : {X.shape}")

    results = cluster_test_vs_chance(
        X=X,
        chance=chance,
        n_permutations=N_PERMUTATIONS,
        cluster_forming_alpha=CLUSTER_FORMING_ALPHA,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS_PERMUTATIONS,
    )

    cluster_info = build_cluster_information(
        results=results,
        times_train=tt_train,
        times_test=tt_test,
        cluster_alpha=CLUSTER_ALPHA,
    )

    npz_path = group_data_dir / f"Q7_{analysis_name}_vs-chance_cluster.npz"
    save_cluster_npz(
        output_path=npz_path,
        results=results,
        times_train=tt_train,
        times_test=tt_test,
        X=X,
        cluster_info=cluster_info,
        analysis_name=analysis_name,
        extra_meta={
            "mode": "vs_chance",
            "analysis_part": analysis_part,
        },
    )

    mean_matrix = X.mean(axis=0)
    png_path = figures_dir / f"Q7_{analysis_name}_vs-chance_cluster.png"
    plot_tgm_with_clusters(
        matrix=mean_matrix,
        times_train=tt_train,
        times_test=tt_test,
        cluster_info=cluster_info,
        title=f"[vs chance] {analysis_name}",
        output_path=png_path,
        chance=chance,
    )

    table = build_cluster_table(
        results=results,
        cluster_info=cluster_info,
        analysis_name=analysis_name,
        run_mode="vs_chance",
        comparison_name=comparison_name,
        duration=duration,
        relevance=relevance,
        analysis_part=analysis_part,
        label_a="vs chance",
        label_b="",
    )

    csv_path = table_dir / f"Q7_{analysis_name}_vs-chance_cluster_table.csv"
    table.to_csv(csv_path, index=False)
    print(f"Cluster table saved to:\n{csv_path}")

    if not table.empty:
        print()
        print("SIGNIFICANT CLUSTERS")
        for _, row in table.iterrows():
            print(
                f"  Cluster {int(row['cluster_id'])} | "
                f"train {row['train_start_ms']:.0f}–{row['train_end_ms']:.0f} ms | "
                f"test {row['test_start_ms']:.0f}–{row['test_end_ms']:.0f} ms | "
                f"peak T={row['peak_T']:.2f} | "
                f"p={row['p_value']:.4f}"
            )
    else:
        print("No significant clusters.")

    summary = build_analysis_summary(
        results=results,
        cluster_info=cluster_info,
        run_mode="vs_chance",
        analysis_name=analysis_name,
        comparison_name=comparison_name,
        duration=duration,
        relevance=relevance,
        analysis_part=analysis_part,
        label_a="vs chance",
        label_b="",
    )

    return table, summary


# ============================================================
# 11. RUN ONE PAIRED CONTRAST (OFFSET-ALIGNED)
# ============================================================


def run_contrast(
    contrast,
    subjects,
    subjects_root,
    group_data_dir,
    figures_dir,
    table_dir,
):

    name = contrast["name"]
    comparison_name = contrast["comparison_name"]

    tt_a = contrast["params_a"]
    tt_b = contrast["params_b"]

    train_win_a, test_win_a = duration_to_windows(tt_a["duration"])
    train_win_b, test_win_b = duration_to_windows(tt_b["duration"])

    analysis_a = build_q7_analysis_name(
        comparison_name=comparison_name,
        duration=tt_a["duration"],
        relevance=tt_a["relevance"],
        train_window=train_win_a,
        test_window=test_win_a,
        analysis_part=tt_a["analysis_part"],
    )
    analysis_b = build_q7_analysis_name(
        comparison_name=comparison_name,
        duration=tt_b["duration"],
        relevance=tt_b["relevance"],
        train_window=train_win_b,
        test_window=test_win_b,
        analysis_part=tt_b["analysis_part"],
    )

    print()
    print("#" * 70)
    print(f"# contrast | {name}")
    print(f"# A: {analysis_a}")
    print(f"# B: {analysis_b}")
    print("#" * 70)

    try:
        X_a, tt_train_a, tt_test_a, _, subj_a = load_group_tgm_matrices(
            subjects=subjects,
            subjects_root=subjects_root,
            analysis_name=analysis_a,
        )
    except (FileNotFoundError, RuntimeError) as e:
        print(f"Skipping A: {e}")
        return None

    try:
        X_b, tt_train_b, tt_test_b, _, subj_b = load_group_tgm_matrices(
            subjects=subjects,
            subjects_root=subjects_root,
            analysis_name=analysis_b,
        )
    except (FileNotFoundError, RuntimeError) as e:
        print(f"Skipping B: {e}")
        return None

    common = sorted(set(subj_a) & set(subj_b))
    if len(common) < 2:
        print(f"Skipping {name}: fewer than 2 common subjects.")
        return None

    idx_a = [subj_a.index(s) for s in common]
    idx_b = [subj_b.index(s) for s in common]

    X_a = X_a[idx_a]
    X_b = X_b[idx_b]

    # --------------------------------------------------------
    # Offset alignment (MUST happen before shape check):
    # the three durations have different absolute time axes.
    # After cropping to the post-offset window and re-aligning
    # to 0 = offset, all durations share the same shape and
    # the same offset-relative time axis.
    # --------------------------------------------------------
    try:
        X_a, off_train_a, off_test_a = align_matrix_to_offset(
            X_a,
            tt_train_a,
            tt_test_a,
            tt_a["duration"],
        )
        X_b, off_train_b, off_test_b = align_matrix_to_offset(
            X_b,
            tt_train_b,
            tt_test_b,
            tt_b["duration"],
        )
    except ValueError as e:
        print(f"Skipping {name}: offset alignment failed ({e}).")
        return None

    if X_a.shape[1:] != X_b.shape[1:]:
        print(
            f"Skipping {name}: after offset alignment, matrix shapes "
            f"differ ({X_a.shape[1:]} vs {X_b.shape[1:]})."
        )
        return None

    if (
        not np.allclose(off_train_a, off_train_b)
        or not np.allclose(off_test_a, off_test_b)
    ):
        print(
            f"Skipping {name}: offset-aligned time axes differ between A and B."
        )
        return None

    off_train = off_train_a
    off_test = off_test_a

    print(
        f"Common subjects: {len(common)} | "
        f"Offset-aligned window: "
        f"[{off_train[0]*1000:.0f}, {off_train[-1]*1000:.0f}] ms, "
        f"matrix {X_a.shape[1]} x {X_a.shape[2]}"
    )

    results = cluster_test_paired(
        X_a=X_a,
        X_b=X_b,
        n_permutations=N_PERMUTATIONS,
        cluster_forming_alpha=CLUSTER_FORMING_ALPHA,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS_PERMUTATIONS,
    )

    cluster_info = build_cluster_information(
        results=results,
        times_train=off_train,
        times_test=off_test,
        cluster_alpha=CLUSTER_ALPHA,
    )

    label_a = contrast.get(
        "label_a",
        f"{tt_a['relevance']}_{tt_a['duration']}ms",
    )
    label_b = contrast.get(
        "label_b",
        f"{tt_b['relevance']}_{tt_b['duration']}ms",
    )

    npz_path = group_data_dir / f"Q7_{name}_contrast_cluster.npz"
    save_cluster_npz(
        output_path=npz_path,
        results=results,
        times_train=off_train,
        times_test=off_test,
        X=np.stack([X_a, X_b], axis=0),
        cluster_info=cluster_info,
        analysis_name=name,
        extra_meta={
            "mode": "contrast",
            "analysis_a": analysis_a,
            "analysis_b": analysis_b,
            "analysis_part_a": tt_a["analysis_part"],
            "analysis_part_b": tt_b["analysis_part"],
            "label_a": label_a,
            "label_b": label_b,
            "offset_aligned": True,
            "offset_window_ms": POST_STIMULUS_TEST_MS,
        },
    )

    mean_diff = (X_a - X_b).mean(axis=0)
    png_path = figures_dir / f"Q7_{name}_contrast_cluster.png"
    plot_tgm_with_clusters(
        matrix=mean_diff,
        times_train=off_train,
        times_test=off_test,
        cluster_info=cluster_info,
        title=(
            f"[contrast, offset-aligned] {name} "
            f"({label_a} - {label_b})"
        ),
        output_path=png_path,
        chance=0.0,
        vmin=-0.15,
        vmax=0.15,
    )

    table = build_cluster_table(
        results=results,
        cluster_info=cluster_info,
        analysis_name=name,
        run_mode="contrast",
        comparison_name=comparison_name,
        duration=tt_a["duration"],
        relevance=tt_a["relevance"],
        analysis_part=tt_a["analysis_part"],
        label_a=label_a,
        label_b=label_b,
    )

    csv_path = table_dir / f"Q7_{name}_contrast_cluster_table.csv"
    table.to_csv(csv_path, index=False)
    print(f"Cluster table saved to:\n{csv_path}")

    if not table.empty:
        print()
        print("SIGNIFICANT CLUSTERS")
        for _, row in table.iterrows():
            print(
                f"  Cluster {int(row['cluster_id'])} | "
                f"train {row['train_start_ms']:.0f}–{row['train_end_ms']:.0f} ms | "
                f"test {row['test_start_ms']:.0f}–{row['test_end_ms']:.0f} ms | "
                f"peak T={row['peak_T']:.2f} | "
                f"{row['signed_direction']} | "
                f"p={row['p_value']:.4f}"
            )
    else:
        print("No significant clusters.")

    summary = build_analysis_summary(
        results=results,
        cluster_info=cluster_info,
        run_mode="contrast",
        analysis_name=name,
        comparison_name=comparison_name,
        duration=tt_a["duration"],
        relevance=tt_a["relevance"],
        analysis_part=tt_a["analysis_part"],
        label_a=label_a,
        label_b=label_b,
    )

    return table, summary


# ============================================================
# 12. WRAPPER FOR PARALLEL EXECUTION
# ============================================================


def _process_vs_chance(job):
    """Wrapper for joblib: run one vs_chance analysis."""
    return run_vs_chance_for_analysis(**job)


def _process_contrast(job):
    """Wrapper for joblib: run one contrast analysis."""
    return run_contrast(**job)


# ============================================================
# 13. MAIN
# ============================================================

if __name__ == "__main__":

    # --------------------------------------------------------
    # SUBJECT DISCOVERY (same as decoder)
    # --------------------------------------------------------
    outroot = Path(
        "/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE_OUTPUT"
    )

    subjects = sorted(
        [
            p.name
            for p in outroot.iterdir()
            if p.is_dir() and p.name.startswith(("CA", "CB"))
        ]
    )

    if not subjects:
        raise RuntimeError(f"No subjects found in {outroot}")

    START_FROM = "CA102"
    RUN_ONLY = None
    # RUN_ONLY = ["CA102", "CA103"]
    # START_FROM = "CB060"

    if RUN_ONLY is not None:
        subjects = [s for s in subjects if s in RUN_ONLY]

    if START_FROM is not None:
        if START_FROM not in subjects:
            raise ValueError(f"{START_FROM} not in subject list.")
        subjects = subjects[subjects.index(START_FROM):]

    print("=" * 60)
    print(f"Subjects to run ({len(subjects)}): {subjects}")
    print("=" * 60)

    # --------------------------------------------------------
    # WHAT TO RUN
    # --------------------------------------------------------
    # Nota: a comparação é a que está a ser descodificada.
    # Se um dia mudares no decoder, basta trocar aqui também.
    COMPARISON = "faces_vs_objects"

    # ---- Q7a (efeito da duração, relevância colapsada -> part 1) ----
    Q7A_DURATIONS = [500, 1000, 1500] #500, 1000, 1500
    Q7A_CONTRAST_PAIRS = [(500, 1000), (500, 1500), (1000, 1500)] #(500, 1000), (500, 1500), (1000, 1500)

    # ---- Q7b (efeito da relevância -> part 2) ----
    # Target EXCLUÍDO (poucos ensaios + confundimento motor)
    Q7B_DURATIONS = [500, 1000, 1500] #500, 1000,
    Q7B_RELEVANCES = ["relevant", "irrelevant"] # "relevant", 

    # ---- Lista de jobs vs_chance ----
    VS_CHANCE_SPECS = []

    # Q7a (part 1)
    for d in Q7A_DURATIONS:
        VS_CHANCE_SPECS.append(
            {
                "comparison_name": COMPARISON,
                "duration": d,
                "relevance": None,
                "analysis_part": 1,
            }
        )

    # Q7b (part 2) — 3 durações × 2 relevâncias
    for d in Q7B_DURATIONS:
        for rel in Q7B_RELEVANCES:
            VS_CHANCE_SPECS.append(
                {
                    "comparison_name": COMPARISON,
                    "duration": d,
                    "relevance": rel,
                    "analysis_part": 2,
                }
            )

    # ---- Lista de contrastes ----
    Q7_CONTRASTS = []

    # Q7a: duração (part 1)
    for d_short, d_long in Q7A_CONTRAST_PAIRS:
        Q7_CONTRASTS.append(
            {
                "name": f"{COMPARISON}_{d_short}ms_vs_{d_long}ms",
                "comparison_name": COMPARISON,
                "params_a": {
                    "duration": d_short,
                    "relevance": None,
                    "analysis_part": 1,
                },
                "params_b": {
                    "duration": d_long,
                    "relevance": None,
                    "analysis_part": 1,
                },
                "label_a": f"{d_short} ms",
                "label_b": f"{d_long} ms",
            }
        )

    # Q7b: relevância (part 2) — um contraste por duração
    for d in Q7B_DURATIONS:
        Q7_CONTRASTS.append(
            {
                "name": f"{COMPARISON}_{d}ms_relevant_vs_irrelevant",
                "comparison_name": COMPARISON,
                "params_a": {
                    "duration": d,
                    "relevance": "relevant",
                    "analysis_part": 2,
                },
                "params_b": {
                    "duration": d,
                    "relevance": "irrelevant",
                    "analysis_part": 2,
                },
                "label_a": "relevant",
                "label_b": "irrelevant",
            }
        )

    # --------------------------------------------------------
    # PATHS
    # --------------------------------------------------------

    out_paths_example = create_output_folders(subject=subjects[0])
    decoding_example = out_paths_example["decoding"]
    subjects_root = decoding_example.parents[3]

    group_data_dir = out_paths_example["group_data_files"]
    figures_dir = out_paths_example["figures"]
    table_dir = out_paths_example["group_tables"]

    print(f"Subjects root  : {subjects_root}")
    print(f"Group data dir : {group_data_dir}")
    print(f"Figures dir    : {figures_dir}")
    print(f"Table dir      : {table_dir}")

    # --------------------------------------------------------
    # HEADER
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("Q7 SIGNIFICANCE - CLUSTER-BASED PERMUTATION ON TGM MATRICES")
    print("=" * 70)
    print(f"Run modes     : {RUN_MODES}")
    print(f"Permutations  : {N_PERMUTATIONS}")
    print(f"Cluster alpha : {CLUSTER_ALPHA}")
    print(f"Subjects      : {len(subjects)}")
    print(f"Comparison    : {COMPARISON}")
    print(f"Parallelism   : {N_ANALYSES_IN_PARALLEL} analyses x "
          f"{N_JOBS_PERMUTATIONS} permutations")
    print()
    print("vs_chance jobs (full matrices):")
    for spec in VS_CHANCE_SPECS:
        print(
            f"  - part{spec['analysis_part']} | "
            f"dur={spec['duration']}ms | "
            f"rel={spec['relevance']}"
        )
    print("contrast jobs (offset-aligned to [0, "
          f"{POST_STIMULUS_TEST_MS}] ms):")
    for c in Q7_CONTRASTS:
        print(
            f"  - {c['name']}  "
            f"(part{c['params_a']['analysis_part']} vs "
            f"part{c['params_b']['analysis_part']})"
        )

    master_tables = []
    master_summaries = []

    # --------------------------------------------------------
    # Build job list
    # --------------------------------------------------------

    vs_chance_jobs = []
    if "vs_chance" in RUN_MODES:
        for spec in VS_CHANCE_SPECS:
            vs_chance_jobs.append(
                {
                    "comparison_name": spec["comparison_name"],
                    "duration": spec["duration"],
                    "relevance": spec["relevance"],
                    "analysis_part": spec["analysis_part"],
                    "subjects": subjects,
                    "subjects_root": subjects_root,
                    "group_data_dir": group_data_dir,
                    "figures_dir": figures_dir,
                    "table_dir": table_dir,
                }
            )

    contrast_jobs = []
    if "contrast" in RUN_MODES:
        for contrast in Q7_CONTRASTS:
            contrast_jobs.append(
                {
                    "contrast": contrast,
                    "subjects": subjects,
                    "subjects_root": subjects_root,
                    "group_data_dir": group_data_dir,
                    "figures_dir": figures_dir,
                    "table_dir": table_dir,
                }
            )

    total_jobs = len(vs_chance_jobs) + len(contrast_jobs)
    print(f"Total analyses to run: {total_jobs}")

    # --------------------------------------------------------
    # Run jobs (parallel across analyses if enabled)
    # --------------------------------------------------------

    all_jobs = (
        [("vs_chance", j) for j in vs_chance_jobs]
        + [("contrast", j) for j in contrast_jobs]
    )

    if N_ANALYSES_IN_PARALLEL > 1 and total_jobs > 1:
        results = Parallel(n_jobs=N_ANALYSES_IN_PARALLEL, backend="loky")(
            delayed(_process_vs_chance if kind == "vs_chance" else _process_contrast)(job)
            for kind, job in all_jobs
        )
    else:
        results = []
        for kind, job in all_jobs:
            if kind == "vs_chance":
                results.append(_process_vs_chance(job))
            else:
                results.append(_process_contrast(job))

    # Each entry of `results` is either None (analysis skipped)
    # or a (table, summary) tuple.
    for result in results:
        if result is None:
            continue
        table, summary = result
        if table is not None and not table.empty:
            master_tables.append(table)
        if summary is not None:
            master_summaries.append(summary)

    # --------------------------------------------------------
    # MASTER CLUSTER TABLE
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("BUILDING MASTER CLUSTER TABLE")
    print("=" * 70)

    if master_tables:
        master_df = pd.concat(master_tables, ignore_index=True)
        master_path = table_dir / "ALL_Q7_clusters_table.csv"
        master_df.to_csv(master_path, index=False)
        print(f"Master cluster table saved to:\n{master_path}")
        print()
        print(f"Total significant clusters: {len(master_df)}")
        print()
        print("Breakdown by run mode:")
        print(master_df.groupby("run_mode").size())
    else:
        print("No significant clusters found.")
        master_df = pd.DataFrame()
        master_path = table_dir / "ALL_Q7_clusters_table.csv"
        master_df.to_csv(master_path, index=False)
        print(f"Empty master cluster table saved to:\n{master_path}")

    # --------------------------------------------------------
    # MASTER ANALYSIS SUMMARY (one row per analysis)
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("BUILDING MASTER ANALYSIS SUMMARY")
    print("=" * 70)

    if master_summaries:
        summary_df = pd.DataFrame(master_summaries)
        summary_path = table_dir / "ALL_Q7_analyses_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"Master analysis summary saved to:\n{summary_path}")
        print()
        print(f"Analyses reported: {len(summary_df)}")
        print(
            "Analyses with at least one significant cluster: "
            f"{(summary_df['n_significant_clusters'] > 0).sum()}"
        )
    else:
        print("No analyses to summarise.")
        summary_df = pd.DataFrame()
        summary_path = table_dir / "ALL_Q7_analyses_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"Empty summary saved to:\n{summary_path}")

    print()
    print("=" * 70)
    print("Q7 significance analyses completed")
    print("=" * 70)

# %%
"""
rebuild_q7_master_tables.py

Reconstrói as master tables do Q7 a partir de TODOS os outputs
por análise que já existem em disco:

    ALL_Q7_clusters_table.csv    (1 linha por cluster significativo)
    ALL_Q7_analyses_summary.csv  (1 linha por análise que correu,
                                  incluindo análises com 0 clusters)

Fontes usadas:
  - group_data_files/Q7_*_cluster.npz            -> metadados da análise
                                                    + lista de clusters
  - group_tables/Q7_*_cluster_table.csv          -> linhas por cluster
                                                    (incluindo signed_direction
                                                    do melhor cluster)

Não corre nenhuma estatística, não precisa de sujeitos, não depende
de RUN_MODES. Simplesmente percorre o que existe e substitui as duas
master tables com a união completa.
"""

from pathlib import Path
import sys
import re

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
from utils.paths import create_output_folders


# ============================================================
# CONFIG — igual ao script principal Q7
# ============================================================

OUTROOT = Path("/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE_OUTPUT")

# regex para desmontar analysis_name:
#   part{ap}_{comparison}_duration_{dur}ms[_relevance_{rel}]_train_..._test_...
ANALYSIS_NAME_RE = re.compile(
    r"^part(?P<ap>\d+)_(?P<comparison>.+?)_duration_(?P<dur>\d+)ms"
    r"(?:_relevance_(?P<rel>\w+))?"
    r"_train_-?\d+_to_-?\d+_test_-?\d+_to_-?\d+$"
)


# ============================================================
# Helpers
# ============================================================

def parse_analysis_name(aname: str):
    """Devolve dict com analysis_part, comparison_name, duration, relevance."""
    m = ANALYSIS_NAME_RE.match(aname)
    if not m:
        return None
    return {
        "analysis_part": int(m.group("ap")),
        "comparison_name": m.group("comparison"),
        "duration": int(m.group("dur")),
        "relevance": m.group("rel") if m.group("rel") else None,
    }


def find_paths():
    """Deriva group_data_dir e table_dir a partir do primeiro sujeito."""
    subjects = sorted(
        p.name
        for p in OUTROOT.iterdir()
        if p.is_dir() and p.name.startswith(("CA", "CB"))
    )
    if not subjects:
        raise RuntimeError(f"Nenhum sujeito encontrado em {OUTROOT}")
    out_paths = create_output_folders(subject=subjects[0])
    return (
        out_paths["group_data_files"],
        out_paths["group_tables"],
        subjects[0],
    )


def classify_npz(npz_path: Path):
    if npz_path.name.endswith("_vs-chance_cluster.npz"):
        return "vs_chance"
    if npz_path.name.endswith("_contrast_cluster.npz"):
        return "contrast"
    return None


def matching_csv_for_npz(npz_path: Path, table_dir: Path) -> Path:
    """
    group_data_files/Q7_xxx_cluster.npz
    -> group_tables/Q7_xxx_cluster_table.csv
    """
    stem = npz_path.name.replace("_cluster.npz", "_cluster_table.csv")
    return table_dir / stem


def signed_dir_from_csv(csv_path: Path, cluster_id: int) -> str:
    """Lê signed_direction de um cluster específico no CSV."""
    if not csv_path.exists():
        return ""
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return ""
    if df.empty or "cluster_id" not in df.columns:
        return ""
    hit = df[df["cluster_id"] == cluster_id]
    if hit.empty:
        return ""
    return str(hit.iloc[0].get("signed_direction", ""))


# ============================================================
# Summary: uma linha por análise
# ============================================================

def build_summary_row_from_npz(npz_path: Path, table_dir: Path, mode: str):
    csv_path = matching_csv_for_npz(npz_path, table_dir)

    with np.load(npz_path, allow_pickle=True) as data:
        analysis_name = str(data["analysis_name"])
        n_subjects = (
            int(data["n_subjects"]) if "n_subjects" in data.files else np.nan
        )
        tail = str(data["tail"]) if "tail" in data.files else ""

        if mode == "vs_chance":
            label_a = "vs chance"
            label_b = ""
            parsed = parse_analysis_name(analysis_name) or {}
            comparison_name = parsed.get("comparison_name", "")
            duration = parsed.get("duration", "")
            relevance = parsed.get("relevance") or ""
            analysis_part = (
                int(data["analysis_part"])
                if "analysis_part" in data.files
                else ""
            )
        else:  # contrast
            label_a = str(data["label_a"]) if "label_a" in data.files else ""
            label_b = str(data["label_b"]) if "label_b" in data.files else ""
            analysis_a = (
                str(data["analysis_a"]) if "analysis_a" in data.files else ""
            )
            parsed = parse_analysis_name(analysis_a) or {}
            comparison_name = parsed.get("comparison_name", "")
            duration = parsed.get("duration", "")
            relevance = parsed.get("relevance") or ""
            analysis_part = (
                int(data["analysis_part_a"])
                if "analysis_part_a" in data.files
                else ""
            )

        cluster_info = (
            list(data["cluster_information"])
            if "cluster_information" in data.files
            else []
        )

    row = {
        "run_mode": mode,
        "comparison_name": comparison_name,
        "duration_ms": duration,
        "relevance": relevance,
        "analysis_part": analysis_part,
        "analysis_name": analysis_name,
        "label_a": label_a,
        "label_b": label_b,
        "n_subjects": n_subjects,
        "tail": tail,
    }

    if not cluster_info:
        row.update({
            "n_significant_clusters": 0,
            "best_cluster_p": np.nan,
            "best_cluster_train_ms": "",
            "best_cluster_test_ms": "",
            "best_cluster_peak_T": np.nan,
            "best_cluster_direction": "",
        })
        return row

    # Melhor cluster: menor p, empate resolvido por maior mass
    best = min(cluster_info, key=lambda i: (float(i["p_value"]), -float(i["mass"])))
    best_id = int(best["cluster_id"])

    direction = (
        signed_dir_from_csv(csv_path, best_id)
        if mode == "contrast"
        else "AUC > chance"
    )

    row.update({
        "n_significant_clusters": len(cluster_info),
        "best_cluster_p": float(best["p_value"]),
        "best_cluster_train_ms": (
            f"{float(best['train_start_ms']):.0f}–"
            f"{float(best['train_end_ms']):.0f}"
        ),
        "best_cluster_test_ms": (
            f"{float(best['test_start_ms']):.0f}–"
            f"{float(best['test_end_ms']):.0f}"
        ),
        "best_cluster_peak_T": float(best["peak_T"]),
        "best_cluster_direction": direction,
    })
    return row


def build_summary_row_from_csv_only(csv_path: Path, mode: str):
    """
    Fallback: se por algum motivo o .npz desapareceu mas o CSV
    com clusters ainda existe. Só funciona para CSVs com >=1 cluster.
    """
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return None
    if df.empty:
        return None  # sem metadados disponíveis

    first = df.iloc[0]
    best = df.sort_values(
        ["p_value", "mass"], ascending=[True, False]
    ).iloc[0]

    def _fmt(v):
        return f"{float(v):.0f}"

    return {
        "run_mode": first["run_mode"],
        "comparison_name": first["comparison_name"],
        "duration_ms": first["duration_ms"],
        "relevance": (
            first["relevance"] if pd.notna(first["relevance"]) else ""
        ),
        "analysis_part": first["analysis_part"],
        "analysis_name": first["analysis_name"],
        "label_a": first["label_a"],
        "label_b": first["label_b"],
        "n_subjects": first["n_subjects"],
        "tail": first["tail"],
        "n_significant_clusters": len(df),
        "best_cluster_p": float(best["p_value"]),
        "best_cluster_train_ms": (
            f"{_fmt(best['train_start_ms'])}–{_fmt(best['train_end_ms'])}"
        ),
        "best_cluster_test_ms": (
            f"{_fmt(best['test_start_ms'])}–{_fmt(best['test_end_ms'])}"
        ),
        "best_cluster_peak_T": float(best["peak_T"]),
        "best_cluster_direction": (
            str(best.get("signed_direction", ""))
            if mode == "contrast"
            else "AUC > chance"
        ),
    }


# ============================================================
# Main
# ============================================================

def main():
    group_data_dir, table_dir, example_subject = find_paths()

    print("=" * 70)
    print("REBUILD Q7 MASTER TABLES")
    print("=" * 70)
    print(f"Sujeito de referência : {example_subject}")
    print(f"Group data dir        : {group_data_dir}")
    print(f"Table dir             : {table_dir}")

    npz_files = sorted(group_data_dir.glob("Q7_*_cluster.npz"))
    csv_files = sorted(table_dir.glob("Q7_*_cluster_table.csv"))

    print(f"\nFicheiros .npz         : {len(npz_files)}")
    print(f"Ficheiros CSV (clusters): {len(csv_files)}")

    if not npz_files and not csv_files:
        print("\nNada para agregar. A abortar (master tables ficam intactas).")
        return

    # --------------------------------------------------------
    # 1) Master clusters table = concat de todos os CSVs
    # --------------------------------------------------------
    print("\n" + "-" * 70)
    print("A construir ALL_Q7_clusters_table.csv")
    print("-" * 70)

    cluster_frames = []
    for csv_path in csv_files:
        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            print(f"  ! ignorado {csv_path.name}: {e}")
            continue
        if df.empty:
            continue
        cluster_frames.append(df)

    master_clusters = (
        pd.concat(cluster_frames, ignore_index=True)
        if cluster_frames
        else pd.DataFrame()
    )

    clusters_out = table_dir / "ALL_Q7_clusters_table.csv"
    master_clusters.to_csv(clusters_out, index=False)
    print(f"  -> {clusters_out}")
    print(f"  linhas (clusters)   : {len(master_clusters)}")
    if not master_clusters.empty:
        print(f"  análises únicas     : {master_clusters['analysis_name'].nunique()}")
        print("  por run_mode:")
        for k, v in master_clusters.groupby("run_mode").size().items():
            print(f"    {k:<10} {v}")

    # --------------------------------------------------------
    # 2) Master summary table = 1 linha por npz (+ fallback CSV)
    # --------------------------------------------------------
    print("\n" + "-" * 70)
    print("A construir ALL_Q7_analyses_summary.csv")
    print("-" * 70)

    summary_rows = []
    covered_analysis_names = set()
    used_csv_fallback = []

    for npz_path in npz_files:
        mode = classify_npz(npz_path)
        if mode is None:
            print(f"  ! ignorado {npz_path.name} (modo desconhecido)")
            continue
        try:
            row = build_summary_row_from_npz(npz_path, table_dir, mode)
            summary_rows.append(row)
            covered_analysis_names.add(row["analysis_name"])
        except Exception as e:
            print(f"  ! falhou a ler {npz_path.name}: {e}")

    # Fallback: CSVs com clusters mas sem npz correspondente
    for csv_path in csv_files:
        if not csv_path.exists() or csv_path.stat().st_size == 0:
            continue
        try:
            peek = pd.read_csv(csv_path, nrows=1)
        except Exception:
            continue
        if peek.empty or "analysis_name" not in peek.columns:
            continue
        aname = str(peek.iloc[0]["analysis_name"])
        if aname in covered_analysis_names:
            continue
        # descobrir o modo pelo nome do ficheiro
        if csv_path.name.endswith("_vs-chance_cluster_table.csv"):
            mode = "vs_chance"
        elif csv_path.name.endswith("_contrast_cluster_table.csv"):
            mode = "contrast"
        else:
            continue
        row = build_summary_row_from_csv_only(csv_path, mode)
        if row is not None:
            summary_rows.append(row)
            used_csv_fallback.append(csv_path.name)

    master_summary = (
        pd.DataFrame(summary_rows)
        if summary_rows
        else pd.DataFrame()
    )

    summary_out = table_dir / "ALL_Q7_analyses_summary.csv"
    master_summary.to_csv(summary_out, index=False)
    print(f"  -> {summary_out}")
    print(f"  linhas (análises)   : {len(master_summary)}")
    if not master_summary.empty:
        n_sig = int((master_summary["n_significant_clusters"] > 0).sum())
        print(
            f"  com >=1 cluster sig.: {n_sig} / {len(master_summary)}"
        )
        print("  por run_mode:")
        for k, v in master_summary.groupby("run_mode").size().items():
            print(f"    {k:<10} {v}")
    if used_csv_fallback:
        print("\n  AVISO: linhas reconstruídas a partir de CSV "
              "(npz em falta):")
        for n in used_csv_fallback:
            print(f"    - {n}")

    print("\n" + "=" * 70)
    print("Concluído.")
    print("=" * 70)


if __name__ == "__main__":
    main()
# %%
