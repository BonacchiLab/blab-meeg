# %%
# ============================================================
# Paired cluster-based sign permutation test
# for contrasts between conditions (Q4: durations, Q5: relevance)
# ============================================================

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from scipy.stats import t

sys.path.append(str(Path(__file__).resolve().parent.parent))

from utils.paths import create_output_folders


# ============================================================
# 1. USER SETTINGS
# ============================================================

N_PERMUTATIONS = 50000

CLUSTER_FORMING_ALPHA = 0.05
CLUSTER_ALPHA = 0.05
RANDOM_STATE = 19

# Contrast direction:
#   "two" -> H1: A != B
#   "one" -> H1: A > B
TAIL = "two"


# ============================================================
# 2. CATEGORY COMPARISONS (same as decoder)
# ============================================================

ALL_CATEGORIES = [
    "faces",
    "objects",
    "fonts",
    "false_fonts",
]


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
# 3. CONTRAST DEFINITIONS
# ============================================================
#
# Each contrast defines:
#   name         : unique identifier for saving
#   level_a      : condition attached to condition A
#   level_b      : condition attached to condition B
#   level_kind   : "duration" (for Q4) or "relevance" (for Q5)
#
# The decoder's analysis_name is:
#   {comparison}_duration_{level}ms  (Q4)
#   {comparison}_relevance_{level}    (Q5)
#
# The cluster filename is:
#   {subject}_{question}_{analysis_name}.npz
# ============================================================

# Q4: contrasts between durations
Q4_CONTRASTS = [
    {"name": "500_vs_1000", "level_a": 500, "level_b": 1000},
    {"name": "500_vs_1500", "level_a": 500, "level_b": 1500},
    {"name": "1000_vs_1500", "level_a": 1000, "level_b": 1500},
]

# Q5: contrasts between relevance levels
Q5_CONTRASTS = [
    {"name": "target_vs_relevant", "level_a": "target", "level_b": "relevant"},
    {"name": "target_vs_irrelevant", "level_a": "target", "level_b": "irrelevant"},
    {"name": "relevant_vs_irrelevant", "level_a": "relevant", "level_b": "irrelevant"},
]


# ============================================================
# 4. LOADING
# ============================================================


def build_filename(subject, question, analysis_name):
    return f"{subject}_{question}_{analysis_name}.npz"


def get_subject_decoding_folder(subjects_root, subject):
    return (
        Path(subjects_root) / subject / "Docs" / "Analysis" / "Decoding" / "Data_Files"
    )


def load_subject_condition(subjects_root, subject, question, analysis_name):
    """
    Load times, mean_scores, chance for one subject, one condition.
    """

    folder = get_subject_decoding_folder(subjects_root, subject)
    filename = build_filename(subject, question, analysis_name)
    path = folder / filename

    if not path.exists():
        raise FileNotFoundError(f"Missing file:\n{path}")

    data = np.load(path, allow_pickle=True)

    times = data["times"].astype(float)
    mean_scores = data["mean_scores"].astype(float)
    chance = float(data["chance"])

    return times, mean_scores, chance


def load_group_condition(subjects, subjects_root, question, analysis_name):
    """
    Stack mean_scores across subjects into (n_subjects, n_times).
    """

    curves = []
    times_ref = None
    chance_ref = None

    for subject in subjects:
        times, scores, chance = load_subject_condition(
            subjects_root=subjects_root,
            subject=subject,
            question=question,
            analysis_name=analysis_name,
        )

        if times_ref is None:
            times_ref = times
            chance_ref = chance

        elif not np.allclose(times, times_ref):
            raise ValueError(
                f"Time axis mismatch for subject {subject}.\n"
                f"Expected {times_ref.shape}, got {times.shape}."
            )

        curves.append(scores)

    return np.stack(curves, axis=0), times_ref, chance_ref


# ============================================================
# 5. CLUSTER HELPERS
# ============================================================


def find_clusters(mask):
    padded = np.concatenate([[False], mask, [False]])
    diff = np.diff(padded.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    return list(zip(starts.tolist(), ends.tolist()))


def compute_cluster_masses(statistic, clusters, two_tailed=True):
    if two_tailed:
        weights = np.abs(statistic)
    else:
        weights = statistic
    cumsum = np.concatenate([[0.0], np.cumsum(weights)])
    return [float(cumsum[end] - cumsum[start]) for start, end in clusters]


# ============================================================
# 6. PAIRED CLUSTER-BASED SIGN PERMUTATION TEST
# ============================================================


def paired_cluster_sign_permutation_test(
    curves_a,
    curves_b,
    times,
    tail="two",
    cluster_forming_alpha=0.05,
    cluster_alpha=0.05,
    n_permutations=1000,
    random_state=19,
    verbose=True,
):
    """
    Paired cluster-based sign permutation test.

    Parameters
    ----------
    curves_a, curves_b : (n_subjects, n_times)
        Condition A and B per subject. Each subject contributes
        one mean_scores curve for each condition.

    tail : "two" or "one"
        "two": H1 mean(A-B) != 0
        "one": H1 mean(A-B) > 0
    """

    if curves_a.shape != curves_b.shape:
        raise ValueError(f"A and B shapes differ: {curves_a.shape} vs {curves_b.shape}")

    if curves_a.ndim != 2:
        raise ValueError("curves must have shape (n_subjects, n_times)")

    n_subjects, n_times = curves_a.shape

    if n_subjects < 2:
        raise ValueError("At least two subjects are required.")

    if len(times) != n_times:
        raise ValueError("times and curves have incompatible dimensions.")

    two_tailed = tail == "two"

    # --------------------------------------------------------
    # Difference
    # --------------------------------------------------------

    diff = curves_a - curves_b

    # --------------------------------------------------------
    # Observed t
    # --------------------------------------------------------

    mean_d = diff.mean(axis=0)
    std_d = diff.std(axis=0, ddof=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        observed_t = mean_d / (std_d / np.sqrt(n_subjects))

    observed_t = np.nan_to_num(
        observed_t,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    # --------------------------------------------------------
    # Threshold
    # --------------------------------------------------------

    df = n_subjects - 1

    if two_tailed:
        threshold = t.ppf(1 - cluster_forming_alpha / 2, df)
    else:
        threshold = t.ppf(1 - cluster_forming_alpha, df)

    # --------------------------------------------------------
    # Observed clusters
    # --------------------------------------------------------

    if two_tailed:
        mask = np.abs(observed_t) > threshold
    else:
        mask = observed_t > threshold

    observed_clusters = find_clusters(mask)

    observed_masses = compute_cluster_masses(
        observed_t,
        observed_clusters,
        two_tailed=two_tailed,
    )

    # --------------------------------------------------------
    # Permutation null (sign-flipping on differences)
    # --------------------------------------------------------

    rng = np.random.default_rng(random_state)

    null_max_masses = np.zeros(n_permutations)

    if verbose:
        print()
        print("=" * 70)
        print("PAIRED CLUSTER-BASED SIGN PERMUTATION")
        print("=" * 70)
        print(f"n_subjects              : {n_subjects}")
        print(f"n_times                 : {n_times}")
        print(f"Tail                    : {tail}")
        print(f"Cluster-forming alpha   : {cluster_forming_alpha}")
        print(f"Cluster alpha           : {cluster_alpha}")
        print(f"Permutations            : {n_permutations}")
        print(f"t threshold             : {threshold:.4f}")
        print("=" * 70)
        print()

    for perm in range(n_permutations):
        signs = rng.choice([-1.0, 1.0], size=n_subjects)

        perm_diff = diff * signs[:, np.newaxis]

        perm_mean = perm_diff.mean(axis=0)
        perm_std = perm_diff.std(axis=0, ddof=1)

        with np.errstate(divide="ignore", invalid="ignore"):
            perm_t = perm_mean / (perm_std / np.sqrt(n_subjects))

        perm_t = np.nan_to_num(
            perm_t,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        if two_tailed:
            perm_mask = np.abs(perm_t) > threshold
        else:
            perm_mask = perm_t > threshold

        perm_clusters = find_clusters(perm_mask)

        if not perm_clusters:
            null_max_masses[perm] = 0.0
        else:
            perm_masses = compute_cluster_masses(
                perm_t,
                perm_clusters,
                two_tailed=two_tailed,
            )
            null_max_masses[perm] = max(perm_masses)

        if verbose and perm % max(1, n_permutations // 10) == 0:
            print(f"Permutation {perm + 1}/{n_permutations}")

    # --------------------------------------------------------
    # P-values
    # --------------------------------------------------------

    cluster_p_values = [
        (float((null_max_masses >= m).sum()) + 1) / (n_permutations + 1)
        for m in observed_masses
    ]

    # --------------------------------------------------------
    # Cluster information
    # --------------------------------------------------------

    cluster_information = []

    for (start, end), mass, p_val in zip(
        observed_clusters,
        observed_masses,
        cluster_p_values,
    ):
        if p_val >= cluster_alpha:
            continue

        cluster_indices = np.arange(start, end)

        cluster_scores = diff[:, cluster_indices].mean(axis=0)

        peak_local = int(np.argmax(np.abs(cluster_scores)))
        peak_idx = int(cluster_indices[peak_local])

        cluster_information.append(
            {
                "indices": cluster_indices,
                "start_index": int(start),
                "end_index": int(end - 1),
                "start_time": float(times[start]),
                "end_time": float(times[end - 1]),
                "duration": float(times[end - 1] - times[start]),
                "mass": float(mass),
                "p_value": float(p_val),
                "peak_time": float(times[peak_idx]),
                "peak_difference": float(cluster_scores[peak_local]),
                "direction": ("A > B" if cluster_scores[peak_local] > 0 else "B > A"),
            }
        )

    # --------------------------------------------------------
    # Print
    # --------------------------------------------------------

    if verbose:
        print()
        print("=" * 70)
        print("SIGNIFICANT CLUSTERS")
        print("=" * 70)

        if not cluster_information:
            print("No significant clusters found.")

        else:
            for i, info in enumerate(cluster_information, start=1):
                print()
                print(f"CLUSTER {i}")
                print(
                    f"  Window         : "
                    f"{info['start_time'] * 1000:.1f} "
                    f"to "
                    f"{info['end_time'] * 1000:.1f} ms"
                )
                print(f"  Duration       : {info['duration'] * 1000:.1f} ms")
                print(f"  Direction      : {info['direction']}")
                print(f"  Peak diff      : {info['peak_difference']:.4f}")
                print(f"  Peak time      : {info['peak_time'] * 1000:.1f} ms")
                print(f"  Cluster mass   : {info['mass']:.4f}")
                print(f"  Cluster p      : {info['p_value']:.4f}")

        print()
        print("=" * 70)
        print()

    return {
        "observed_t": observed_t,
        "cluster_forming_threshold": threshold,
        "observed_clusters": observed_clusters,
        "observed_masses": observed_masses,
        "cluster_p_values": cluster_p_values,
        "cluster_information": cluster_information,
        "null_max_masses": null_max_masses,
        "n_subjects": n_subjects,
        "n_permutations": n_permutations,
        "tail": tail,
    }


# ============================================================
# 7. PLOT
# ============================================================


def plot_paired_cluster_results(
    curves_a,
    curves_b,
    times,
    results,
    label_a,
    label_b,
    title,
    output_path=None,
):

    mean_a = curves_a.mean(axis=0)
    mean_b = curves_b.mean(axis=0)
    sem_a = curves_a.std(axis=0, ddof=1) / np.sqrt(curves_a.shape[0])
    sem_b = curves_b.std(axis=0, ddof=1) / np.sqrt(curves_b.shape[0])

    diff_mean = (curves_a - curves_b).mean(axis=0)
    diff_sem = (curves_a - curves_b).std(axis=0, ddof=1) / np.sqrt(curves_a.shape[0])

    times_ms = times * 1000

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(12, 8),
        sharex=True,
    )

    # --------------------------------------------------------
    # Top: curves A and B
    # --------------------------------------------------------

    ax = axes[0]

    ax.plot(times_ms, mean_a, linewidth=1.8, label=label_a)
    ax.fill_between(
        times_ms,
        mean_a - sem_a,
        mean_a + sem_a,
        alpha=0.20,
    )

    ax.plot(times_ms, mean_b, linewidth=1.8, label=label_b)
    ax.fill_between(
        times_ms,
        mean_b - sem_b,
        mean_b + sem_b,
        alpha=0.20,
    )

    ax.axhline(0.5, linestyle="--", linewidth=1, color="black", label="Chance")
    ax.axvline(0, linestyle=":", linewidth=1, color="gray")

    ax.set_ylabel("AUC")
    ax.set_title("Decoding curves")
    ax.legend(loc="best")
    ax.grid(alpha=0.15)

    # --------------------------------------------------------
    # Bottom: difference
    # --------------------------------------------------------

    ax = axes[1]

    ax.plot(
        times_ms,
        diff_mean,
        linewidth=1.8,
        label=f"{label_a} − {label_b}",
    )
    ax.fill_between(
        times_ms,
        diff_mean - diff_sem,
        diff_mean + diff_sem,
        alpha=0.20,
    )

    ax.axhline(0, linestyle="--", linewidth=1, color="black")
    ax.axvline(0, linestyle=":", linewidth=1, color="gray")

    # Significant clusters
    for i, info in enumerate(results["cluster_information"], start=1):
        ax.axvspan(
            info["start_time"] * 1000,
            info["end_time"] * 1000,
            alpha=0.18,
            color="orange",
            zorder=0,
            label="Significant cluster" if i == 1 else None,
        )

    ax.relim()
    ax.autoscale_view()

    y_min = ax.get_ylim()[0]
    y_range = ax.get_ylim()[1] - y_min

    for i, info in enumerate(results["cluster_information"], start=1):
        ax.text(
            (info["start_time"] + info["end_time"]) / 2 * 1000,
            y_min + 0.02 * y_range,
            f"p={info['p_value']:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
            color="darkorange",
        )

    ax.set_xlabel("Time (ms)")
    ax.set_ylabel(f"AUC difference ({label_a} − {label_b})")
    ax.set_title("Condition difference")
    ax.legend(loc="best")
    ax.grid(alpha=0.15)

    fig.suptitle(title, fontsize=13, y=1.00)
    fig.tight_layout()

    if output_path is not None:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to:\n{output_path}")

    plt.close(fig)

    return fig


# ============================================================
# 8. SAVE RESULTS
# ============================================================


def save_paired_cluster_results(
    output_path,
    results,
    times,
    curves_a,
    curves_b,
    question,
    analysis_name,
    contrast_name,
    label_a,
    label_b,
):

    payload = {
        "times": times,
        "curves_a": curves_a,
        "curves_b": curves_b,
        "observed_t": results["observed_t"],
        "cluster_forming_threshold": results["cluster_forming_threshold"],
        "observed_masses": np.array(results["observed_masses"]),
        "cluster_p_values": np.array(results["cluster_p_values"]),
        "null_max_masses": results["null_max_masses"],
        "cluster_information": np.array(
            results["cluster_information"],
            dtype=object,
        ),
        "n_subjects": results["n_subjects"],
        "n_permutations": results["n_permutations"],
        "tail": results["tail"],
        "question": question,
        "analysis_name": analysis_name,
        "contrast_name": contrast_name,
        "label_a": label_a,
        "label_b": label_b,
    }

    np.savez(output_path, **payload)

    print(f"Cluster results saved to:\n{output_path}")

# ============================================================
# BUILD CLUSTER TABLE
# ============================================================


def build_cluster_table(
    results,
    curves_a,
    curves_b,
    times,
    question,
    contrast_name,
    comp_name,
    label_a,
    label_b,
):
    """
    Build a pandas DataFrame with one row per significant cluster
    of the A-B contrast.

    Columns
    -------
    Identification
        question, comparison, contrast, label_a, label_b
    Contrast (A - B)
        cluster_id, start_ms, end_ms, duration_ms,
        peak_time_ms, peak_diff, mass, p_value, direction
    Condition A (descriptive, within cluster window)
        A_mean_auc, A_peak_auc, A_peak_time_ms
    Condition B (descriptive, within cluster window)
        B_mean_auc, B_peak_auc, B_peak_time_ms
    """

    rows = []

    diff = curves_a - curves_b

    for i, info in enumerate(results["cluster_information"], start=1):

        idx = info["indices"]

        # --------------------------------------------------
        # Contrast A - B (within cluster window)
        # --------------------------------------------------

        diff_cluster = diff[:, idx]
        diff_mean_cluster = diff_cluster.mean(axis=0)

        peak_local = int(np.argmax(np.abs(diff_mean_cluster)))
        peak_diff = float(diff_mean_cluster[peak_local])
        peak_time = float(times[idx[peak_local]])

        # --------------------------------------------------
        # Condition A (descriptive, same window)
        # --------------------------------------------------

        a_cluster = curves_a[:, idx]
        a_mean_auc = float(a_cluster.mean())
        a_mean_curve = a_cluster.mean(axis=0)
        a_peak_local = int(np.argmax(a_mean_curve))
        a_peak_auc = float(a_mean_curve[a_peak_local])
        a_peak_time = float(times[idx[a_peak_local]])

        # --------------------------------------------------
        # Condition B (descriptive, same window)
        # --------------------------------------------------

        b_cluster = curves_b[:, idx]
        b_mean_auc = float(b_cluster.mean())
        b_mean_curve = b_cluster.mean(axis=0)
        b_peak_local = int(np.argmax(b_mean_curve))
        b_peak_auc = float(b_mean_curve[b_peak_local])
        b_peak_time = float(times[idx[b_peak_local]])

        # --------------------------------------------------
        # Row
        # --------------------------------------------------

        rows.append(
            {
                "question": question,
                "comparison": comp_name,
                "contrast": contrast_name,
                "label_a": label_a,
                "label_b": label_b,
                "cluster_id": i,
                "start_ms": info["start_time"] * 1000,
                "end_ms": info["end_time"] * 1000,
                "duration_ms": info["duration"] * 1000,
                "peak_time_ms": peak_time * 1000,
                "peak_diff": peak_diff,
                "mass": info["mass"],
                "p_value": info["p_value"],
                "direction": info["direction"],
                "A_mean_auc": a_mean_auc,
                "A_peak_auc": a_peak_auc,
                "A_peak_time_ms": a_peak_time * 1000,
                "B_mean_auc": b_mean_auc,
                "B_peak_auc": b_peak_auc,
                "B_peak_time_ms": b_peak_time * 1000,
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# 9. RUN ONE CONTRAST
# ============================================================


def run_one_contrast(
    subject,
    category_comparison,
    question,
    contrast,
    subjects_root,
    group_data_dir,
    figures_dir,
):
    """
    Run one paired cluster contrast for one category comparison.

    Parameters
    ----------
    subject : str
        Kept for compat; used only for naming? No, we use subjects list.
    Actually we will pass subjects list instead.
    """
    raise NotImplementedError

def run_contrast_for_comparison(
    category_comparison,
    question,
    contrast,
    subjects,
    subjects_root,
    group_data_dir,
    figures_dir,
    table_dir,
):
    """
    Run one contrast (Q4 duration or Q5 relevance) for one
    category comparison.

    Returns
    -------
    table : pandas.DataFrame or None
        The cluster table for this contrast (empty if no clusters).
        None if the data could not be loaded.
    """

    comp_name = category_comparison["name"]

    # --------------------------------------------------------
    # Build analysis names for A and B
    # --------------------------------------------------------

    if question == "Q4":
        level_a = contrast["level_a"]
        level_b = contrast["level_b"]

        analysis_a = f"{comp_name}_duration_{level_a}ms"
        analysis_b = f"{comp_name}_duration_{level_b}ms"

        label_a = f"{level_a} ms"
        label_b = f"{level_b} ms"

    elif question == "Q5":
        level_a = contrast["level_a"]
        level_b = contrast["level_b"]

        analysis_a = f"{comp_name}_relevance_{level_a}"
        analysis_b = f"{comp_name}_relevance_{level_b}"

        label_a = str(level_a).capitalize()
        label_b = str(level_b).capitalize()

    else:
        raise ValueError(f"Unsupported question for contrasts: {question}")

    contrast_name = f"{comp_name}_{contrast['name']}"

    print()
    print("#" * 70)
    print(f"# {question} | {contrast_name}")
    print(f"# A = {label_a} | B = {label_b}")
    print("#" * 70)

    # --------------------------------------------------------
    # Load A and B across subjects
    # --------------------------------------------------------

    try:
        curves_a, times_a, _ = load_group_condition(
            subjects=subjects,
            subjects_root=subjects_root,
            question=question,
            analysis_name=analysis_a,
        )
    except FileNotFoundError as e:
        print(f"Skipping A: {e}")
        return None

    try:
        curves_b, times_b, _ = load_group_condition(
            subjects=subjects,
            subjects_root=subjects_root,
            question=question,
            analysis_name=analysis_b,
        )
    except FileNotFoundError as e:
        print(f"Skipping B: {e}")
        return None

    if not np.allclose(times_a, times_b):
        raise ValueError(f"Times of A and B differ for {contrast_name}.")

    times = times_a

    print(f"Subjects loaded: {curves_a.shape[0]}")
    print(f"Shape A: {curves_a.shape}")
    print(f"Shape B: {curves_b.shape}")

    # --------------------------------------------------------
    # Run paired cluster test
    # --------------------------------------------------------

    results = paired_cluster_sign_permutation_test(
        curves_a=curves_a,
        curves_b=curves_b,
        times=times,
        tail=TAIL,
        cluster_forming_alpha=CLUSTER_FORMING_ALPHA,
        cluster_alpha=CLUSTER_ALPHA,
        n_permutations=N_PERMUTATIONS,
        random_state=RANDOM_STATE,
        verbose=True,
    )

    # --------------------------------------------------------
    # Save NPZ
    # --------------------------------------------------------

    npz_path = group_data_dir / f"{question}_{contrast_name}_cluster-signperm_paired.npz"

    save_paired_cluster_results(
        output_path=npz_path,
        results=results,
        times=times,
        curves_a=curves_a,
        curves_b=curves_b,
        question=question,
        analysis_name=contrast_name,
        contrast_name=contrast["name"],
        label_a=label_a,
        label_b=label_b,
    )

    # --------------------------------------------------------
    # Plot
    # --------------------------------------------------------

    png_path = figures_dir / f"{question}_{contrast_name}_cluster-signperm_paired.png"

    plot_paired_cluster_results(
        curves_a=curves_a,
        curves_b=curves_b,
        times=times,
        results=results,
        label_a=label_a,
        label_b=label_b,
        title=f"[{question}] {contrast_name}",
        output_path=png_path,
    )

    # --------------------------------------------------------
    # Build cluster table for this contrast
    # --------------------------------------------------------

    table = build_cluster_table(
        results=results,
        curves_a=curves_a,
        curves_b=curves_b,
        times=times,
        question=question,
        contrast_name=contrast_name,
        comp_name=comp_name,
        label_a=label_a,
        label_b=label_b,
    )

    # --------------------------------------------------------
    # Save per-contrast CSV
    # --------------------------------------------------------

    csv_path = table_dir / f"{question}_{contrast_name}_cluster_table.csv"
    table.to_csv(csv_path, index=False)
    print(f"Cluster table saved to:\n{csv_path}")

    # --------------------------------------------------------
    # Print compact summary
    # --------------------------------------------------------

    if not table.empty:
        print()
        print("CLUSTER SUMMARY")
        print("-" * 70)
        for _, row in table.iterrows():
            print(
                f"  Cluster {int(row['cluster_id'])} | "
                f"{row['start_ms']:.0f}–{row['end_ms']:.0f} ms | "
                f"dir={row['direction']} | "
                f"peak diff={row['peak_diff']:.3f} @ "
                f"{row['peak_time_ms']:.0f} ms | "
                f"mass={row['mass']:.2f} | "
                f"p={row['p_value']:.4f}"
            )
    else:
        print()
        print("No significant clusters — table is empty.")

    return table


# ============================================================
# 10. DISPATCHER
# ============================================================

def run_question(
    run_mode,
    selected_comparisons,
    subjects,
    subjects_root,
    group_data_dir,
    figures_dir,
    table_dir,
):
    """
    Run all contrasts for a question, return a list of DataFrames.
    """

    if run_mode == "Q4":
        contrasts = Q4_CONTRASTS
    elif run_mode == "Q5":
        contrasts = Q5_CONTRASTS
    else:
        raise ValueError(f"Unsupported run_mode: {run_mode}")

    tables = []

    for comparison in selected_comparisons:
        for contrast in contrasts:
            table = run_contrast_for_comparison(
                category_comparison=comparison,
                question=run_mode,
                contrast=contrast,
                subjects=subjects,
                subjects_root=subjects_root,
                group_data_dir=group_data_dir,
                figures_dir=figures_dir,
                table_dir=table_dir,
            )

            if table is not None and not table.empty:
                tables.append(table)

    return tables


# ============================================================
# 11. MAIN
# ============================================================

if __name__ == "__main__":
    # --------------------------------------------------------
    # SUBJECTS
    # --------------------------------------------------------
    subjects = [
        "CA102",
        "CA103",
        "CA104",
        "CA106",
        "CA107",
        "CA109",
        "CA110",
        "CA111",
        "CA112",
        "CA113",
        "CA114",
        "CA116",
        "CA118",
        "CA121",
        "CA123",
        "CA124",
        "CA125",
        "CA126",
        "CA127",
        "CA128",
        "CA131",
        "CA132",
        "CA133",
        "CA134",
        "CA136",
        "CA138",
        "CA139",
        "CA140",
        "CA142",
        "CA144",
        "CA145",
        "CA146",
        "CA147",
        "CA148",
        "CA150",
        "CA151",
        "CA152",
        "CA154",
        "CA158",
        "CA160",
        "CA163",
        "CA166",
        "CA167",
        "CA169",
        "CA170",
        "CA172",
        "CA173",
        "CA174",
        "CA176",
        "CB001",
        "CB002",
        "CB003",
        "CB006",
        "CB008",
        "CB011",
        "CB012",
        "CB013",
        "CB015",
        "CB016",
        "CB019",
        "CB020",
        "CB022",
        "CB023",
        "CB024",
        "CB027",
        "CB028",
        "CB029",
        "CB030",
        "CB031",
        "CB035",
        "CB036",
        "CB038",
        "CB039",
        "CB040",
        "CB041",
        "CB042",
        "CB044",
        "CB045",
        "CB049",
        "CB050",
        "CB051",
        "CB056",
        "CB060",
        "CB061",
        "CB063",
        "CB065",
        "CB069",
        "CB071",
        "CB072",
        "CB073",
        "CB074",
        "CB078",
        "CB081",
        "CB084",
        "CB085",
        "CB999", 
        ]
    
    
    # --------------------------------------------------------
    # QUESTIONS TO RUN
    # --------------------------------------------------------
    #
    # "Q4" -> duration contrasts
    # "Q5" -> relevance contrasts
    #
    # --------------------------------------------------------

    RUN_MODES = ["Q4", "Q5"]

    # --------------------------------------------------------
    # COMPARISONS TO RUN
    # --------------------------------------------------------
    #
    # None            -> use the full library
    # list of names   -> subset
    # list of dicts   -> ad-hoc
    # --------------------------------------------------------

    COMPARISONS_TO_RUN = None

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
    # RESOLVE COMPARISONS
    # --------------------------------------------------------

    if COMPARISONS_TO_RUN is None:
        selected_comparisons = list(CATEGORY_COMPARISONS)
    else:
        library = {c["name"]: c for c in CATEGORY_COMPARISONS}
        selected_comparisons = []
        for entry in COMPARISONS_TO_RUN:
            if isinstance(entry, str):
                if entry not in library:
                    raise ValueError(
                        f"Comparison '{entry}' not found. "
                        f"Available: {sorted(library.keys())}"
                    )
                selected_comparisons.append(library[entry])
            elif isinstance(entry, dict):
                selected_comparisons.append(entry)
            else:
                raise ValueError(f"Invalid entry: {type(entry)}")

       # --------------------------------------------------------
    # HEADER
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("PAIRED CLUSTER-BASED SIGN PERMUTATION TEST")
    print("=" * 70)
    print(f"Tail: {TAIL}")
    print(f"Subjects: {subjects}")
    print(f"Run modes: {RUN_MODES}")
    print(f"Comparisons: {len(selected_comparisons)}")
    print(f"Permutations: {N_PERMUTATIONS}")

    # --------------------------------------------------------
    # LOOP (acumula tabelas)
    # --------------------------------------------------------

    master_tables = []

    for run_mode in RUN_MODES:
        print()
        print("#" * 70)
        print(f"# RUN MODE: {run_mode}")
        print("#" * 70)

        tables = run_question(
            run_mode=run_mode,
            selected_comparisons=selected_comparisons,
            subjects=subjects,
            subjects_root=subjects_root,
            group_data_dir=group_data_dir,
            figures_dir=figures_dir,
            table_dir=table_dir,
        )

        master_tables.extend(tables)

    # --------------------------------------------------------
    # MASTER TABLE
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("BUILDING MASTER CLUSTER TABLE")
    print("=" * 70)

    if master_tables:
        master_df = pd.concat(master_tables, ignore_index=True)

        master_path = table_dir / "ALL_contrasts_cluster_table.csv"
        master_df.to_csv(master_path, index=False)

        print(f"Master table saved to:\n{master_path}")
        print()
        print(f"Total clusters across all contrasts: {len(master_df)}")
        print()
        print("Breakdown by question:")
        print(master_df.groupby("question").size())
        print()
        print("Breakdown by direction (within question):")
        print(master_df.groupby(["question", "direction"]).size())

    else:
        print("No significant clusters found in any contrast.")
        master_df = pd.DataFrame()
        master_path = table_dir / "ALL_contrasts_cluster_table.csv"
        master_df.to_csv(master_path, index=False)
        print(f"Empty master table saved to:\n{master_path}")

    print()
    print("=" * 70)
    print("All contrast analyses completed")
    print("=" * 70)

# %%
# %%
"""
Summary plots — decoding CONTRASTS (differences) with cluster bars.

Each plot is one (question, contrast, kind):
    Q4 | 500 vs 1000 | Category vs Rest      -> 4 lines
    Q4 | 500 vs 1000 | Category vs Category  -> 6 lines
    Q5 | Target vs Relevant | Category vs Rest      -> 4 lines
    Q5 | Target vs Relevant | Category vs Category  -> 6 lines
    ...

Each line = mean difference (A - B) across subjects for one category
comparison, with ±SEM band. Bottom panel = significant cluster bars.

Reads:
  - {question}_{comp_name}_{contrast.name}_cluster-signperm_paired.npz
    Each has curves_a, curves_b, cluster_information.

Does NOT re-run any test — only reads and plots.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.append(str(Path(__file__).resolve().parent.parent))

from utils.paths import create_output_folders

sns.set_theme(style="whitegrid", context="notebook")


# ============================================================
# 1. USER SETTINGS
# ============================================================

RUN_MODES = ["Q4", "Q5"]

DISPLAY_TMIN = -0.1
DISPLAY_TMAX = 0.5

SKIP_MISSING = True


# ============================================================
# 2. COMPARISONS AND CONTRASTS
# ============================================================

ALL_CATEGORIES = ["faces", "objects", "fonts", "false_fonts"]

CATEGORY_LABELS = {
    "faces": "Faces",
    "objects": "Objects",
    "fonts": "Fonts",
    "false_fonts": "False Fonts",
}

PAIRS_1V1 = [
    ("faces", "objects"),
    ("faces", "fonts"),
    ("faces", "false_fonts"),
    ("objects", "fonts"),
    ("objects", "false_fonts"),
    ("fonts", "false_fonts"),
]


def make_1vrest_name(c):
    return f"{c}_vs_rest"


def make_1v1_name(a, b):
    return f"{a}_vs_{b}"


def pretty_1vrest_name(c):
    return f"{CATEGORY_LABELS[c]} vs Rest"


def pretty_1v1_name(a, b):
    return f"{CATEGORY_LABELS[a]} vs {CATEGORY_LABELS[b]}"


# ---- Contrasts ----
# These must match the ones used in the paired cluster script:
#   contrast["name"]     -> used in the .npz filename
#   contrast["level_a"]  -> label_a in the paired .npz
#   contrast["level_b"]  -> label_b in the paired .npz

Q4_CONTRASTS = [
    {"name": "500_vs_1000", "level_a": 500, "level_b": 1000},
    {"name": "500_vs_1500", "level_a": 500, "level_b": 1500},
    {"name": "1000_vs_1500", "level_a": 1000, "level_b": 1500},
]

Q5_CONTRASTS = [
    {"name": "target_vs_relevant", "level_a": "target", "level_b": "relevant"},
    {"name": "target_vs_irrelevant", "level_a": "target", "level_b": "irrelevant"},
    {"name": "relevant_vs_irrelevant", "level_a": "relevant", "level_b": "irrelevant"},
]


# ============================================================
# 3. PATHS
# ============================================================

def get_paths(subjects_root):
    subjects_root = Path(subjects_root)
    out = {
        "subjects_root": subjects_root,
        "group_data_dir": subjects_root / "Cohort_Results" / "Group_Data_Files",
        "figures_dir": subjects_root / "Cohort_Results" / "Figures" / "Summary_contrasts",
    }
    out["figures_dir"].mkdir(parents=True, exist_ok=True)
    return out


# ============================================================
# 4. LOADING
# ============================================================

def load_paired_npz(group_data_dir, question, contrast_name, skip_missing=True):
    """Load the paired .npz for a given (question, contrast_name)."""
    path = (Path(group_data_dir)
            / f"{question}_{contrast_name}_cluster-signperm_paired.npz")
    if not path.exists():
        if skip_missing:
            print(f"  [missing] {path.name}")
            return None
        raise FileNotFoundError(path)
    d = np.load(path, allow_pickle=True)
    curves_a = d["curves_a"].astype(float)
    curves_b = d["curves_b"].astype(float)
    return {
        "times": d["times"].astype(float),
        "diff_curves": curves_a - curves_b,
        "cluster_information": d["cluster_information"].tolist(),
        "label_a": str(d["label_a"]),
        "label_b": str(d["label_b"]),
    }


# ============================================================
# 5. PLOT
# ============================================================

def plot_contrast_summary(
    comparisons_dict,
    title,
    ylabel,
    output_path=None,
    tmin=None,
    tmax=None,
    colors=None,
    alpha_band=0.20,
    cluster_lw=4.5,
):
    """
    Plot mean difference (A - B) per comparison with cluster bars below.

    comparisons_dict : dict
        {label: {
            "times":          (n_times,),
            "diff_curves":    (n_subjects, n_times),
            "cluster_information": list of dicts,
        }}
    """
    labels = list(comparisons_dict.keys())
    n_labels = len(labels)

    if colors is None:
        colors = sns.color_palette("colorblind", n_colors=n_labels)

    fig = plt.figure(figsize=(11, 6.5))
    gs = fig.add_gridspec(
        2, 1,
        height_ratios=[4, max(1.0, 0.35 * n_labels)],
        hspace=0.10,
    )
    ax_top = fig.add_subplot(gs[0])
    ax_bot = fig.add_subplot(gs[1], sharex=ax_top)

    def _mask(t):
        m = np.ones_like(t, dtype=bool)
        if tmin is not None:
            m &= t >= tmin
        if tmax is not None:
            m &= t <= tmax
        return m

    # --- Top: difference curves ---
    for label, color in zip(labels, colors):
        d = comparisons_dict[label]
        t = d["times"]
        diff = d["diff_curves"]
        m = _mask(t)

        mean = diff.mean(axis=0)[m]
        if diff.shape[0] > 1:
            sem = diff.std(axis=0, ddof=1)[m] / np.sqrt(diff.shape[0])
        else:
            sem = np.zeros_like(mean)

        ax_top.plot(t[m] * 1000, mean, color=color, lw=1.8, label=label)
        ax_top.fill_between(t[m] * 1000, mean - sem, mean + sem,
                            color=color, alpha=alpha_band)

    ax_top.axhline(0, color="gray", ls="--", lw=1, label="zero")
    ax_top.axvline(0, color="gray", ls=":", lw=1)

    ax_top.set_ylabel(ylabel)
    ax_top.set_title(title)
    ax_top.legend(loc="best", fontsize=8)
    ax_top.grid(alpha=0.15)
    ax_top.tick_params(labelbottom=False)

    # --- Bottom: cluster bars ---
    for i, (label, color) in enumerate(zip(labels, colors)):
        y = n_labels - i
        for info in comparisons_dict[label]["cluster_information"]:
            ax_bot.plot(
                [info["start_time"] * 1000, info["end_time"] * 1000],
                [y, y],
                color=color,
                lw=cluster_lw,
                solid_capstyle="butt",
            )

    ax_bot.set_ylim(0.5, n_labels + 0.5)
    ax_bot.set_yticks([])
    ax_bot.set_xlabel("Time (ms)")
    ax_bot.grid(alpha=0.15, axis="x")

    x0 = (tmin if tmin is not None else -0.2) * 1000
    x1 = (tmax if tmax is not None else 2.0) * 1000
    ax_top.set_xlim(x0, x1)

    fig.tight_layout()

    if output_path is not None:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to:\n{output_path}")
        plt.close(fig)

    return fig


# ============================================================
# 6. BUILD PLOTS
# ============================================================

def _contrast_name(comp_name, contrast):
    return f"{comp_name}_{contrast['name']}"


def _contrast_label(question, contrast):
    if question == "Q4":
        return f"{contrast['level_a']} vs {contrast['level_b']}"
    elif question == "Q5":
        a = str(contrast["level_a"]).capitalize()
        b = str(contrast["level_b"]).capitalize()
        return f"{a} vs {b}"
    else:
        return contrast["name"]


def build_plot(
    question,
    contrast,
    kind,             # "1vrest" or "1v1"
    group_data_dir,
    figures_dir,
):
    """
    Build one plot for one (question, contrast, kind).

    kind = "1vrest" -> 4 lines (category vs rest)
    kind = "1v1"    -> 6 lines (category vs category)
    """
    # --- Which comparisons belong to this kind? ---
    if kind == "1vrest":
        comparisons = [(make_1vrest_name(c), pretty_1vrest_name(c))
                       for c in ALL_CATEGORIES]
    elif kind == "1v1":
        comparisons = [(make_1v1_name(a, b), pretty_1v1_name(a, b))
                       for a, b in PAIRS_1V1]
    else:
        raise ValueError(f"Unknown kind: {kind}")

    # --- Collect the differences ---
    comp_dict = {}
    for comp_name, pretty in comparisons:
        full = _contrast_name(comp_name, contrast)
        paired = load_paired_npz(
            group_data_dir=group_data_dir,
            question=question,
            contrast_name=full,
            skip_missing=SKIP_MISSING,
        )
        if paired is None:
            continue
        comp_dict[pretty] = {
            "times": paired["times"],
            "diff_curves": paired["diff_curves"],
            "cluster_information": paired["cluster_information"],
        }

    if not comp_dict:
        print(f"  No data for {question} | {contrast['name']} | {kind}")
        return None

    # --- Title / labels ---
    clabel = _contrast_label(question, contrast)
    ylabel = "AUC difference (A − B)"
    kind_label = "Category vs Rest" if kind == "1vrest" else "Category vs Category"
    title = f"{question} — {clabel} — {kind_label}"

    # --- Output ---
    contrast_safe = contrast["name"]
    out_path = figures_dir / f"{question}_{contrast_safe}_{kind}.png"

    plot_contrast_summary(
        comparisons_dict=comp_dict,
        title=title,
        ylabel=ylabel,
        output_path=out_path,
        tmin=DISPLAY_TMIN,
        tmax=DISPLAY_TMAX,
    )

    return out_path


# ============================================================
# 7. GENERATE ALL
# ============================================================

def generate_all_contrast_plots(subjects_root, run_modes=None):
    paths = get_paths(subjects_root)
    group_data_dir = paths["group_data_dir"]
    figures_dir = paths["figures_dir"]

    if run_modes is None:
        run_modes = ["Q4", "Q5"]

    for q in run_modes:
        if q == "Q4":
            contrasts = Q4_CONTRASTS
        elif q == "Q5":
            contrasts = Q5_CONTRASTS
        else:
            raise ValueError(f"Unknown question: {q}")

        print()
        print("=" * 70)
        print(f"{q} — {len(contrasts)} contrasts × 2 kinds (1vrest, 1v1)")
        print("=" * 70)

        for contrast in contrasts:
            for kind in ("1vrest", "1v1"):
                build_plot(
                    question=q,
                    contrast=contrast,
                    kind=kind,
                    group_data_dir=group_data_dir,
                    figures_dir=figures_dir,
                )


# ============================================================
# 8. MAIN
# ============================================================

if __name__ == "__main__":

    subjects_root = Path(
        "/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE_OUTPUT"
    )

    RUN_MODES = ["Q4", "Q5"]

    print("=" * 70)
    print("SUMMARY PLOTS — CONTRASTS (differences) with cluster bars")
    print("=" * 70)
    print(f"Subjects root : {subjects_root}")
    print(f"Run modes     : {RUN_MODES}")
    print(f"Display window: {DISPLAY_TMIN} to {DISPLAY_TMAX} s")

    generate_all_contrast_plots(
        subjects_root=subjects_root,
        run_modes=RUN_MODES,
    )

    print()
    print("=" * 70)
    print("All contrast summary plots done.")
    print("=" * 70)
# %%