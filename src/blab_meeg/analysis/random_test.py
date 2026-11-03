# %%
# ============================================================
# Q7 Benchmark — how many cores per subject?
# ============================================================
#
# Runs Q7 on ONE subject with different N_JOBS values
# and reports the wall-clock time for each.
# ============================================================

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import time
from pathlib import Path

import numpy as np
import mne

sys.path.append(str(Path(__file__).resolve().parent.parent))
from utils.paths import create_output_folders

# Import the Q7 module (adjust filename to your actual script)
import importlib.util

Q7_SCRIPT_PATH = Path(__file__).parent / "temporalization_general.py"   # <-- CHANGE
spec = importlib.util.spec_from_file_location("q7", Q7_SCRIPT_PATH)
q7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q7)


# ============================================================
# Config for the benchmark
# ============================================================

SUBJECT = "CA106"                   # any subject you have
METHOD = "grad"
DURATIONS_TO_TEST = [500]           # 500 is the fastest, good for benchmarking
N_JOBS_TO_TEST = [1, 2, 4, 8]       # adjust to your CPU
REPEAT = 1                          # increase to 2-3 for stability


# ============================================================
# Load epochs ONCE (shared across all benchmark runs)
# ============================================================

out_paths = create_output_folders(subject=SUBJECT)
epochs = q7.load_phase2_epochs(
    subject=SUBJECT,
    out_paths=out_paths,
    method=METHOD,
)


# ============================================================
# Build one analysis per duration (Part 1, no relevance)
# ============================================================

comparison = q7.make_1v1("faces", "objects")

analyses = q7.build_q7_analyses(
    comparisons=[comparison],
    durations=DURATIONS_TO_TEST,
    relevances=["target"],           # ignored when ANALYSIS_PART == 1
    q7_mode="full_window",
    analysis_part=1,
    pre_stimulus_ms=-200,
    post_stimulus_test_ms=500,
)

analysis = analyses[0]
print()
print(f"Benchmark analysis: {analysis['name']}")
print(f"Train window: {analysis['train_window']}")
print(f"Test window : {analysis['test_window']}")
print()


# ============================================================
# Run with different N_JOBS
# ============================================================

results = []

for n_jobs in N_JOBS_TO_TEST:
    print()
    print("=" * 70)
    print(f"N_JOBS = {n_jobs}")
    print("=" * 70)

    times = []
    for rep in range(REPEAT):
        t0 = time.perf_counter()

        _ = q7.temporal_generalization(
            epochs=epochs,
            condition_a=analysis["condition_a"],
            condition_b=analysis["condition_b"],
            train_window=analysis["train_window"],
            test_window=analysis["test_window"],
            classifier_name=q7.CLASSIFIER,
            method=METHOD,
            n_splits=q7.N_SPLITS,
            balance_mode=q7.BALANCE_MODE,
            balance_threshold=q7.BALANCE_THRESHOLD,
            n_balancing_repetitions=q7.N_BALANCING_REPETITIONS,
            base_random_state=q7.BASE_RANDOM_STATE,
            tgm_mode=q7.TGM_MODE,
            n_jobs=n_jobs,
            duration_ms=analysis.get("duration_ms", None),
        )

        elapsed = time.perf_counter() - t0
        times.append(elapsed)
        print(f"  rep {rep+1}: {elapsed:.1f} s")

    mean_t = float(np.mean(times))
    results.append((n_jobs, mean_t))
    print(f"  --> mean: {mean_t:.1f} s")


# ============================================================
# Summary
# ============================================================

print()
print("=" * 70)
print("BENCHMARK SUMMARY")
print("=" * 70)
print(f"Subject: {SUBJECT}")
print(f"Analysis: {analysis['name']}")
print(f"TGM_MODE: {q7.TGM_MODE}")
print()
print(f"{'N_JOBS':>8} | {'Time (s)':>10} | {'Speedup':>10} | {'Efficiency':>12}")
print("-" * 50)

t1 = results[0][1]
for n_jobs, t in results:
    speedup = t1 / t
    efficiency = speedup / n_jobs * 100
    print(f"{n_jobs:>8} | {t:>10.1f} | {speedup:>10.2f}x | {efficiency:>10.0f}%")

print()
print("Efficiency = speedup / N_JOBS. 100% = perfect scaling.")
print("If efficiency drops below ~50%, adding more cores is not worth it.")

# %%