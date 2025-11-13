import subprocess
import os
import re
import itertools
import time
from datetime import datetime
import csv

SCRIPT = "bench_gil_release.py"
OUTPUT_CSV = "benchmark_results_svd_2500.csv"

header = ["timestamp", "blas_cores", "num_tasks", "matrix_size", "t_mt", "t_seq"]
if not os.path.exists(OUTPUT_CSV):
    with open(OUTPUT_CSV, "w", newline="") as f:
        csv.writer(f).writerow(header)


def run_benchmark(blas_cores, n_threads, n):
    """Run the benchmark as subprocess with controlled env vars."""
    env = os.environ.copy()
    for var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
        env[var] = str(blas_cores)

    cmd = ["python", SCRIPT, str(n), str(n_threads)]
    print(f"\n=== Running: cores={blas_cores}, threads={n_threads} ===")

    # Run subprocess, capture stdout
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0

    if proc.returncode != 0:
        print(f"Error in run (cores={blas_cores}, threads={n_threads}):\n{proc.stderr}")
        return None

    stdout = proc.stdout
    print(stdout)

    # Extract results from printouts
    match_mt = re.search(r"Threads \(shared addr, GIL released\): ([\d.]+)s", stdout)
    match_seq = re.search(r"Sequential \(single thread\):\s+([\d.]+)s", stdout)


    if not (match_mt and match_seq):
        print(f"Could not parse results for cores={blas_cores}, threads={n_threads}")
        return None

    return {
        "blas_cores": blas_cores,
        "n_threads": n_threads,
        "t_mt": float(match_mt.group(1)),
        "t_seq": float(match_seq.group(1)),
        "matrix_size": n,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }


def main():
    # Define experiment grid
    thread_counts = [2, 3]
    blas_cores = [1, 2, 4, 8]
    n = 3200

    results = []
    for n_threads, blas_cores in itertools.product(thread_counts,blas_cores,):
        result = run_benchmark(blas_cores, n_threads, n)
        if result:
            results.append(result)
            with open(OUTPUT_CSV, "a", newline="") as f:
                csv.writer(f).writerow([
                    result["timestamp"], result["blas_cores"], result["n_threads"],
                    result["matrix_size"], result["t_mt"], result["t_seq"],
                ])

    print(f"\nAll experiments finished. Results saved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()