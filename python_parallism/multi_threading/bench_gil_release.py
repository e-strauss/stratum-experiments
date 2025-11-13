import os
print(f"Numpy / BLAS Cores are set to {os.getenv('OMP_NUM_THREADS')}")
import numpy as np
import threading
import time

def task_svd(a): np.linalg.svd(a, full_matrices=False)
def task_inv(a): np.linalg.inv(a)
def task_det(a): np.linalg.det(a)
def task_eig(a): np.linalg.eig(a)
def task_qr(a): np.linalg.qr(a)
def task_matmul(a): a @ a  # or np.dot(a, a)
def task_cholesky(a): np.linalg.cholesky(a @ a.T + np.eye(a.shape[0])*1e-3)
def task_1(a):
    np.sin(a, out=a)
    np.exp(a, out=a)
    np.tanh(a, out=a)
    np.sqrt(np.abs(a), out=a)


def task(a):
    task_svd(a)

def bench(n=3000, n_threads=2):
    a_list = [np.random.randn(n, n) for _ in range(n_threads)]
    task(a_list[0][:100, :100])

    # --- Multithreaded version ---
    print("Init and Warm-up done. Benchmark starts now!")
    t0 = time.perf_counter()
    threads = [threading.Thread(target=task, args=(a,)) for a in a_list]
    for t in threads: t.start()
    for t in threads: t.join()
    t_mt = time.perf_counter() - t0

    # --- Sequential version ---
    t0 = time.perf_counter()
    print("sequential starts")
    for a in a_list:
        task(a)
    t_seq = time.perf_counter() - t0

    print(f"Matrix size: {n}x{n}")
    print(f"Threads: {n_threads}")
    print(f"Threads (shared addr, GIL released): {t_mt:.3f}s")
    print(f"Sequential (single thread):          {t_seq:.3f}s")
    print(f"Speedup: {t_seq/t_mt:.2f}×")


import sys

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3200
    n_threads = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    bench(n, n_threads)