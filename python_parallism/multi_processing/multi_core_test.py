import math
import time
import numpy as np
from multiprocessing import Process, shared_memory


def heavy_compute(x: np.ndarray, n_iters: int = 10) -> float:
    """CPU-heavy pure Python loop (GIL-bound)."""
    out = 0.0
    for _ in range(n_iters):
        s = 0.0
        for val in x:
            s += math.sin(val) ** 2 + math.sqrt(abs(val))
        out += s
    return out


def worker_pickled(x: np.ndarray, n_iters: int):
    heavy_compute(x, n_iters)


def worker_shared(name: str, shape, n_iters: int):
    shm = shared_memory.SharedMemory(name=name)
    x = np.ndarray(shape, dtype=np.float64, buffer=shm.buf)
    heavy_compute(x, n_iters)
    shm.close()


def benchmark_single(x, n_iters: int, n_procs: int):
    """Single process doing equivalent total work as n_procs workers."""
    t0 = time.perf_counter()
    for _ in range(n_procs):
        heavy_compute(x, n_iters)
    t1 = time.perf_counter()
    return t1 - t0


def benchmark_pickled(x, n_iters: int, n_procs: int):
    """Spawn n_procs processes that each get their own pickled copy of x."""
    t0 = time.perf_counter()
    procs = [Process(target=worker_pickled, args=(x, n_iters)) for _ in range(n_procs)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    t1 = time.perf_counter()
    return t1 - t0


def benchmark_shared(x, n_iters: int, n_procs: int):
    """Spawn n_procs processes that read from shared memory."""
    shm = shared_memory.SharedMemory(create=True, size=x.nbytes)
    shared_arr = np.ndarray(x.shape, dtype=x.dtype, buffer=shm.buf)
    shared_arr[:] = x[:]

    t0 = time.perf_counter()
    procs = [Process(target=worker_shared, args=(shm.name, x.shape, n_iters)) for _ in range(n_procs)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    t1 = time.perf_counter()

    shm.close()
    shm.unlink()
    return t1 - t0


def adaptive_size(target_time=1.0, n_iters=3):
    """Increase data size until single-thread compute takes ~target_time."""
    size = 10_000
    while True:
        x = np.random.randn(size)
        t = benchmark_single(x, n_iters, n_procs=1)
        if t > target_time:
            return size, n_iters
        size = int(size * 1.5)


def main(n_procs: int = 2, target_time: float = 2.0):
    np.set_printoptions(suppress=True)
    size, n_iters = adaptive_size(target_time=target_time)
    print(f"Adaptive size selected: {size:,} elements × {n_iters} iterations\n")

    x = np.random.randn(size)
    print(f"Size of array in Bytes: {x.nbytes:,}")

    t1 = benchmark_single(x, n_iters, n_procs)
    t2 = benchmark_pickled(x, n_iters, n_procs)
    t3 = benchmark_shared(x, n_iters, n_procs)

    print(f"\nBenchmark Results ({n_procs} workers):")
    print(f"Single-core (×{n_procs} work):   {t1:8.3f} s")
    print(f"Multiprocessing pickled:          {t2:8.3f} s")
    print(f"Multiprocessing shared:           {t3:8.3f} s")
    print()
    print(f"Speedup (shared vs single):        {t1 / t3:5.2f}×")
    print(f"Overhead (pickled vs shared):      {t2 / t3:5.2f}× slower")


if __name__ == "__main__":
    main(n_procs=4)  # ← change this to test with any number of processes