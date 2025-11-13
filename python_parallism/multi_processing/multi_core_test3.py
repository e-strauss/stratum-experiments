import math
import time
import numpy as np
import multiprocessing as mp
from multiprocessing import shared_memory

def generate_text_data(n_items: int, avg_len: int = 100) -> list[str]:
    """Generate list of text entries of roughly avg_len characters."""
    words = ["word" + str(i) for i in range(1000)]
    out = []
    for i in range(n_items):
        s = " ".join(words[j % len(words)] for j in range(avg_len // 5))
        out.append(s)
    return out

def heavy_compute_text(data: list[str], n_iters: int = 10) -> float:
    """Compute something CPU-heavy on text data, similar complexity per element."""
    total = 0.0
    for _ in range(n_iters):
        s = 0.0
        for txt in data:
            # do lightweight text processing + math
            h = sum(ord(c) for c in txt[:100])  # char-level op
            s += math.sin(h % 1000) ** 2 + math.sqrt(abs(h % 100))
        total += s
    return total

def worker_pickled(data, n_iters):
    heavy_compute_text(data, n_iters)

def worker_shared(name: str, size: int, n_iters: int):
    shm = shared_memory.SharedMemory(name=name)
    try:
        # copy bytes out immediately, then free the mmap
        b = bytes(shm.buf[:size])        # make a copy (no more view)
        data = b.decode("utf-8").split("\0")
        del b
        heavy_compute_text(data, n_iters)
    finally:
        shm.close()

def benchmark_text(n_items=10000, avg_len=100, n_iters=5, n_proc=2):
    data = generate_text_data(n_items, avg_len)

    # --- measure pickling transfer ---
    t0 = time.perf_counter()
    start = time.perf_counter()
    procs = [mp.Process(target=worker_pickled, args=(data, n_iters)) for _ in range(n_proc)]
    for p in procs: p.start()
    for p in procs: p.join()
    pickled_time = time.perf_counter() - start

    # --- measure shared memory transfer ---
    joined = "\0".join(data)
    encoded = joined.encode("utf-8")
    shm = shared_memory.SharedMemory(create=True, size=len(encoded))
    shm.buf[:len(encoded)] = encoded

    start = time.perf_counter()
    procs = [mp.Process(target=worker_shared, args=(shm.name, len(encoded), n_iters)) for _ in range(n_proc)]
    for p in procs: p.start()
    for p in procs: p.join()
    shared_time = time.perf_counter() - start
    shm.close(); shm.unlink()

    # --- measure single-core baseline ---
    start = time.perf_counter()
    for _ in range(n_proc):
        heavy_compute_text(data, n_iters)
    single_time = time.perf_counter() - start

    print(f"Dataset: {n_items} × ~{avg_len} chars, {n_proc} workers")
    print(f"Single-core:             {single_time:.3f} s")
    print(f"Multiprocessing pickled: {pickled_time:.3f} s")
    print(f"Multiprocessing shared:  {shared_time:.3f} s")
    print(f"Speedup (shared vs single): {single_time/shared_time:.2f}×")
    print(f"Overhead (pickled vs shared): {pickled_time/shared_time:.2f}× slower")

if __name__ == "__main__":
    benchmark_text(n_items=500000, avg_len=500, n_iters=1, n_proc=6)