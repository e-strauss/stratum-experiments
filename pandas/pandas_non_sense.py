import skrub
import pandas as pd
import numpy as np
from time import time
import gc

import uuid

def format_bytes(size: int) -> str:
    """Format bytes into a human-readable string (KB, MB, GB, etc.)."""
    for unit in ["B", "KB", "MB", "GB", "TB", "PB"]:
        if size < 1024:
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} PB"


n = 5
size = 50_000_000

def large_frame(ncols: int):
    name = uuid.uuid4()
    large_cols = {f"col_{name}_{i}": np.random.rand(size) for i in range(ncols)}
    print(format_bytes(next(iter(large_cols.values())).nbytes*ncols))
    return pd.DataFrame(large_cols, copy=False)

cols = [large_frame(1) for _ in range(n)]

t0 = time()
df_new1 = pd.concat(cols, axis=1)
t1 = time()
print(f"Time to concat {n} large single column frames : {t1-t0:.2f}s")

t0 = time()
df_new2 = pd.concat(cols, axis=1, copy=True)
t1 = time()
print(f"Time to concat (copy=True) {n} large single column frames : {t1-t0:.2f}s")

t0 = time()
df_new3 = pd.concat(cols, axis=1, copy=False)
t1 = time()
print(f"Time to concat (copy=False) {n} large single column frames : {t1-t0:.2f}s")

col0 = skrub.X(cols[0])
other = [skrub.as_data_op(col) for col in cols[1:]]

t0 = time()
df_new4 = col0.skb.concat(other, axis=1)
t1 = time()
print(f"Time to concat {n} large single column frames in Skrub: {t1-t0:.2f}s")