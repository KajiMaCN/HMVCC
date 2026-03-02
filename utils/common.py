import os
import random
import time
from typing import List, Tuple

import numpy as np
import torch


GLOBAL_SEED = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def now_str() -> str:
    return time.strftime("%Y%m%d_%H%M%S", time.localtime())


def split_train_val(items: List, val_ratio: float, seed: int):
    if len(items) == 0:
        return [], []
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(items))
    items = [items[i] for i in perm]
    n_val = int(round(len(items) * val_ratio))
    n_val = max(1, n_val) if len(items) >= 10 else max(0, n_val)
    val = items[:n_val]
    train = items[n_val:]
    return train, val


def sample_pos(items: List, n: int, seed: int):
    if len(items) <= n:
        return items
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(items), size=n, replace=False)
    return [items[i] for i in idx]


def mean_std(values: List[float]) -> Tuple[float, float]:
    return float(np.mean(values)), float(np.std(values))

