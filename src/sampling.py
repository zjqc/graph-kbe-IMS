"""sampling.py
无偏宏观抽样工具：
- 多元超几何：从计数库存无放回抽取（代表“无偏选择”）
- 多项分配：启动数按PMF落入剩余时间分箱
"""

from __future__ import annotations
import numpy as np

def multivariate_hypergeometric(counts: np.ndarray, draws: int, rng: np.random.Generator) -> np.ndarray:
    counts = counts.astype(int)
    m = counts.size
    if draws <= 0:
        return np.zeros_like(counts)
    total = int(counts.sum())
    if draws >= total:
        return counts.copy()
    x = np.zeros_like(counts)
    remaining_total = total
    remaining_draws = draws
    for i in range(m-1):
        ngood = int(counts[i])
        nbad = int(remaining_total - ngood)
        if remaining_draws <= 0:
            break
        xi = int(rng.hypergeometric(ngood, nbad, remaining_draws))
        xi = min(xi, ngood)
        x[i] = xi
        remaining_total -= ngood
        remaining_draws -= xi
    x[-1] = remaining_draws
    return x

def multinomial_counts(n: int, pmf: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if n <= 0:
        return np.zeros_like(pmf, dtype=int)
    p = pmf.copy()
    p[0] = 0.0
    s = p.sum()
    if s <= 0:
        a = np.zeros_like(pmf, dtype=int); a[1] = n; return a
    p /= s
    a_core = rng.multinomial(n, p[1:])
    a = np.zeros_like(pmf, dtype=int)
    a[1:] = a_core
    return a
