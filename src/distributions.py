"""概率分布与统计下界工具。"""

from __future__ import annotations

import math
import numpy as np


def discretize_trunc_normal_pmf(
    mu_min: float,
    sigma_min: float,
    delta_min: float,
    r_max: int | None = None,
    tail_sigma: float = 4.0,
) -> np.ndarray:
    """将截断正态分布离散为以 Δ 为步长的 PMF。

    参数说明
    --------
    mu_min, sigma_min:
        连续时间正态分布的均值与标准差（单位：分钟）。
    delta_min:
        离散化步长 Δ，可以是 1.0、0.5、0.2 等任意正数。
    r_max:
        最大支持长度（以“步”为单位）。若不提供，则根据 ``mu + tail_sigma*sigma`` 自动截断。

    返回
    ----
    长度为 r_max+1 的数组，其中：
    - 下标 0 始终保留不用；
    - 下标 r 表示“持续 r 个离散步长”的概率。
    """
    from scipy.stats import norm

    if sigma_min <= 0:
        raise ValueError("sigma_min 必须为正")
    if delta_min <= 0:
        raise ValueError("delta_min 必须为正")

    if r_max is None:
        upper = max(mu_min + tail_sigma * sigma_min, delta_min)
        r_max = int(math.ceil(upper / delta_min)) + 1

    z0 = (-mu_min) / sigma_min
    trunc_mass = 1.0 - norm.cdf(z0)
    pmf = np.zeros(int(r_max) + 1, dtype=float)
    if trunc_mass <= 0:
        pmf[1] = 1.0
        return pmf

    for r in range(1, int(r_max) + 1):
        a = (r - 1) * delta_min
        b = r * delta_min
        za = (a - mu_min) / sigma_min
        zb = (b - mu_min) / sigma_min
        pmf[r] = max(0.0, (norm.cdf(zb) - norm.cdf(za)) / trunc_mass)

    s = pmf.sum()
    if s <= 0:
        pmf[1] = 1.0
    else:
        pmf /= s
    return pmf



def lcb_clopper_pearson(k: int, n: int, delta: float) -> float:
    """Clopper–Pearson 单侧下置信界。"""
    from scipy.stats import beta

    if not (0 <= k <= n):
        raise ValueError("k 必须在 [0,n] 内")
    if not (0 < delta < 1):
        raise ValueError("delta 必须在 (0,1) 内")
    if k == 0:
        return 0.0
    return float(beta.ppf(delta, k, n - k + 1))
