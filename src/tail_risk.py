"""尾部风险与失败上界分析。

本模块在原始 ``CVaR(L)`` 的基础上，进一步支持更贴近设计目标的尾部口径：
- ``raw_lateness``: 直接对最大延期 L 求 VaR / CVaR；
- ``positive_part_lateness``: 对 ``(L-τ0)_+`` 求 VaR / CVaR；
- ``shortfall``: 直接对截止短缺量 ``S_τ`` 求 VaR / CVaR。

这样可以避免“提前很多也被当成奖励”的目标偏差。
"""

from __future__ import annotations

from typing import Iterable, Any
import math
import numpy as np


TAIL_MODE_RAW_LATENESS = 'raw_lateness'
TAIL_MODE_POSITIVE_LATENESS = 'positive_part_lateness'
TAIL_MODE_SHORTFALL = 'shortfall'


def _as_float_array(x: np.ndarray | Iterable[float]) -> np.ndarray:
    return np.asarray(x, dtype=float).reshape(-1)


def transform_lateness_samples(samples: np.ndarray | Iterable[float], mode: str = TAIL_MODE_RAW_LATENESS, tau0: float = 0.0) -> np.ndarray:
    arr = _as_float_array(samples)
    mode_norm = str(mode or TAIL_MODE_RAW_LATENESS).strip().lower()
    if mode_norm in {TAIL_MODE_RAW_LATENESS, 'lateness', 'raw'}:
        return arr
    if mode_norm in {TAIL_MODE_POSITIVE_LATENESS, 'positive_lateness', 'lateness_positive_part', 'positive_part'}:
        return np.maximum(arr - float(tau0), 0.0)
    raise ValueError(f'未知 lateness 尾部风险口径: {mode}')


def empirical_var(samples: np.ndarray, beta: float, *, mode: str = TAIL_MODE_RAW_LATENESS, tau0: float = 0.0) -> float:
    """经验分位数 VaR（Value at Risk，风险价值）。"""
    arr = transform_lateness_samples(samples, mode=mode, tau0=tau0)
    return float(np.quantile(arr, beta))



def empirical_cvar(samples: np.ndarray, beta: float, *, mode: str = TAIL_MODE_RAW_LATENESS, tau0: float = 0.0) -> float:
    """经验 CVaR。

    对离散样本，直接取大于等于 VaR_beta 的尾部样本均值。
    支持 raw lateness 与正部 lateness 两种口径。
    """
    arr = transform_lateness_samples(samples, mode=mode, tau0=tau0)
    return empirical_cvar_upper_tail(arr, beta)



def empirical_var_shortfall(shortfalls: np.ndarray, beta: float) -> float:
    arr = _as_float_array(shortfalls)
    return float(np.quantile(arr, beta))



def empirical_cvar_shortfall(shortfalls: np.ndarray, beta: float) -> float:
    arr = _as_float_array(shortfalls)
    return empirical_cvar_upper_tail(arr, beta)


def empirical_cvar_upper_tail(samples: np.ndarray | Iterable[float], beta: float) -> float:
    """Empirical upper-tail CVaR/expected shortfall.

    Averaging all samples greater than or equal to VaR is badly diluted when the
    distribution has an atom at VaR, e.g. many zero positive-lateness samples.
    This implementation averages the largest ``1-beta`` probability mass, with
    fractional weighting for non-integer sample counts.
    """
    arr = _as_float_array(samples)
    n = int(arr.size)
    if n <= 0:
        return float("nan")
    beta = float(beta)
    if beta <= 0.0:
        return float(np.mean(arr))
    if beta >= 1.0:
        return float(np.max(arr))
    tail_mass = max(1e-12, (1.0 - beta) * n)
    desc = np.sort(arr)[::-1]
    full = int(math.floor(tail_mass))
    frac = float(tail_mass - full)
    total = float(np.sum(desc[:full])) if full > 0 else 0.0
    if frac > 1e-12 and full < n:
        total += frac * float(desc[full])
    if full <= 0 and frac <= 1e-12:
        total = float(desc[0])
        tail_mass = 1.0
    return float(total / tail_mass)



def evaluate_tail_metric(
    lateness: np.ndarray,
    shortfalls: np.ndarray,
    *,
    beta: float,
    mode: str = TAIL_MODE_POSITIVE_LATENESS,
    tau0: float = 0.0,
) -> dict[str, Any]:
    """统一计算当前设计口径下的尾部风险指标。"""
    mode_norm = str(mode or TAIL_MODE_POSITIVE_LATENESS).strip().lower()
    if mode_norm in {TAIL_MODE_SHORTFALL, 's_tau', 's_tau_shortfall'}:
        var_val = empirical_var_shortfall(shortfalls, beta)
        cvar_val = empirical_cvar_shortfall(shortfalls, beta)
        metric_samples = _as_float_array(shortfalls)
        metric_name = 'shortfall'
        display_name = 'CVaR_beta(S_tau)'
    else:
        transformed = transform_lateness_samples(lateness, mode=mode_norm, tau0=tau0)
        var_val = float(np.quantile(transformed, beta))
        cvar_val = empirical_cvar_upper_tail(transformed, beta)
        metric_samples = transformed
        metric_name = TAIL_MODE_POSITIVE_LATENESS if mode_norm in {TAIL_MODE_POSITIVE_LATENESS, 'positive_lateness', 'lateness_positive_part', 'positive_part'} else TAIL_MODE_RAW_LATENESS
        display_name = 'CVaR_beta((L-tau0)_+)' if metric_name == TAIL_MODE_POSITIVE_LATENESS else 'CVaR_beta(L)'
    return {
        'tail_metric_mode': metric_name,
        'tail_metric_display_name': display_name,
        'tail_metric_tau0': float(tau0),
        'tail_metric_mean': float(np.mean(metric_samples)) if metric_samples.size else 0.0,
        'tail_metric_var': float(var_val),
        'tail_metric_cvar': float(cvar_val),
    }



def shortfall_mgf(shortfalls: np.ndarray, theta: float) -> float:
    """短缺量 S_tau 的经验矩母函数 M(theta)=E[e^{theta S_tau}]。"""
    s = np.asarray(shortfalls, dtype=float)
    return float(np.mean(np.exp(theta * s)))



def chernoff_failure_upper_bound(shortfalls: np.ndarray, theta: float) -> float:
    """Chernoff 型失败上界。"""
    mgf = shortfall_mgf(shortfalls, theta)
    return float(min(1.0, math.exp(math.log(max(mgf, 1e-300)) - theta)))



def scan_chernoff_failure_bound(shortfalls: np.ndarray, theta_grid: Iterable[float]) -> dict[str, Any]:
    """在一组 theta 上扫描 Chernoff 失败上界，并返回最优值。"""
    bounds = []
    for theta in theta_grid:
        theta = float(theta)
        if theta <= 0:
            continue
        ub = chernoff_failure_upper_bound(shortfalls, theta)
        bounds.append({'theta': theta, 'fail_prob_upper_bound': float(ub)})
    if not bounds:
        return {'theta_grid': [], 'best_theta': None, 'best_fail_prob_upper_bound': None}
    best = min(bounds, key=lambda item: item['fail_prob_upper_bound'])
    return {
        'theta_grid': bounds,
        'best_theta': float(best['theta']),
        'best_fail_prob_upper_bound': float(best['fail_prob_upper_bound']),
        'best_success_prob_lower_bound': float(1.0 - best['fail_prob_upper_bound']),
    }
