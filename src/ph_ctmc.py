r"""PH-CTMC 分布拟合与公共工具。

本模块为真正的连续时间 PH-CTMC（Phase-Type Continuous-Time Markov Chain，
位相型连续时间马尔可夫链）仿真器提供两类基础能力：

1. 将“均值 + 标准差”形式的工程时间参数近似拟合为 PH 分布；
2. 提供 PH 分布的采样与报告字段，便于把理论模型、代码实现和输出结果对齐。

当前实现采用**Erlang 型 PH** 作为主近似：
- 当给定目标均值 \(\mu\) 与标准差 \(\sigma\) 时，目标变异系数为
  \(cv = \sigma / \mu\)。
- Erlang(k, rate) 分布满足均值 \(k/rate\)，方差 \(k/rate^2\)，故其
  \(cv = 1/\sqrt{k}\)。
- 于是可以通过选择阶段数 k，并令 \(rate = k/\mu\)，构造一个真正的
  PH 分布来逼近目标时长分布。

为什么这里不直接保留“连续正态 + 事件驱动”？
----------------------------------------------
因为那样只能得到一个连续时间离散事件仿真器，却不能保证底层状态过程仍然是
马尔可夫的；而只要把时长写成 PH 分布，阶段变量纳入状态，整个系统就可以严格
嵌入连续时间马尔可夫链框架。

注意
----
对于极小 CV（Coefficient of Variation，变异系数）的分布，若严格匹配需要很大
的 Erlang 阶数。为了保证仿真在工程上可运行，本模块提供 ``max_phases`` 截断参数。
因此：
- 当 ``max_phases`` 足够大时，PH 拟合更精确；
- 当 ``max_phases`` 取较小值时，仍然是“真正的 PH-CTMC 仿真器”，但对原始均值/方差
  的逼近会稍粗。
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from typing import Any
import numpy as np


@dataclass(frozen=True)
class PHSpec:
    """Erlang 型 PH 分布参数。

    参数
    ----
    kind:
        当前固定为 ``"erlang"``，保留该字段是为了未来扩展到 Coxian、Hyper-Erlang 等。
    phases:
        PH 阶段数，也就是串联指数阶段的数量。
    rate:
        每个指数阶段的跳变率。
    mean_min, std_min:
        目标均值与目标标准差（单位：分钟）。
    approx_mean_min, approx_std_min:
        实际采用的 PH 分布所对应的均值和标准差。
    target_cv, approx_cv:
        目标与近似的变异系数。
    truncation_used:
        是否因为 ``max_phases`` 限制而发生了阶段数截断。
    """

    kind: str
    phases: int
    rate: float
    mean_min: float
    std_min: float
    approx_mean_min: float
    approx_std_min: float
    target_cv: float
    approx_cv: float
    truncation_used: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ActivePHToken:
    """活动中的 PH 服务/运输实体的局部分布状态。"""

    phases_left: int
    rate: float



def fit_erlang_ph(mean_min: float, std_min: float, max_phases: int = 60) -> PHSpec:
    """将均值-标准差参数拟合为 Erlang 型 PH 分布。

    推导
    ----
    Erlang(k, λ) 的均值与标准差满足：
        E[T] = k / λ
        Std[T] = sqrt(k) / λ
        CV[T] = 1 / sqrt(k)

    若目标 CV = std / mean，则可取
        k* ≈ 1 / CV^2
    再令
        λ = k / mean

    由于 k 必须为正整数，因此实际采用
        k = round(1 / CV^2)
    并可选地截断到 ``max_phases``。
    """
    if mean_min <= 0:
        raise ValueError("mean_min 必须为正数。")
    if std_min <= 0:
        # 若标准差给得过小，则退化为单阶段指数近似时会失真过大；
        # 这里用一个极小正数避免数值错误，同时仍可产生极大相数的 Erlang 拟合。
        std_min = 1e-9
    if max_phases <= 0:
        raise ValueError("max_phases 必须为正整数。")

    target_cv = float(std_min / mean_min)
    raw_k = max(1, int(round(1.0 / max(target_cv ** 2, 1e-12))))
    phases = int(min(max_phases, raw_k))
    rate = float(phases / mean_min)

    approx_mean = float(phases / rate)
    approx_std = float(math.sqrt(phases) / rate)
    approx_cv = float(approx_std / approx_mean)

    return PHSpec(
        kind="erlang",
        phases=phases,
        rate=rate,
        mean_min=float(mean_min),
        std_min=float(std_min),
        approx_mean_min=approx_mean,
        approx_std_min=approx_std,
        target_cv=target_cv,
        approx_cv=approx_cv,
        truncation_used=bool(phases != raw_k),
    )



def sample_first_phase_completion(rng: np.random.Generator, ph: PHSpec) -> float:
    """采样 PH 首个阶段的指数完成时间。"""
    return float(rng.exponential(1.0 / ph.rate))



def ph_summary_table(ph_map: dict[tuple[str, str], PHSpec] | dict[tuple[str, str], dict[str, Any]]) -> list[dict[str, Any]]:
    """把 PH 字典整理成便于写入 report.json 的表。"""
    rows: list[dict[str, Any]] = []
    for key, spec in ph_map.items():
        if isinstance(spec, PHSpec):
            s = spec.to_dict()
        else:
            s = dict(spec)
        rows.append({"key": str(key), **s})
    rows.sort(key=lambda x: x["key"])
    return rows
