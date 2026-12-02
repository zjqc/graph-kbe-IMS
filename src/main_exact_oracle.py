"""Exact finite-state oracles for the T0 theory reset.

The production simulator is much larger and contains deterministic release and
deadline interfaces. This module intentionally stays small: it provides exact
matrix calculations against which the hybrid backward equations, log transform,
and common-state generator perturbation identities can be regression tested.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def _as_square_matrix(value, *, name: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{name} must be a square matrix")
    if matrix.shape[0] == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain only finite values")
    return matrix


def _as_vector(value, *, size: int, name: str) -> np.ndarray:
    vector = np.asarray(value, dtype=float).reshape(-1)
    if vector.size != int(size):
        raise ValueError(f"{name} must have length {size}")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain only finite values")
    return vector


def validate_generator(generator: np.ndarray, *, atol: float = 1e-10) -> np.ndarray:
    """Validate and return a finite-state CTMC generator.

    Rows follow the project convention: Q[x, y] is the rate from x to y and
    each row sums to zero.
    """

    matrix = _as_square_matrix(generator, name="generator")
    if not math.isfinite(float(atol)) or float(atol) < 0.0:
        raise ValueError("atol must be finite and nonnegative")
    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, 0.0)
    if np.any(off_diagonal < -float(atol)):
        raise ValueError("generator off-diagonal rates must be nonnegative")
    if not np.allclose(matrix.sum(axis=1), 0.0, rtol=0.0, atol=float(atol)):
        raise ValueError("generator rows must sum to zero")
    if np.any(np.diag(matrix) > float(atol)):
        raise ValueError("generator diagonal entries must be nonpositive")
    return matrix


def ctmc_expm_action(
    generator: np.ndarray,
    value: np.ndarray,
    *,
    horizon: float,
    tolerance: float = 1e-15,
    max_poisson_mean: float = 32.0,
    max_terms: int = 10000,
) -> np.ndarray:
    """Return ``exp(horizon * Q) @ value`` by CTMC uniformization.

    Long horizons are split so each Poisson mean is bounded.  This avoids the
    SciPy/LAPACK import path and therefore keeps exact CPU oracles compatible
    with a process that has already initialized PyTorch's OpenMP runtime.
    """

    matrix = validate_generator(generator)
    vector = _as_vector(value, size=matrix.shape[0], name="value")
    duration = float(horizon)
    tol = float(tolerance)
    mean_cap = float(max_poisson_mean)
    term_cap = int(max_terms)
    if not math.isfinite(duration) or duration < 0.0:
        raise ValueError("horizon must be finite and nonnegative")
    if not math.isfinite(tol) or not (0.0 < tol < 1.0):
        raise ValueError("tolerance must be finite and in (0, 1)")
    if not math.isfinite(mean_cap) or mean_cap <= 0.0:
        raise ValueError("max_poisson_mean must be finite and positive")
    if term_cap <= 0:
        raise ValueError("max_terms must be positive")
    if duration == 0.0:
        return vector.copy()

    uniformization_rate = float(np.max(-np.diag(matrix)))
    if uniformization_rate <= 0.0:
        return vector.copy()
    transition = np.eye(matrix.shape[0], dtype=float) + (
        matrix / uniformization_rate
    )
    if np.any(transition < -1e-12) or not np.allclose(
        transition.sum(axis=1), 1.0, rtol=0.0, atol=1e-12
    ):
        raise ValueError("uniformized transition matrix is not stochastic")
    transition = np.maximum(transition, 0.0)
    transition /= transition.sum(axis=1, keepdims=True)

    total_mean = uniformization_rate * duration
    step_count = max(1, int(math.ceil(total_mean / mean_cap)))
    step_mean = total_mean / step_count
    step_tolerance = tol / step_count
    current = vector.copy()
    for _ in range(step_count):
        poisson_weight = math.exp(-step_mean)
        propagated = current.copy()
        result = poisson_weight * propagated
        for term_index in range(1, term_cap + 1):
            propagated = transition @ propagated
            poisson_weight *= step_mean / term_index
            result += poisson_weight * propagated
            if term_index > step_mean:
                next_weight = poisson_weight * step_mean / (term_index + 1)
                next_ratio = step_mean / (term_index + 2)
                tail_bound = next_weight / max(1.0 - next_ratio, 1e-12)
                if tail_bound <= step_tolerance:
                    break
        else:
            raise RuntimeError("uniformization Poisson series did not converge")
        current = result
    return np.asarray(current, dtype=float)


def _taylor_expm_action(
    matrix: np.ndarray,
    vector: np.ndarray,
    *,
    horizon: float,
    tolerance: float = 1e-15,
    max_terms: int = 10000,
) -> np.ndarray:
    """Scaled Taylor action for the non-generator Frechet block matrix."""

    operator = _as_square_matrix(matrix, name="matrix")
    value = _as_vector(vector, size=operator.shape[0], name="vector")
    duration = float(horizon)
    if not math.isfinite(duration) or duration < 0.0:
        raise ValueError("horizon must be finite and nonnegative")
    if duration == 0.0:
        return value.copy()
    norm_one = float(np.linalg.norm(operator, ord=1))
    step_count = max(1, int(math.ceil(duration * norm_one / 0.5)))
    step = duration / step_count
    step_tolerance = float(tolerance) / step_count
    current = value.copy()
    for _ in range(step_count):
        result = current.copy()
        term = current.copy()
        for term_index in range(1, int(max_terms) + 1):
            term = (step / term_index) * (operator @ term)
            result += term
            if np.max(np.abs(term)) <= step_tolerance * max(
                1.0, float(np.max(np.abs(result)))
            ):
                break
        else:
            raise RuntimeError("scaled Taylor exponential action did not converge")
        current = result
    return np.asarray(current, dtype=float)


def _validate_interface(interface, *, size: int, index: int, atol: float = 1e-10) -> np.ndarray:
    matrix = _as_square_matrix(interface, name=f"interface_maps[{index}]")
    if matrix.shape != (size, size):
        raise ValueError(f"interface_maps[{index}] must have shape {(size, size)}")
    if np.any(matrix < -atol):
        raise ValueError(f"interface_maps[{index}] must be nonnegative")
    if not np.allclose(matrix.sum(axis=1), 1.0, rtol=0.0, atol=atol):
        raise ValueError(f"interface_maps[{index}] rows must sum to one")
    return matrix


def backward_terminal_value(
    generator: np.ndarray,
    terminal_value: np.ndarray,
    *,
    start_time: float,
    terminal_time: float,
) -> np.ndarray:
    """Return h(start) = exp((terminal-start) Q) g exactly."""

    matrix = validate_generator(generator)
    start = float(start_time)
    terminal = float(terminal_time)
    if not math.isfinite(start) or not math.isfinite(terminal):
        raise ValueError("start_time and terminal_time must be finite")
    if terminal < start:
        raise ValueError("terminal_time must be greater than or equal to start_time")
    value = _as_vector(terminal_value, size=matrix.shape[0], name="terminal_value")
    return ctmc_expm_action(
        matrix,
        value,
        horizon=terminal - start,
    )


def backward_with_interfaces(
    generators: Sequence[np.ndarray],
    breakpoints: Sequence[float],
    terminal_value: np.ndarray,
    interface_maps: Sequence[np.ndarray],
) -> np.ndarray:
    """Propagate a terminal value backward through piecewise CTMC segments.

    interface_maps[j] is the backward interface kernel at breakpoints[j+1]:
    if v_plus is the value just after the interface, then
    v_minus = interface_maps[j] @ v_plus.
    """

    times = np.asarray(list(breakpoints), dtype=float).reshape(-1)
    if times.size < 2 or not np.all(np.isfinite(times)):
        raise ValueError("breakpoints must contain at least two finite times")
    if np.any(np.diff(times) <= 0.0):
        raise ValueError("breakpoints must be strictly increasing")
    if len(generators) != times.size - 1:
        raise ValueError("len(generators) must equal len(breakpoints) - 1")
    if len(interface_maps) != len(generators) - 1:
        raise ValueError("len(interface_maps) must equal len(generators) - 1")

    matrices = [validate_generator(generator) for generator in generators]
    size = matrices[0].shape[0]
    if any(matrix.shape != (size, size) for matrix in matrices):
        raise ValueError("all generators must have the same shape")
    interfaces = [
        _validate_interface(interface, size=size, index=index)
        for index, interface in enumerate(interface_maps)
    ]
    value = _as_vector(terminal_value, size=size, name="terminal_value").copy()

    for interval_index in range(len(matrices) - 1, -1, -1):
        value = backward_terminal_value(
            matrices[interval_index],
            value,
            start_time=float(times[interval_index]),
            terminal_time=float(times[interval_index + 1]),
        )
        if interval_index > 0:
            value = interfaces[interval_index - 1] @ value
    return np.asarray(value, dtype=float)


def log_transform_identity(
    generator: np.ndarray,
    h_value: np.ndarray,
    dh_dt: np.ndarray,
) -> dict[str, np.ndarray]:
    """Evaluate the finite-horizon nonlinear identity for V = -log(h)."""

    matrix = validate_generator(generator)
    h = _as_vector(h_value, size=matrix.shape[0], name="h_value")
    derivative = _as_vector(dh_dt, size=matrix.shape[0], name="dh_dt")
    if np.any(h <= 0.0):
        raise ValueError("h_value must be strictly positive for V=-log(h)")
    potential = -np.log(h)
    dpotential_dt = -derivative / h
    ratio = np.exp(potential[:, None] - potential[None, :])
    gamma = np.sum(matrix * (ratio - 1.0), axis=1)
    return {
        "V": potential,
        "dV_dt": dpotential_dt,
        "gamma": gamma,
        "residual": dpotential_dt - gamma,
    }


def generator_directional_derivative(
    generator: np.ndarray,
    direction: np.ndarray,
    terminal_value: np.ndarray,
    *,
    horizon: float,
) -> np.ndarray:
    """Differentiate exp(horizon * (Q + epsilon A)) g at zero."""

    matrix = validate_generator(generator)
    tangent = _as_square_matrix(direction, name="direction")
    if tangent.shape != matrix.shape:
        raise ValueError("direction must have the same shape as generator")
    if not np.allclose(tangent.sum(axis=1), 0.0, rtol=0.0, atol=1e-10):
        raise ValueError("direction rows must sum to zero")
    duration = float(horizon)
    if not math.isfinite(duration) or duration < 0.0:
        raise ValueError("horizon must be finite and nonnegative")
    terminal = _as_vector(terminal_value, size=matrix.shape[0], name="terminal_value")
    size = matrix.shape[0]
    block = np.zeros((2 * size, 2 * size), dtype=float)
    block[:size, :size] = matrix
    block[:size, size:] = tangent
    block[size:, size:] = matrix
    initial = np.concatenate([np.zeros(size, dtype=float), terminal])
    action = _taylor_expm_action(block, initial, horizon=duration)
    return np.asarray(action[:size], dtype=float)
