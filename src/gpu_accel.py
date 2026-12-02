"""Optional torch-based accelerators for large tensor objectives."""

from __future__ import annotations

import math
import numpy as np

try:  # pragma: no cover
    import torch
except Exception:  # pragma: no cover
    torch = None


def select_compute_device(pref: str | None = None) -> str:
    pref_norm = str(pref or "auto").strip().lower()
    if pref_norm == "gpu":
        pref_norm = "cuda"
    if pref_norm == "cpu":
        return "cpu"
    if pref_norm.startswith("cuda"):
        if torch is not None and torch.cuda.is_available():
            return pref_norm
        return "cpu"
    if torch is not None and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def torch_device_available(device: str | None) -> bool:
    if torch is None:
        return False
    dev = str(device or "cpu").strip().lower()
    if dev == "gpu":
        dev = "cuda"
    if dev == "auto":
        dev = select_compute_device(dev)
    if dev == "cpu":
        return True
    if dev.startswith("cuda"):
        return torch.cuda.is_available()
    return False


def use_torch_backend(device: str | None) -> bool:
    dev = select_compute_device(device)
    return dev.startswith("cuda") and torch_device_available(dev)


class TorchIdentityKernelEvaluator:
    def __init__(
        self,
        counts: np.ndarray,
        exposures: np.ndarray,
        shortfall: np.ndarray,
        *,
        alpha: float,
        l2_reg: float,
        device: str,
    ) -> None:
        if torch is None:
            raise RuntimeError("torch is not available")
        resolved = select_compute_device(device) if str(device).strip().lower() == "auto" else str(device)
        if not torch_device_available(resolved):
            raise RuntimeError(f"torch device is not available: {resolved}")
        self.device = torch.device(resolved)
        self.dtype = torch.float32
        self.counts = torch.as_tensor(np.asarray(counts, dtype=float), dtype=self.dtype, device=self.device)
        self.exposures = torch.as_tensor(np.asarray(exposures, dtype=float), dtype=self.dtype, device=self.device)
        self.shortfall = torch.as_tensor(np.asarray(shortfall, dtype=float), dtype=self.dtype, device=self.device)
        self.alpha = float(alpha)
        self.l2_reg = float(l2_reg)
        self.shape = (int(self.counts.shape[1]), int(self.counts.shape[2]))
        self.log_n = math.log(max(1, int(self.counts.shape[0])))

    def objective_and_grad(
        self,
        x: np.ndarray,
        *,
        include_aux: bool = False,
    ) -> tuple[float, np.ndarray, np.ndarray | None, np.ndarray | None, float]:
        x_np = np.asarray(x, dtype=float).reshape(-1)
        base = torch.tensor(x_np, dtype=self.dtype, device=self.device, requires_grad=True)
        eta = base.view(*self.shape)
        exp_eta = torch.exp(torch.clamp(eta, -50.0, 50.0))
        jump = torch.einsum("nkg,kg->n", self.counts, eta)
        hold = torch.einsum("nkg,kg->n", self.exposures, (exp_eta - 1.0))
        logw = jump - hold
        weights = torch.softmax(logw, dim=0)
        A = torch.logsumexp(logw, dim=0) - self.log_n
        a_minus_z = -self.alpha * self.shortfall - logw
        elbo = torch.sum(weights * (a_minus_z + A)) - self.l2_reg * torch.sum(eta * eta)
        obj = -elbo
        obj.backward()
        grad = base.grad.detach().cpu().numpy().astype(float, copy=False)
        if not include_aux:
            return float(obj.item()), grad, None, None, float(A.item())
        return (
            float(obj.item()),
            grad,
            logw.detach().cpu().numpy().astype(float, copy=False),
            weights.detach().cpu().numpy().astype(float, copy=False),
            float(A.item()),
        )


class TorchMaskedKernelEvaluator:
    def __init__(
        self,
        counts: np.ndarray,
        exposures: np.ndarray,
        shortfall: np.ndarray,
        mask_matrix: np.ndarray,
        *,
        alpha: float,
        l2_reg: float,
        device: str,
    ) -> None:
        if torch is None:
            raise RuntimeError("torch is not available")
        resolved = select_compute_device(device) if str(device).strip().lower() == "auto" else str(device)
        if not torch_device_available(resolved):
            raise RuntimeError(f"torch device is not available: {resolved}")
        self.device = torch.device(resolved)
        self.dtype = torch.float32
        self.counts = torch.as_tensor(np.asarray(counts, dtype=float), dtype=self.dtype, device=self.device)
        self.exposures = torch.as_tensor(np.asarray(exposures, dtype=float), dtype=self.dtype, device=self.device)
        self.shortfall = torch.as_tensor(np.asarray(shortfall, dtype=float), dtype=self.dtype, device=self.device)
        self.mask_matrix = torch.as_tensor(np.asarray(mask_matrix, dtype=float), dtype=self.dtype, device=self.device)
        self.alpha = float(alpha)
        self.l2_reg = float(l2_reg)
        self.shape = (int(self.mask_matrix.shape[1]), int(self.counts.shape[2]))
        self.log_n = math.log(max(1, int(self.counts.shape[0])))

    def objective_and_grad(
        self,
        x: np.ndarray,
        *,
        include_aux: bool = False,
    ) -> tuple[float, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None, float]:
        x_np = np.asarray(x, dtype=float).reshape(-1)
        base = torch.tensor(x_np, dtype=self.dtype, device=self.device, requires_grad=True)
        eta = base.view(*self.shape)
        theta = self.mask_matrix @ eta
        exp_theta = torch.exp(torch.clamp(theta, -50.0, 50.0))
        jump = torch.einsum("nmg,mg->n", self.counts, theta)
        hold = torch.einsum("nmg,mg->n", self.exposures, (exp_theta - 1.0))
        logw = jump - hold
        weights = torch.softmax(logw, dim=0)
        A = torch.logsumexp(logw, dim=0) - self.log_n
        a_minus_z = -self.alpha * self.shortfall - logw
        elbo = torch.sum(weights * (a_minus_z + A)) - self.l2_reg * torch.sum(eta * eta)
        obj = -elbo
        obj.backward()
        grad = base.grad.detach().cpu().numpy().astype(float, copy=False)
        if not include_aux:
            return float(obj.item()), grad, None, None, None, float(A.item())
        return (
            float(obj.item()),
            grad,
            logw.detach().cpu().numpy().astype(float, copy=False),
            weights.detach().cpu().numpy().astype(float, copy=False),
            theta.detach().cpu().numpy().astype(float, copy=False),
            float(A.item()),
        )


class TorchFeatureSumEvaluator:
    def __init__(
        self,
        Phi: np.ndarray,
        shortfall: np.ndarray,
        *,
        alpha: float,
        l2_reg: float,
        device: str,
    ) -> None:
        if torch is None:
            raise RuntimeError("torch is not available")
        resolved = select_compute_device(device) if str(device).strip().lower() == "auto" else str(device)
        if not torch_device_available(resolved):
            raise RuntimeError(f"torch device is not available: {resolved}")
        self.device = torch.device(resolved)
        self.dtype = torch.float32
        self.Phi = torch.as_tensor(np.asarray(Phi, dtype=float), dtype=self.dtype, device=self.device)
        self.shortfall = torch.as_tensor(np.asarray(shortfall, dtype=float), dtype=self.dtype, device=self.device)
        self.alpha = float(alpha)
        self.l2_reg = float(l2_reg)
        self.size = int(self.Phi.shape[1])
        self.log_n = math.log(max(1, int(self.Phi.shape[0])))

    def objective_and_grad(
        self,
        x: np.ndarray,
        *,
        include_aux: bool = False,
    ) -> tuple[float, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None, float]:
        x_np = np.asarray(x, dtype=float).reshape(-1)
        base = torch.tensor(x_np, dtype=self.dtype, device=self.device, requires_grad=True)
        scores = self.Phi @ base
        weights = torch.softmax(scores, dim=0)
        A = torch.logsumexp(scores, dim=0) - self.log_n
        elbo = torch.sum(weights * (-self.alpha * self.shortfall - scores + A)) - self.l2_reg * torch.sum(base * base)
        obj = -elbo
        obj.backward()
        grad = base.grad.detach().cpu().numpy().astype(float, copy=False)
        if not include_aux:
            return float(obj.item()), grad, None, None, None, float(A.item())
        return (
            float(obj.item()),
            grad,
            scores.detach().cpu().numpy().astype(float, copy=False),
            weights.detach().cpu().numpy().astype(float, copy=False),
            None,
            float(A.item()),
        )
