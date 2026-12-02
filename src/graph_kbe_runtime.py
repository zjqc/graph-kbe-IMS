"""Fail-closed runtime evidence primitives for formal Graph-KBE development."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
import ctypes
import hashlib
import json
import math
import os
import platform
import socket
import struct
import subprocess
import sys
import threading
from typing import Any


RUNTIME_IDENTITY_SCHEMA = "v15_graph_kbe_runtime_identity_v1"
RUNTIME_EVIDENCE_SCHEMA = "v15_graph_kbe_runtime_evidence_v2"
FIT_SCHEDULE_SCHEMA = "v15_graph_kbe_fit_schedule_v1"
FIT_EVENT_SCHEMA = "v15_graph_kbe_fit_events_v1"
RUNTIME_COMPARABILITY_SCHEMA = "v15_graph_kbe_runtime_comparability_v1"
FORMAL_FOLD_COUNT = 5
FORMAL_MODEL_SEEDS = (2026109001, 2026109002, 2026109003)
FORMAL_ENVIRONMENT_NAMES = (
    "CUBLAS_WORKSPACE_CONFIG",
    "CUDA_VISIBLE_DEVICES",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "PYTORCH_CUDA_ALLOC_CONF",
    "PYTHONHASHSEED",
    "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
    "NVIDIA_TF32_OVERRIDE",
    "CUDA_LAUNCH_BLOCKING",
)
FORMAL_REQUIRED_ENVIRONMENT = {
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    "CUDA_VISIBLE_DEVICES": None,
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": None,
    "PYTHONHASHSEED": "0",
    "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": None,
    "NVIDIA_TF32_OVERRIDE": None,
    "CUDA_LAUNCH_BLOCKING": None,
}
FORMAL_TORCH_CONFIGURATION = {
    "torch_num_threads": 8,
    "torch_num_interop_threads": 1,
    "deterministic_algorithms_enabled": True,
    "deterministic_debug_mode": 2,
    "cudnn_deterministic": True,
    "cudnn_benchmark": False,
    "cudnn_allow_tf32": False,
    "cuda_matmul_allow_tf32": False,
    "float32_matmul_precision": "highest",
}


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _strict_nonnegative_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def runtime_identity_sha256(identity: Mapping[str, Any]) -> str:
    payload = deepcopy(dict(identity))
    if payload.get("schema") != RUNTIME_IDENTITY_SCHEMA:
        raise ValueError("Graph-KBE runtime identity schema is unsupported")
    return _canonical_sha256(payload)


def build_runtime_comparability_key(
    *,
    protocol_sha256: str,
    dataset_sha256: str,
    dataset_manifest_sha256: str,
    runtime_identity: Mapping[str, Any],
    expected_fit_schedule_sha256: str,
) -> dict[str, Any]:
    values = {
        "protocol_sha256": str(protocol_sha256),
        "dataset_sha256": str(dataset_sha256),
        "dataset_manifest_sha256": str(dataset_manifest_sha256),
        "expected_fit_schedule_sha256": str(expected_fit_schedule_sha256),
    }
    if any(
        len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
        for value in values.values()
    ):
        raise ValueError("Graph-KBE comparability identity contains an invalid SHA")
    payload = {
        "schema": RUNTIME_COMPARABILITY_SCHEMA,
        "measurement_schema": RUNTIME_EVIDENCE_SCHEMA,
        **values,
        "runtime_identity_sha256": runtime_identity_sha256(runtime_identity),
    }
    return {
        **payload,
        "runtime_comparability_key_sha256": _canonical_sha256(payload),
    }


def _nvidia_smi_inventory() -> tuple[dict[str, str], ...]:
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,driver_version",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    inventory: list[dict[str, str]] = []
    for line in completed.stdout.splitlines():
        if not line.strip():
            continue
        fields = [value.strip() for value in line.split(",", maxsplit=3)]
        if len(fields) != 4 or not all(fields):
            raise RuntimeError("nvidia-smi returned an invalid GPU identity row")
        inventory.append(
            {
                "physical_index": fields[0],
                "device_uuid": fields[1],
                "nvidia_smi_device_name": fields[2],
                "driver_version": fields[3],
            }
        )
    if not inventory:
        raise RuntimeError("nvidia-smi returned no GPU identity")
    return tuple(inventory)


def collect_runtime_identity(device: str) -> dict[str, Any]:
    """Collect stable software, hardware, thread, and determinism identity."""

    import numpy as np
    import psutil
    import torch

    requested_device = str(device)
    cuda_identity: dict[str, Any] = {
        "requested_device": requested_device,
        "available": bool(torch.cuda.is_available()),
    }
    if requested_device.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError("formal Graph-KBE CUDA device is unavailable")
        cuda_device = torch.device(requested_device)
        logical_index = (
            int(cuda_device.index)
            if cuda_device.index is not None
            else int(torch.cuda.current_device())
        )
        properties = torch.cuda.get_device_properties(logical_index)
        torch_uuid = str(getattr(properties, "uuid", ""))
        inventory = _nvidia_smi_inventory()
        matches = [
            value
            for value in inventory
            if torch_uuid and value["device_uuid"] == torch_uuid
        ]
        if not matches and os.environ.get("CUDA_VISIBLE_DEVICES") in (None, ""):
            matches = [
                value
                for value in inventory
                if int(value["physical_index"]) == logical_index
            ]
        if len(matches) != 1:
            raise RuntimeError(
                "formal Graph-KBE CUDA device could not be uniquely bound to nvidia-smi"
            )
        inventory_identity = matches[0]
        cuda_identity = {
            **cuda_identity,
            "logical_index": logical_index,
            "physical_index": int(inventory_identity["physical_index"]),
            "device_name": str(properties.name),
            "nvidia_smi_device_name": inventory_identity[
                "nvidia_smi_device_name"
            ],
            "device_uuid": inventory_identity["device_uuid"],
            "torch_device_uuid": torch_uuid,
            "compute_capability": [
                int(properties.major),
                int(properties.minor),
            ],
            "total_memory_bytes": int(properties.total_memory),
            "torch_cuda_build_version": str(torch.version.cuda),
            "cudnn_version": (
                int(torch.backends.cudnn.version())
                if torch.backends.cudnn.version() is not None
                else None
            ),
            "driver_version": inventory_identity["driver_version"],
        }
    elif requested_device != "cpu":
        raise ValueError("Graph-KBE runtime identity device is unsupported")

    processor_identity = (
        platform.processor()
        or os.environ.get("PROCESSOR_IDENTIFIER", "")
    )
    identity = {
        "schema": RUNTIME_IDENTITY_SCHEMA,
        "host": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": processor_identity,
            "logical_cpu_count": int(psutil.cpu_count(logical=True) or 0),
            "physical_cpu_count": int(psutil.cpu_count(logical=False) or 0),
            "ram_total_bytes": int(psutil.virtual_memory().total),
        },
        "python": {
            "executable": os.path.abspath(sys.executable),
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "architecture_bits": int(struct.calcsize("P") * 8),
        },
        "packages": {
            "numpy": str(np.__version__),
            "torch": str(torch.__version__),
        },
        "cuda": cuda_identity,
        "threads": {
            "torch_num_threads": int(torch.get_num_threads()),
            "torch_num_interop_threads": int(torch.get_num_interop_threads()),
            "environment": {
                name: os.environ.get(name)
                for name in FORMAL_ENVIRONMENT_NAMES
            },
        },
        "determinism": {
            "deterministic_algorithms_enabled": bool(
                torch.are_deterministic_algorithms_enabled()
            ),
            "deterministic_debug_mode": int(torch.get_deterministic_debug_mode()),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "cuda_matmul_allow_tf32": bool(
                torch.backends.cuda.matmul.allow_tf32
            ),
            "float32_matmul_precision": str(
                torch.get_float32_matmul_precision()
            ),
        },
    }
    if identity["host"]["logical_cpu_count"] <= 0:
        raise RuntimeError("runtime identity logical CPU count is unavailable")
    if identity["host"]["ram_total_bytes"] <= 0:
        raise RuntimeError("runtime identity total RAM is unavailable")
    return identity


def configure_formal_torch_runtime(
    contract: Mapping[str, Any],
    *,
    torch_module: Any | None = None,
    environment: Mapping[str, str | None] | None = None,
) -> dict[str, Any]:
    """Apply and verify the one preregistered deterministic G3v2 runtime."""

    runtime_contract = dict(contract)
    if runtime_contract.get("schema") != (
        "v15_graph_kbe_formal_runtime_contract_v2"
    ):
        raise ValueError("formal Graph-KBE runtime contract v2 is required")
    required_environment = runtime_contract.get("required_environment")
    if not isinstance(required_environment, Mapping) or set(
        required_environment
    ) != set(FORMAL_ENVIRONMENT_NAMES):
        raise ValueError("formal runtime environment field set changed")
    expected_environment = {
        name: required_environment[name] for name in FORMAL_ENVIRONMENT_NAMES
    }
    if expected_environment != FORMAL_REQUIRED_ENVIRONMENT:
        raise ValueError("formal runtime environment freeze changed")
    observed_source = os.environ if environment is None else environment
    observed_environment = {
        name: observed_source.get(name) for name in FORMAL_ENVIRONMENT_NAMES
    }
    if observed_environment != expected_environment:
        raise ValueError("formal runtime environment differs from protocol")

    torch_configuration = runtime_contract.get("torch_configuration")
    if not isinstance(torch_configuration, Mapping) or set(
        torch_configuration
    ) != set(FORMAL_TORCH_CONFIGURATION):
        raise ValueError("formal Torch configuration field set changed")
    expected_configuration = dict(torch_configuration)
    if expected_configuration != FORMAL_TORCH_CONFIGURATION:
        raise ValueError("formal Torch configuration freeze changed")
    if torch_module is None:
        import torch as torch_module

    if int(torch_module.get_num_threads()) != int(
        expected_configuration["torch_num_threads"]
    ):
        torch_module.set_num_threads(
            int(expected_configuration["torch_num_threads"])
        )
    if int(torch_module.get_num_interop_threads()) != int(
        expected_configuration["torch_num_interop_threads"]
    ):
        torch_module.set_num_interop_threads(
            int(expected_configuration["torch_num_interop_threads"])
        )
    torch_module.use_deterministic_algorithms(True)
    torch_module.set_deterministic_debug_mode("error")
    torch_module.backends.cudnn.deterministic = True
    torch_module.backends.cudnn.benchmark = False
    torch_module.backends.cudnn.allow_tf32 = False
    torch_module.backends.cuda.matmul.allow_tf32 = False
    torch_module.set_float32_matmul_precision("highest")
    actual_configuration = {
        "torch_num_threads": int(torch_module.get_num_threads()),
        "torch_num_interop_threads": int(
            torch_module.get_num_interop_threads()
        ),
        "deterministic_algorithms_enabled": bool(
            torch_module.are_deterministic_algorithms_enabled()
        ),
        "deterministic_debug_mode": int(
            torch_module.get_deterministic_debug_mode()
        ),
        "cudnn_deterministic": bool(
            torch_module.backends.cudnn.deterministic
        ),
        "cudnn_benchmark": bool(torch_module.backends.cudnn.benchmark),
        "cudnn_allow_tf32": bool(torch_module.backends.cudnn.allow_tf32),
        "cuda_matmul_allow_tf32": bool(
            torch_module.backends.cuda.matmul.allow_tf32
        ),
        "float32_matmul_precision": str(
            torch_module.get_float32_matmul_precision()
        ),
    }
    if actual_configuration != expected_configuration:
        raise RuntimeError("formal Torch runtime configuration did not apply")
    return actual_configuration


def validate_runtime_identity_contract(
    actual: Mapping[str, Any], expected: Mapping[str, Any]
) -> str:
    actual_sha = runtime_identity_sha256(actual)
    expected_sha = runtime_identity_sha256(expected)
    if actual_sha != expected_sha:
        raise ValueError("formal Graph-KBE runtime identity differs from protocol")
    return actual_sha


class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def _windows_process_lifetime_peak_memory(
    *,
    kernel32: Any | None = None,
    psapi: Any | None = None,
) -> dict[str, int]:
    if kernel32 is None:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    if psapi is None:
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
    get_current_process = kernel32.GetCurrentProcess
    get_process_memory_info = psapi.GetProcessMemoryInfo
    if hasattr(get_current_process, "restype"):
        get_current_process.restype = ctypes.c_void_p
    if hasattr(get_process_memory_info, "argtypes"):
        get_process_memory_info.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS_EX),
            ctypes.c_uint32,
        ]
        get_process_memory_info.restype = ctypes.c_int
    counters = _PROCESS_MEMORY_COUNTERS_EX()
    counters.cb = ctypes.sizeof(counters)
    succeeded = get_process_memory_info(
        get_current_process(), ctypes.byref(counters), counters.cb
    )
    if not succeeded:
        error_code = ctypes.get_last_error()
        raise OSError(error_code, "GetProcessMemoryInfo failed")
    return {
        "process_lifetime_peak_working_set_bytes": int(
            counters.PeakWorkingSetSize
        ),
        "process_lifetime_peak_commit_bytes": int(
            counters.PeakPagefileUsage
        ),
    }


def collect_process_lifetime_peak_memory() -> dict[str, int]:
    if os.name != "nt":
        raise RuntimeError(
            "formal process-lifetime peak memory is currently defined for Windows"
        )
    return _windows_process_lifetime_peak_memory()


class PeakProcessTreeMemorySampler:
    """Sample transaction RSS while preserving sampler failures as evidence."""

    def __init__(
        self,
        *,
        interval_seconds: float = 0.05,
        process_factory: Callable[[], Any] | None = None,
        ignored_exceptions: tuple[type[BaseException], ...] | None = None,
    ) -> None:
        interval = float(interval_seconds)
        if not math.isfinite(interval) or interval <= 0.0:
            raise ValueError("memory sample interval must be positive finite")
        if process_factory is None or ignored_exceptions is None:
            import psutil

            if process_factory is None:
                process_factory = psutil.Process
            if ignored_exceptions is None:
                ignored_exceptions = (
                    psutil.NoSuchProcess,
                    psutil.AccessDenied,
                )
        self.interval_seconds = interval
        self._process_factory = process_factory
        self._ignored_exceptions = ignored_exceptions
        self._process: Any | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._started = False
        self._stopped = False
        self._sample_count = 0
        self._initial_process_rss_bytes = 0
        self._final_process_rss_bytes = 0
        self._peak_process_rss_bytes = 0
        self._peak_tree_rss_bytes = 0
        self._error: str | None = None

    def _sample_once(self) -> None:
        if self._process is None:
            self._process = self._process_factory()
        process_rss = int(self._process.memory_info().rss)
        tree_rss = process_rss
        for child in self._process.children(recursive=True):
            try:
                tree_rss += int(child.memory_info().rss)
            except self._ignored_exceptions:
                continue
        if process_rss < 0 or tree_rss < process_rss:
            raise RuntimeError("process memory sampler returned an invalid RSS")
        with self._lock:
            self._sample_count += 1
            if self._sample_count == 1:
                self._initial_process_rss_bytes = process_rss
            self._final_process_rss_bytes = process_rss
            self._peak_process_rss_bytes = max(
                self._peak_process_rss_bytes, process_rss
            )
            self._peak_tree_rss_bytes = max(
                self._peak_tree_rss_bytes, tree_rss
            )

    def _sample_loop(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            try:
                self._sample_once()
            except Exception as error:
                with self._lock:
                    self._error = f"{type(error).__name__}: {error}"
                self._stop.set()
                return

    def start(self) -> None:
        if self._started:
            raise RuntimeError("process memory sampler is already started")
        self._started = True
        self._sample_once()
        self._thread = threading.Thread(
            target=self._sample_loop,
            name="graph-kbe-memory-sampler",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        if not self._started:
            raise RuntimeError("process memory sampler was not started")
        if self._stopped:
            raise RuntimeError("process memory sampler is already stopped")
        self._stopped = True
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(5.0, self.interval_seconds * 4.0))
            if self._thread.is_alive():
                with self._lock:
                    self._error = "memory sampler thread did not stop"
        if self._error is None:
            try:
                self._sample_once()
            except Exception as error:
                with self._lock:
                    self._error = f"{type(error).__name__}: {error}"
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "sample_interval_seconds": self.interval_seconds,
                "sample_count": self._sample_count,
                "initial_process_rss_bytes": self._initial_process_rss_bytes,
                "final_process_rss_bytes": self._final_process_rss_bytes,
                "sampled_transaction_peak_process_rss_bytes": (
                    self._peak_process_rss_bytes
                ),
                "sampled_transaction_peak_process_tree_rss_bytes": (
                    self._peak_tree_rss_bytes
                ),
                "sampler_error": self._error,
            }


def build_expected_fit_schedule(
    protocol: Mapping[str, Any],
) -> tuple[dict[str, str], ...]:
    """Build the one frozen fit order used by a formal G3v2 transaction."""

    candidate_ids = tuple(
        str(dict(candidate).get("id", ""))
        for candidate in protocol.get("candidates", ())
    )
    if candidate_ids != ("G0_ENDPOINT", "G1_KBE_01", "G2_KBE_1"):
        raise ValueError("formal Graph-KBE candidate order is not frozen")
    model = dict(protocol.get("model", {}))
    fold_count = int(model.get("fold_count", 0))
    seeds = tuple(int(value) for value in model.get("model_seeds", ()))
    if fold_count != FORMAL_FOLD_COUNT:
        raise ValueError("formal Graph-KBE requires exactly five folds")
    if seeds != FORMAL_MODEL_SEEDS:
        raise ValueError("formal Graph-KBE frozen model seeds changed")
    if not isinstance(protocol.get("exact_oracle_training_audit"), Mapping):
        raise ValueError("formal Graph-KBE exact-oracle audit is absent")

    schedule: list[dict[str, str]] = [
        {"fit_id": "oracle/G0_ENDPOINT", "kind": "neural"},
        {"fit_id": "oracle/G2_KBE_1", "kind": "neural"},
    ]
    for candidate_id in candidate_ids:
        for fold_index in range(fold_count):
            for seed in seeds:
                schedule.append(
                    {
                        "fit_id": (
                            f"cv/{candidate_id}/fold={fold_index}/seed={seed}"
                        ),
                        "kind": "neural",
                    }
                )
    schedule.extend(
        {
            "fit_id": f"ridge/oof/fold={fold_index}",
            "kind": "ridge",
        }
        for fold_index in range(fold_count)
    )
    schedule.append({"fit_id": "ridge/full", "kind": "ridge"})
    schedule.extend(
        {
            "fit_id": f"final/{role}/seed={seed}",
            "kind": "neural",
        }
        for role in ("selected", "endpoint")
        for seed in seeds
    )
    return tuple(schedule)


def expected_fit_schedule_sha256(
    schedule: Sequence[Mapping[str, Any]],
) -> str:
    return _canonical_sha256(
        {
            "schema": FIT_SCHEDULE_SCHEMA,
            "fits": [dict(value) for value in schedule],
        }
    )


class FitExecutionTracker:
    """Record a strict prefix of the frozen fit schedule and exact work counts."""

    def __init__(self, expected_schedule: Sequence[Mapping[str, Any]]) -> None:
        normalized: list[dict[str, str]] = []
        seen: set[str] = set()
        for raw in expected_schedule:
            value = dict(raw)
            fit_id = str(value.get("fit_id", ""))
            kind = str(value.get("kind", ""))
            if not fit_id or kind not in {"neural", "ridge"}:
                raise ValueError("fit schedule entry is invalid")
            if fit_id in seen:
                raise ValueError("fit schedule contains a duplicate ID")
            seen.add(fit_id)
            normalized.append({"fit_id": fit_id, "kind": kind})
        if not normalized:
            raise ValueError("fit schedule is empty")
        self._expected = tuple(normalized)
        self._cursor = 0
        self._active: str | None = None
        self._records: list[dict[str, Any]] = []

    @property
    def expected_schedule(self) -> tuple[dict[str, str], ...]:
        return tuple(deepcopy(self._expected))

    @property
    def expected_schedule_sha256(self) -> str:
        return expected_fit_schedule_sha256(self._expected)

    def _active_record(self, fit_id: str) -> dict[str, Any]:
        if self._active is None:
            raise RuntimeError("fit event was emitted without an active fit")
        if str(fit_id) != self._active:
            raise RuntimeError("active fit differs from the emitted fit ID")
        return self._records[-1]

    def start(self, fit_id: str) -> None:
        if self._active is not None:
            raise RuntimeError(f"fit {self._active} is already active")
        if any(value["status"] == "failed" for value in self._records):
            raise RuntimeError("fit schedule cannot continue after a failed fit")
        if self._cursor >= len(self._expected):
            raise RuntimeError("fit schedule is already exhausted")
        expected = self._expected[self._cursor]
        observed = str(fit_id)
        if observed != expected["fit_id"]:
            raise RuntimeError(
                f"fit order changed: expected {expected['fit_id']}, got {observed}"
            )
        self._active = observed
        self._records.append(
            {
                "sequence_index": self._cursor,
                "fit_id": observed,
                "kind": expected["kind"],
                "status": "active",
                "optimizer_steps_completed": 0,
                "path_exposures_completed": 0,
                "row_exposures_completed": 0,
                "epochs_completed": 0,
                "exception_type": None,
            }
        )

    def optimizer_step(
        self,
        fit_id: str,
        *,
        path_exposures: int,
        row_exposures: int,
    ) -> None:
        record = self._active_record(fit_id)
        paths = _strict_nonnegative_int(
            path_exposures, name="path exposures"
        )
        rows = _strict_nonnegative_int(row_exposures, name="row exposures")
        record["optimizer_steps_completed"] += 1
        record["path_exposures_completed"] += paths
        record["row_exposures_completed"] += rows

    def epoch_complete(self, fit_id: str) -> None:
        record = self._active_record(fit_id)
        record["epochs_completed"] += 1

    def complete(self, fit_id: str) -> None:
        record = self._active_record(fit_id)
        if record["kind"] == "neural" and (
            int(record["optimizer_steps_completed"]) <= 0
            or int(record["epochs_completed"]) <= 0
        ):
            raise RuntimeError("neural fit completed without work")
        if str(record["fit_id"]).startswith("oracle/") and any(
            int(record[name]) != 0
            for name in (
                "path_exposures_completed",
                "row_exposures_completed",
            )
        ):
            raise RuntimeError(
                "exact-oracle fit reported development exposure"
            )
        if str(record["fit_id"]).startswith(("cv/", "final/")) and any(
            int(record[name]) <= 0
            for name in (
                "path_exposures_completed",
                "row_exposures_completed",
            )
        ):
            raise RuntimeError("development fit completed without exposure")
        if record["kind"] == "ridge" and any(
            int(record[name]) != 0
            for name in (
                "optimizer_steps_completed",
                "path_exposures_completed",
                "row_exposures_completed",
                "epochs_completed",
            )
        ):
            raise RuntimeError("ridge fit reported neural optimizer work")
        record["status"] = "completed"
        self._active = None
        self._cursor += 1

    def fail(self, fit_id: str, error: BaseException) -> None:
        record = self._active_record(fit_id)
        record["status"] = "failed"
        record["exception_type"] = type(error).__name__
        self._active = None
        self._cursor += 1

    def validate_terminal_status(self, terminal_status: str) -> None:
        if self._active is not None:
            raise RuntimeError("fit tracker cannot terminalize with an active fit")
        status = str(terminal_status)
        completed_count = sum(
            value["status"] == "completed" for value in self._records
        )
        failed_indices = [
            index
            for index, value in enumerate(self._records)
            if value["status"] == "failed"
        ]
        if len(failed_indices) > 1 or (
            failed_indices and failed_indices[0] != len(self._records) - 1
        ):
            raise RuntimeError("fit tracker failure is not the terminal prefix event")
        required_completed: int | None = None
        if status.startswith("blocked_exact_oracle_training_") or status == (
            "blocked_development_endpoint_support"
        ):
            required_completed = 2
        elif status.startswith("blocked_kbe_development_"):
            required_completed = 47
        elif status == "development_model_selected_and_fitted":
            required_completed = len(self._expected)
        elif status not in {
            "blocked_development_dataset_identity_drift",
            "blocked_development_nonfinite_training",
            "blocked_development_resource_exhausted",
            "blocked_development_contract_error",
            "blocked_development_execution_error",
            "blocked_development_runtime_evidence_failure",
        }:
            raise RuntimeError(f"unsupported terminal status: {status}")
        if required_completed is not None and (
            len(self._records) != required_completed
            or completed_count != required_completed
            or failed_indices
        ):
            raise RuntimeError(
                f"terminal status {status} requires {required_completed} "
                "completed fits"
            )

    def summary(
        self, *, require_complete: bool, allow_active: bool = False
    ) -> dict[str, Any]:
        if self._active is not None and not allow_active:
            raise RuntimeError("fit tracker cannot finalize with an active fit")
        completed = [
            value for value in self._records if value["status"] == "completed"
        ]
        failed = [
            value for value in self._records if value["status"] == "failed"
        ]
        if require_complete and (
            self._cursor != len(self._expected)
            or len(completed) != len(self._expected)
            or failed
        ):
            raise RuntimeError("formal success did not complete frozen fit schedule")
        event_payload = {
            "schema": FIT_EVENT_SCHEMA,
            "expected_fit_schedule_sha256": self.expected_schedule_sha256,
            "records": deepcopy(self._records),
        }
        return {
            "expected_fit_schedule_sha256": self.expected_schedule_sha256,
            "fit_event_sha256": _canonical_sha256(event_payload),
            "expected_fit_count": len(self._expected),
            "attempted_fit_count": len(self._records),
            "completed_fit_count": len(completed),
            "failed_fit_count": len(failed),
            "completed_neural_fits": sum(
                value["kind"] == "neural" for value in completed
            ),
            "completed_ridge_fits": sum(
                value["kind"] == "ridge" for value in completed
            ),
            "optimizer_steps_completed": sum(
                int(value["optimizer_steps_completed"])
                for value in self._records
            ),
            "path_exposures_completed": sum(
                int(value["path_exposures_completed"])
                for value in self._records
            ),
            "row_exposures_completed": sum(
                int(value["row_exposures_completed"])
                for value in self._records
            ),
            "epochs_completed": sum(
                int(value["epochs_completed"]) for value in self._records
            ),
            "records": deepcopy(self._records),
        }


def build_invalid_runtime_evidence(
    *,
    runtime_identity: Mapping[str, Any],
    expected_fit_schedule: Sequence[Mapping[str, Any]],
    tracker: FitExecutionTracker,
    terminal_status: str,
    measurement_scope: str,
    measurement_errors: Sequence[str],
) -> dict[str, Any]:
    errors = [str(value) for value in measurement_errors]
    if not errors or any(not value for value in errors):
        raise ValueError("invalid runtime evidence requires explicit errors")
    work = tracker.summary(require_complete=False, allow_active=True)
    return {
        "schema": RUNTIME_EVIDENCE_SCHEMA,
        "runtime_identity": deepcopy(dict(runtime_identity)),
        "runtime_identity_sha256": runtime_identity_sha256(runtime_identity),
        "runtime_identity_unchanged": False,
        "runtime_identity_recheck_status": "not_observed",
        "expected_fit_schedule_sha256": expected_fit_schedule_sha256(
            expected_fit_schedule
        ),
        "measurement_scope": str(measurement_scope),
        "clock": "time.perf_counter_ns",
        "started_at_utc": None,
        "finished_at_utc": None,
        "started_perf_counter_ns": None,
        "finished_perf_counter_ns": None,
        "elapsed_seconds": 0.0,
        "memory": {
            "sample_interval_seconds": 0.05,
            "sample_count": 0,
            "initial_process_rss_bytes": 0,
            "final_process_rss_bytes": 0,
            "sampled_transaction_peak_process_rss_bytes": 0,
            "sampled_transaction_peak_process_tree_rss_bytes": 0,
            "sampler_error": None,
            "process_lifetime_peak_working_set_bytes": 0,
            "process_lifetime_peak_commit_bytes": 0,
        },
        "cuda": {
            "peak_reset_count": 0,
            "synchronized_before_final_read": False,
            "torch_cuda_peak_allocated_bytes": 0,
            "torch_cuda_peak_reserved_bytes": 0,
        },
        "schedule": {
            "expected_fit_schedule_sha256": work[
                "expected_fit_schedule_sha256"
            ],
            "observed_fit_event_sha256": work["fit_event_sha256"],
            "expected_fit_count": work["expected_fit_count"],
            "attempted_fit_count": work["attempted_fit_count"],
            "completed_fit_count": work["completed_fit_count"],
            "failed_fit_count": work["failed_fit_count"],
            "records": work["records"],
        },
        "work": {
            name: work[name]
            for name in (
                "completed_neural_fits",
                "completed_ridge_fits",
                "optimizer_steps_completed",
                "path_exposures_completed",
                "row_exposures_completed",
                "epochs_completed",
            )
        },
        "throughput": {
            "completed_neural_fits_per_hour": 0.0,
            "optimizer_steps_per_second": 0.0,
            "path_exposures_per_second": 0.0,
            "row_exposures_per_second": 0.0,
        },
        "terminal_status": str(terminal_status),
        "measurement_valid": False,
        "measurement_errors": errors,
    }


class RuntimeEvidenceSession:
    """Measure one post-ledger transaction without silently dropping failures."""

    def __init__(
        self,
        *,
        device: str,
        runtime_identity: Mapping[str, Any],
        expected_fit_schedule: Sequence[Mapping[str, Any]],
        cuda_api: Any,
        memory_sampler: Any,
        perf_counter_ns: Callable[[], int],
        utc_now: Callable[[], str],
    ) -> None:
        self.device = str(device)
        self.runtime_identity = deepcopy(dict(runtime_identity))
        self.expected_fit_schedule = tuple(
            deepcopy([dict(value) for value in expected_fit_schedule])
        )
        self.cuda_api = cuda_api
        self.memory_sampler = memory_sampler
        self.perf_counter_ns = perf_counter_ns
        self.utc_now = utc_now
        self._started = False
        self._finalized = False
        self._start_ns = 0
        self._started_at_utc = ""
        self._peak_reset_count = 0
        self._terminal_evidence: dict[str, Any] | None = None

    @property
    def runtime_identity_sha256(self) -> str:
        return _canonical_sha256(self.runtime_identity)

    @property
    def peak_reset_count(self) -> int:
        return int(self._peak_reset_count)

    def start(self) -> dict[str, Any]:
        if self._started:
            raise RuntimeError("runtime evidence session is already started")
        self._started = True
        self._start_ns = int(self.perf_counter_ns())
        self._started_at_utc = str(self.utc_now())
        if self.device.startswith("cuda:"):
            self.cuda_api.synchronize(self.device)
            self.cuda_api.reset_peak_memory_stats(self.device)
            self._peak_reset_count += 1
        self.memory_sampler.start()
        return {
            "started_at_utc": self._started_at_utc,
            "started_perf_counter_ns": self._start_ns,
            "runtime_identity_sha256": self.runtime_identity_sha256,
            "expected_fit_schedule_sha256": expected_fit_schedule_sha256(
                self.expected_fit_schedule
            ),
        }

    def _finish(
        self,
        *,
        tracker: FitExecutionTracker,
        terminal_status: str,
        final_runtime_identity: Mapping[str, Any] | None,
        process_lifetime_memory: Mapping[str, Any],
        measurement_errors: Sequence[str],
        allow_active: bool,
        runtime_identity_observed: bool,
    ) -> dict[str, Any]:
        if not self._started:
            raise RuntimeError("runtime evidence session was not started")
        if self._finalized or self._terminal_evidence is not None:
            raise RuntimeError("runtime evidence session is already finalized")
        errors = [str(value) for value in measurement_errors]
        if any(not value for value in errors):
            raise ValueError("runtime measurement errors must be nonempty")
        cuda_payload = {
            "peak_reset_count": self._peak_reset_count,
            "synchronized_before_final_read": False,
            "torch_cuda_peak_allocated_bytes": 0,
            "torch_cuda_peak_reserved_bytes": 0,
        }
        if self.device.startswith("cuda:"):
            try:
                self.cuda_api.synchronize(self.device)
                cuda_payload["synchronized_before_final_read"] = True
                cuda_payload["torch_cuda_peak_allocated_bytes"] = int(
                    self.cuda_api.max_memory_allocated(self.device)
                )
                cuda_payload["torch_cuda_peak_reserved_bytes"] = int(
                    self.cuda_api.max_memory_reserved(self.device)
                )
            except Exception:
                errors.append("cuda_finalization_failure")
        try:
            memory = dict(self.memory_sampler.stop())
        except Exception as error:
            if not allow_active:
                raise
            errors.append(
                f"memory_sampler_stop_failure:{type(error).__name__}"
            )
            try:
                memory = dict(self.memory_sampler.snapshot())
            except Exception as snapshot_error:
                errors.append(
                    "memory_sampler_snapshot_failure:"
                    f"{type(snapshot_error).__name__}"
                )
                memory = {
                    "sample_interval_seconds": 0.05,
                    "sample_count": 0,
                    "initial_process_rss_bytes": 0,
                    "final_process_rss_bytes": 0,
                    "sampled_transaction_peak_process_rss_bytes": 0,
                    "sampled_transaction_peak_process_tree_rss_bytes": 0,
                    "sampler_error": None,
                }
        for name in (
            "process_lifetime_peak_working_set_bytes",
            "process_lifetime_peak_commit_bytes",
        ):
            value = process_lifetime_memory.get(name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                errors.append(f"invalid_{name}")
            else:
                memory[name] = int(value)
        if memory.get("sampler_error") is not None:
            errors.append("memory_sampler_failure")
        finished_ns = int(self.perf_counter_ns())
        finished_at_utc = str(self.utc_now())
        elapsed_ns = finished_ns - self._start_ns
        if elapsed_ns <= 0:
            errors.append("invalid_elapsed_time")
        elapsed_seconds = max(0.0, float(elapsed_ns) / 1_000_000_000.0)
        if runtime_identity_observed:
            if not isinstance(final_runtime_identity, Mapping):
                raise TypeError("observed final runtime identity is not a mapping")
            final_identity = deepcopy(dict(final_runtime_identity))
            identity_unchanged = (
                _canonical_sha256(final_identity)
                == self.runtime_identity_sha256
            )
            identity_recheck_status = (
                "matched" if identity_unchanged else "mismatched"
            )
            if not identity_unchanged:
                errors.append("runtime_identity_drift")
        else:
            identity_unchanged = False
            identity_recheck_status = "not_observed"
        if allow_active:
            work = tracker.summary(require_complete=False, allow_active=True)
        else:
            tracker.validate_terminal_status(terminal_status)
            require_complete = str(terminal_status).endswith(
                "selected_and_fitted"
            )
            work = tracker.summary(require_complete=require_complete)
        denominator = elapsed_seconds if elapsed_seconds > 0.0 else 1.0
        throughput = {
            "completed_neural_fits_per_hour": (
                float(work["completed_neural_fits"]) * 3600.0 / denominator
            ),
            "optimizer_steps_per_second": (
                float(work["optimizer_steps_completed"]) / denominator
            ),
            "path_exposures_per_second": (
                float(work["path_exposures_completed"]) / denominator
            ),
            "row_exposures_per_second": (
                float(work["row_exposures_completed"]) / denominator
            ),
        }
        if self.device.startswith("cuda:") and self._peak_reset_count != 1:
            errors.append("cuda_peak_reset_count_changed")
        evidence = {
            "schema": RUNTIME_EVIDENCE_SCHEMA,
            "runtime_identity": self.runtime_identity,
            "runtime_identity_sha256": self.runtime_identity_sha256,
            "runtime_identity_unchanged": identity_unchanged,
            "runtime_identity_recheck_status": identity_recheck_status,
            "expected_fit_schedule_sha256": expected_fit_schedule_sha256(
                self.expected_fit_schedule
            ),
            "measurement_scope": (
                "post-ledger dataset verification, load, and scientific "
                "computation through pre-publication runtime finalization"
            ),
            "clock": "time.perf_counter_ns",
            "started_at_utc": self._started_at_utc,
            "finished_at_utc": finished_at_utc,
            "started_perf_counter_ns": self._start_ns,
            "finished_perf_counter_ns": finished_ns,
            "elapsed_seconds": elapsed_seconds,
            "memory": memory,
            "cuda": cuda_payload,
            "schedule": {
                "expected_fit_schedule_sha256": work[
                    "expected_fit_schedule_sha256"
                ],
                "observed_fit_event_sha256": work["fit_event_sha256"],
                "expected_fit_count": work["expected_fit_count"],
                "attempted_fit_count": work["attempted_fit_count"],
                "completed_fit_count": work["completed_fit_count"],
                "failed_fit_count": work["failed_fit_count"],
                "records": work["records"],
            },
            "work": {
                name: work[name]
                for name in (
                    "completed_neural_fits",
                    "completed_ridge_fits",
                    "optimizer_steps_completed",
                    "path_exposures_completed",
                    "row_exposures_completed",
                    "epochs_completed",
                )
            },
            "throughput": throughput,
            "terminal_status": str(terminal_status),
            "measurement_valid": not errors,
            "measurement_errors": errors,
        }
        self._terminal_evidence = deepcopy(evidence)
        self._finalized = True
        return evidence

    def finalize(
        self,
        *,
        tracker: FitExecutionTracker,
        terminal_status: str,
        final_runtime_identity: Mapping[str, Any],
        process_lifetime_memory: Mapping[str, Any],
    ) -> dict[str, Any]:
        return self._finish(
            tracker=tracker,
            terminal_status=terminal_status,
            final_runtime_identity=final_runtime_identity,
            process_lifetime_memory=process_lifetime_memory,
            measurement_errors=(),
            allow_active=False,
            runtime_identity_observed=True,
        )

    def abort(
        self,
        *,
        tracker: FitExecutionTracker,
        terminal_status: str,
        measurement_errors: Sequence[str],
        final_runtime_identity: Mapping[str, Any] | None,
        process_lifetime_memory: Mapping[str, Any],
    ) -> dict[str, Any]:
        errors = [str(value) for value in measurement_errors]
        if not errors or any(not value for value in errors):
            raise ValueError("runtime abort requires explicit errors")
        if self._terminal_evidence is not None:
            evidence = deepcopy(self._terminal_evidence)
            evidence["terminal_status"] = str(terminal_status)
            evidence["measurement_valid"] = False
            evidence["measurement_errors"] = list(
                dict.fromkeys(
                    [str(value) for value in evidence["measurement_errors"]]
                    + errors
                )
            )
            return evidence
        if self._finalized:
            raise RuntimeError(
                "runtime evidence session finalized without evidence"
            )
        return self._finish(
            tracker=tracker,
            terminal_status=terminal_status,
            final_runtime_identity=final_runtime_identity,
            process_lifetime_memory=process_lifetime_memory,
            measurement_errors=errors,
            allow_active=True,
            runtime_identity_observed=isinstance(
                final_runtime_identity, Mapping
            ),
        )
