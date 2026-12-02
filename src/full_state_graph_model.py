"""Deterministic typed Graph-KBE committor inference and checkpoints."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any
import weakref

import numpy as np
import torch
import torch.nn as nn

from .full_state_graph_contract import (
    EDGE_NUMERIC_FEATURES,
    EDGE_TYPE_NAMES,
    FULL_STATE_GRAPH_SCHEMA,
    GRAPH_NUMERIC_FEATURES,
    NODE_CATEGORICAL_FEATURES,
    NODE_NUMERIC_FEATURES,
    NODE_TYPES,
    FullStateGraph,
    validate_full_state_graph,
)


GRAPH_MODEL_CHECKPOINT_SCHEMA = "full_state_graph_committor_checkpoint_v1"
_HEX_40 = re.compile(r"^[0-9a-f]{40}$")
_HEX_64 = re.compile(r"^[0-9a-f]{64}$")
_GRAPHS_VALIDATION_TOKEN = object()
_SEGMENT_IDS_VALIDATION_TOKEN = object()
_FINITE_TIME_VALIDATION_TOKEN = object()
_TYPED_OFFSETS_INDEX_TOKEN = object()
_COLLATED_FULL_STATE_GRAPH_ARRAYS_TOKEN = object()
_COALESCE_FULL_STATE_GRAPH_TRANSFERS: ContextVar[bool] = ContextVar(
    "coalesce_full_state_graph_transfers",
    default=True,
)


@dataclass(frozen=True)
class _TypedOffsetsIndex:
    guard: object
    node_order: torch.Tensor
    edge_order: torch.Tensor
    node_slices: tuple[tuple[int, int], ...]
    edge_slices: tuple[tuple[int, int], ...]
    binding: tuple[Any, ...]

    def node_offsets(self, type_code: int) -> torch.Tensor:
        start, stop = self.node_slices[int(type_code)]
        return self.node_order.narrow(0, start, stop - start)

    def edge_offsets(self, type_code: int) -> torch.Tensor:
        start, stop = self.edge_slices[int(type_code)]
        return self.edge_order.narrow(0, start, stop - start)


_TYPED_OFFSETS_INDEX_REGISTRY: dict[
    int,
    tuple[
        weakref.ReferenceType[_TypedOffsetsIndex],
        tuple[Any, ...],
    ],
] = {}


def _mint_typed_offsets_index(
    *,
    node_order: torch.Tensor,
    edge_order: torch.Tensor,
    node_slices: tuple[tuple[int, int], ...],
    edge_slices: tuple[tuple[int, int], ...],
    binding: tuple[Any, ...],
) -> _TypedOffsetsIndex:
    """Register the sole internal provenance path for a typed-offset index."""

    index = _TypedOffsetsIndex(
        guard=_TYPED_OFFSETS_INDEX_TOKEN,
        node_order=node_order,
        edge_order=edge_order,
        node_slices=node_slices,
        edge_slices=edge_slices,
        binding=binding,
    )
    key = id(index)

    def discard(reference: weakref.ReferenceType[_TypedOffsetsIndex]) -> None:
        registered = _TYPED_OFFSETS_INDEX_REGISTRY.get(key)
        if registered is not None and registered[0] is reference:
            _TYPED_OFFSETS_INDEX_REGISTRY.pop(key, None)

    reference = weakref.ref(index, discard)
    _TYPED_OFFSETS_INDEX_REGISTRY[key] = (reference, binding)
    return index


@dataclass(frozen=True)
class FullStateGraphBatch:
    """Logically immutable tensors for one validated graph batch.

    Normal version-tracked tensor mutation invalidates private runtime indexes.
    ``.data`` and raw-storage writes deliberately bypass PyTorch versioning and
    are unsupported for this frozen value object.
    """

    node_numeric: torch.Tensor
    node_categorical: torch.Tensor
    node_type: torch.Tensor
    node_graph: torch.Tensor
    edge_index: torch.Tensor
    edge_numeric: torch.Tensor
    edge_type: torch.Tensor
    graph_numeric: torch.Tensor
    absorbing_failure: torch.Tensor
    terminal_processed: torch.Tensor
    terminal_target: torch.Tensor
    _segment_ids_validation_token: object | None = None
    _typed_offsets_index: _TypedOffsetsIndex | None = None


@dataclass(frozen=True)
class _CollatedFullStateGraphArrays:
    """CPU-only graph collation that can be prepared ahead of a CUDA step."""

    guard: object
    tensor_values: Mapping[str, tuple[Any, torch.dtype]]
    node_slices: tuple[tuple[int, int], ...] | None
    edge_slices: tuple[tuple[int, int], ...] | None
    segment_ids_prevalidated: bool


def _tensor_runtime_binding(value: torch.Tensor) -> tuple[Any, ...] | None:
    """Bind identity and PyTorch-versioned state without device synchronization."""

    if not torch.is_tensor(value):
        return None
    try:
        return (
            id(value),
            value.device,
            value.dtype,
            value.layout,
            tuple(value.shape),
            tuple(value.stride()),
            int(value.storage_offset()),
            int(value.data_ptr()),
            int(value._version),
        )
    except (RuntimeError, TypeError):
        return None


def _typed_offsets_binding(
    node_type: torch.Tensor,
    edge_type: torch.Tensor,
    node_order: torch.Tensor,
    edge_order: torch.Tensor,
    node_slices: tuple[tuple[int, int], ...],
    edge_slices: tuple[tuple[int, int], ...],
) -> tuple[Any, ...] | None:
    tensor_bindings = tuple(
        _tensor_runtime_binding(value)
        for value in (node_type, edge_type, node_order, edge_order)
    )
    if any(binding is None for binding in tensor_bindings):
        return None
    return (*tensor_bindings, node_slices, edge_slices)


def _offset_slices_are_well_formed(
    slices: tuple[tuple[int, int], ...],
    *,
    expected_count: int,
    total_size: int,
) -> bool:
    if not isinstance(slices, tuple) or len(slices) != int(expected_count):
        return False
    cursor = 0
    for bounds in slices:
        if not isinstance(bounds, tuple) or len(bounds) != 2:
            return False
        start, stop = bounds
        if type(start) is not int or type(stop) is not int:
            return False
        if start != cursor or stop < start:
            return False
        cursor = stop
    return cursor == int(total_size)


def _trusted_typed_offsets_index(
    batch: FullStateGraphBatch,
) -> _TypedOffsetsIndex | None:
    index = getattr(batch, "_typed_offsets_index", None)
    if not isinstance(index, _TypedOffsetsIndex):
        return None
    if index.guard is not _TYPED_OFFSETS_INDEX_TOKEN:
        return None
    registered = _TYPED_OFFSETS_INDEX_REGISTRY.get(id(index))
    if (
        registered is None
        or registered[0]() is not index
        or registered[1] != index.binding
    ):
        return None
    if (
        index.node_order.ndim != 1
        or index.node_order.dtype != torch.long
        or index.node_order.device != batch.node_type.device
        or index.edge_order.ndim != 1
        or index.edge_order.dtype != torch.long
        or index.edge_order.device != batch.edge_type.device
    ):
        return None
    if not _offset_slices_are_well_formed(
        index.node_slices,
        expected_count=len(NODE_TYPES),
        total_size=index.node_order.numel(),
    ) or not _offset_slices_are_well_formed(
        index.edge_slices,
        expected_count=len(EDGE_TYPE_NAMES),
        total_size=index.edge_order.numel(),
    ):
        return None
    current_binding = _typed_offsets_binding(
        batch.node_type,
        batch.edge_type,
        index.node_order,
        index.edge_order,
        index.node_slices,
        index.edge_slices,
    )
    if current_binding is None or current_binding != index.binding:
        return None
    return index


def _group_type_offsets(
    values: np.ndarray, type_count: int
) -> tuple[np.ndarray, tuple[tuple[int, int], ...]]:
    groups = tuple(
        np.flatnonzero(values == type_code).astype(np.int64, copy=False)
        for type_code in range(int(type_count))
    )
    slices: list[tuple[int, int]] = []
    cursor = 0
    for group in groups:
        stop = cursor + int(group.size)
        slices.append((cursor, stop))
        cursor = stop
    if cursor != int(values.size):
        raise ValueError("validated graph type array contains an unknown type")
    return np.concatenate(groups), tuple(slices)


def _should_coalesce_full_state_graph_transfers(
    target_device: torch.device,
) -> bool:
    """Use dtype-packed staging only for CUDA graph batches when enabled."""

    return (
        target_device.type == "cuda"
        and _COALESCE_FULL_STATE_GRAPH_TRANSFERS.get()
    )


@contextmanager
def _coalesced_full_state_graph_transfer_mode(
    enabled: bool,
) -> Iterator[None]:
    """Temporarily select CUDA graph-batch transfer packing in this context."""

    if type(enabled) is not bool:
        raise TypeError("coalesced graph transfer mode must be an exact bool")
    token = _COALESCE_FULL_STATE_GRAPH_TRANSFERS.set(enabled)
    try:
        yield
    finally:
        _COALESCE_FULL_STATE_GRAPH_TRANSFERS.reset(token)


def _tensorize_full_state_graph_arrays(
    values: Mapping[str, tuple[Any, torch.dtype]],
    *,
    target_device: torch.device,
    coalesce_transfers: bool,
) -> dict[str, torch.Tensor]:
    """Tensorize graph fields, optionally packing one transfer per dtype.

    The packed tensors are reshaped contiguous views whose bases stay alive
    through PyTorch's normal view ownership.  ``FullStateGraphBatch`` is
    logically immutable, so sharing a version counter within one dtype group
    is safe and makes any supported in-place mutation fail closed more broadly.
    """

    if not coalesce_transfers:
        return {
            name: torch.as_tensor(
                value,
                dtype=dtype,
                device=target_device,
            )
            for name, (value, dtype) in values.items()
        }

    dtype_groups = (
        (torch.long, np.int64),
        (torch.float64, np.float64),
        (torch.bool, np.bool_),
        (torch.float32, np.float32),
    )
    tensors: dict[str, torch.Tensor] = {}
    for torch_dtype, numpy_dtype in dtype_groups:
        group = tuple(
            (
                name,
                np.ascontiguousarray(value, dtype=numpy_dtype),
            )
            for name, (value, dtype) in values.items()
            if dtype == torch_dtype
        )
        if not group:
            continue
        packed_array = (
            group[0][1].reshape(-1)
            if len(group) == 1
            else np.concatenate(
                tuple(array.reshape(-1) for _name, array in group)
            )
        )
        packed_tensor = torch.as_tensor(
            packed_array,
            dtype=torch_dtype,
            device=target_device,
        )
        cursor = 0
        for name, array in group:
            size = int(array.size)
            flat_view = packed_tensor.narrow(0, cursor, size)
            element_strides = tuple(
                int(stride // array.itemsize) for stride in array.strides
            )
            tensors[name] = flat_view.as_strided(
                size=array.shape,
                stride=element_strides,
            )
            cursor += size
        if cursor != int(packed_tensor.numel()):
            raise RuntimeError("packed graph tensor size mismatch")

    missing = tuple(name for name in values if name not in tensors)
    if missing:
        raise RuntimeError(
            "unsupported dtype in packed graph tensor fields: "
            + ", ".join(missing)
        )
    return {name: tensors[name] for name in values}


def default_graph_model_config() -> dict[str, Any]:
    return {
        "hidden_dim": 96,
        "message_blocks": 3,
        "mlp_layers": 2,
        "activation": "silu",
        "dropout": 0.05,
    }


def _normalize_model_config(config: Mapping[str, Any]) -> dict[str, Any]:
    merged = {**default_graph_model_config(), **dict(config)}
    normalized = {
        "hidden_dim": int(merged["hidden_dim"]),
        "message_blocks": int(merged["message_blocks"]),
        "mlp_layers": int(merged["mlp_layers"]),
        "activation": str(merged["activation"]).strip().lower(),
        "dropout": float(merged["dropout"]),
    }
    for name in (
        "hidden_dim",
        "message_blocks",
        "mlp_layers",
    ):
        if normalized[name] <= 0:
            raise ValueError(f"graph model {name} must be positive")
    if normalized["activation"] != "silu":
        raise ValueError("Graph-KBE v1 requires silu activation")
    if not math.isfinite(normalized["dropout"]) or not (
        0.0 <= normalized["dropout"] < 1.0
    ):
        raise ValueError("graph model dropout must be finite and in [0, 1)")
    return normalized


def _configure_deterministic_torch() -> None:
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


class _DeterministicSegmentSum(torch.autograd.Function):
    """Stable segment reduction with an explicit higher-order derivative."""

    @staticmethod
    def forward(
        ctx: Any,
        values: torch.Tensor,
        segment_ids: torch.Tensor,
        segment_count: int,
    ) -> torch.Tensor:
        ctx.save_for_backward(segment_ids)
        count = int(segment_count)
        if segment_ids.numel() == 0:
            return torch.zeros(
                (count, *values.shape[1:]),
                dtype=values.dtype,
                device=values.device,
            )
        order = torch.argsort(segment_ids, stable=True)
        ordered_ids = segment_ids.index_select(0, order)
        ordered_values = values.index_select(0, order)
        lengths = torch.bincount(ordered_ids, minlength=count)
        return torch.segment_reduce(
            ordered_values,
            reduce="sum",
            lengths=lengths,
            axis=0,
        )

    @staticmethod
    def backward(
        ctx: Any, gradient: torch.Tensor
    ) -> tuple[torch.Tensor, None, None]:
        (segment_ids,) = ctx.saved_tensors
        return gradient.index_select(0, segment_ids), None, None


def deterministic_segment_sum(
    values: torch.Tensor,
    segment_ids: torch.Tensor,
    segment_count: int,
    *,
    _segment_ids_validation_token: object | None = None,
) -> torch.Tensor:
    """Stable-sort segment sum without CUDA atomic accumulation.

    The keyword-only fast path skips only the device range reductions. Shape,
    dtype, alignment, and segment-count checks remain active, and untrusted
    callers retain the fail-closed default.
    """

    if values.ndim < 1:
        raise ValueError("segment values must have a leading row dimension")
    ids = segment_ids.reshape(-1)
    if ids.dtype != torch.long:
        raise ValueError("segment_ids must use torch.long")
    if ids.numel() != values.shape[0]:
        raise ValueError("segment_ids must align with value rows")
    count = int(segment_count)
    if count < 0:
        raise ValueError("segment_count must be nonnegative")
    ids_are_prevalidated = (
        _segment_ids_validation_token is _SEGMENT_IDS_VALIDATION_TOKEN
    )
    if not ids_are_prevalidated and ids.numel() and (
        bool(torch.any(ids < 0)) or bool(torch.any(ids >= count))
    ):
        raise ValueError("segment id is outside segment_count")
    return _DeterministicSegmentSum.apply(values, ids, count)


def _make_mlp(
    input_dim: int,
    output_dim: int,
    *,
    hidden_dim: int,
    layers: int,
    dropout: float,
) -> nn.Sequential:
    modules: list[nn.Module] = []
    current = int(input_dim)
    for _ in range(max(0, int(layers) - 1)):
        modules.append(nn.Linear(current, hidden_dim))
        modules.append(nn.SiLU())
        if dropout > 0.0:
            modules.append(nn.Dropout(dropout))
        current = hidden_dim
    modules.append(nn.Linear(current, output_dim))
    return nn.Sequential(*modules)


class _TypedMessageBlock(nn.Module):
    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__()
        hidden = int(config["hidden_dim"])
        layers = int(config["mlp_layers"])
        dropout = float(config["dropout"])
        edge_input = hidden + len(EDGE_NUMERIC_FEATURES)
        self.edge_mlps = nn.ModuleList(
            [
                _make_mlp(
                    edge_input,
                    hidden,
                    hidden_dim=hidden,
                    layers=layers,
                    dropout=dropout,
                )
                for _ in EDGE_TYPE_NAMES
            ]
        )
        self.update_mlps = nn.ModuleList(
            [
                _make_mlp(
                    2 * hidden,
                    hidden,
                    hidden_dim=hidden,
                    layers=layers,
                    dropout=dropout,
                )
                for _ in NODE_TYPES
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in NODE_TYPES])

    def forward(
        self,
        node_state: torch.Tensor,
        node_type: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        edge_numeric: torch.Tensor,
        *,
        _segment_ids_validation_token: object | None = None,
        _typed_offsets_index: _TypedOffsetsIndex | None = None,
    ) -> torch.Tensor:
        source = edge_index[0]
        destination = edge_index[1]
        message_parts: list[torch.Tensor] = []
        destination_parts: list[torch.Tensor] = []
        for type_code, mlp in enumerate(self.edge_mlps):
            offsets = (
                _typed_offsets_index.edge_offsets(type_code)
                if _typed_offsets_index is not None
                else torch.nonzero(
                    edge_type == type_code, as_tuple=False
                ).flatten()
            )
            if offsets.numel() == 0:
                continue
            typed_source = source.index_select(0, offsets)
            typed_destination = destination.index_select(0, offsets)
            typed_input = torch.cat(
                [
                    node_state.index_select(0, typed_source),
                    edge_numeric.index_select(0, offsets),
                ],
                dim=1,
            )
            message_parts.append(mlp(typed_input))
            destination_parts.append(typed_destination)
        if message_parts:
            messages = torch.cat(message_parts, dim=0)
            destinations = torch.cat(destination_parts, dim=0)
            aggregate = deterministic_segment_sum(
                messages,
                destinations,
                node_state.shape[0],
                _segment_ids_validation_token=(
                    _segment_ids_validation_token
                ),
            )
        else:
            aggregate = torch.zeros_like(node_state)

        updated = torch.zeros_like(node_state)
        for type_code, (mlp, norm) in enumerate(zip(self.update_mlps, self.norms)):
            offsets = (
                _typed_offsets_index.node_offsets(type_code)
                if _typed_offsets_index is not None
                else torch.nonzero(
                    node_type == type_code, as_tuple=False
                ).flatten()
            )
            if offsets.numel() == 0:
                continue
            current = node_state.index_select(0, offsets)
            typed_aggregate = aggregate.index_select(0, offsets)
            next_state = norm(current + mlp(torch.cat([current, typed_aggregate], dim=1)))
            updated.index_copy_(0, offsets, next_state)
        return updated


class FullStateGraphCommittor(nn.Module):
    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__()
        _configure_deterministic_torch()
        self.config = _normalize_model_config(config)
        hidden = int(self.config["hidden_dim"])
        node_input_dim = len(NODE_NUMERIC_FEATURES) + len(
            NODE_CATEGORICAL_FEATURES
        )
        self.node_encoders = nn.ModuleList(
            [
                _make_mlp(
                    node_input_dim,
                    hidden,
                    hidden_dim=hidden,
                    layers=int(self.config["mlp_layers"]),
                    dropout=float(self.config["dropout"]),
                )
                for _ in NODE_TYPES
            ]
        )
        self.message_blocks = nn.ModuleList(
            [
                _TypedMessageBlock(self.config)
                for _ in range(int(self.config["message_blocks"]))
            ]
        )
        graph_feature_dim = 2 + len(GRAPH_NUMERIC_FEATURES) - 1
        self.readout = _make_mlp(
            len(NODE_TYPES) * hidden + graph_feature_dim,
            1,
            hidden_dim=hidden,
            layers=int(self.config["mlp_layers"]),
            dropout=float(self.config["dropout"]),
        )

    def _engineer_features(
        self, batch: FullStateGraphBatch, time: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        graph_numeric64 = batch.graph_numeric.to(dtype=torch.float64)
        terminal_time = graph_numeric64[:, 0].clamp_min(1e-12)
        time_fraction = time / terminal_time
        terminal_slack = (terminal_time - time) / terminal_time
        graph_tail = graph_numeric64[:, 1:]
        graph_features = torch.cat(
            [
                time_fraction[:, None],
                terminal_slack[:, None],
                graph_tail,
            ],
            dim=1,
        ).to(dtype=torch.float32)

        node_numeric64 = batch.node_numeric.to(dtype=torch.float64).clone()
        node_time = time.index_select(0, batch.node_graph)
        node_terminal = terminal_time.index_select(0, batch.node_graph)
        due_index = NODE_NUMERIC_FEATURES.index("absolute_due_time")
        release_index = NODE_NUMERIC_FEATURES.index("absolute_release_time")
        loc_index = NODE_CATEGORICAL_FEATURES.index("loc_kind")
        subclass_mask = batch.node_type == NODE_TYPES.index("subclass")
        unreleased_mask = (
            (batch.node_type == NODE_TYPES.index("job"))
            & (batch.node_categorical[:, loc_index] == 0)
        )
        due_slack = torch.zeros_like(node_time)
        due_slack[subclass_mask] = (
            node_numeric64[subclass_mask, due_index] - node_time[subclass_mask]
        ) / node_terminal[subclass_mask]
        release_slack = torch.zeros_like(node_time)
        release_slack[unreleased_mask] = (
            node_numeric64[unreleased_mask, release_index]
            - node_time[unreleased_mask]
        ) / node_terminal[unreleased_mask]
        node_numeric64[:, due_index] = due_slack
        node_numeric64[:, release_index] = release_slack
        node_features = (
            torch.sign(node_numeric64) * torch.log1p(torch.abs(node_numeric64))
        ).to(dtype=torch.float32)

        edge_numeric64 = batch.edge_numeric.to(dtype=torch.float64)
        edge_features = (
            torch.sign(edge_numeric64) * torch.log1p(torch.abs(edge_numeric64))
        ).to(dtype=torch.float32)
        return node_features, edge_features, graph_features

    def forward(
        self,
        batch: FullStateGraphBatch,
        time: torch.Tensor,
        *,
        _finite_time_validation_token: object | None = None,
    ) -> torch.Tensor:
        if time.ndim != 1 or time.numel() != batch.graph_numeric.shape[0]:
            raise ValueError("time must have one value per graph")
        if time.dtype != torch.float64:
            raise ValueError("Graph-KBE time must use torch.float64")
        if time.device != batch.graph_numeric.device:
            raise ValueError("time and graph batch must use the same device")
        time_has_private_proof = (
            _finite_time_validation_token is _FINITE_TIME_VALIDATION_TOKEN
        )
        if not time_has_private_proof and not bool(
            torch.all(torch.isfinite(time))
        ):
            raise ValueError("Graph-KBE time must be finite")
        node_features, edge_features, graph_features = self._engineer_features(
            batch, time
        )
        segment_ids_validation_token = (
            _SEGMENT_IDS_VALIDATION_TOKEN
            if getattr(batch, "_segment_ids_validation_token", None)
            is _SEGMENT_IDS_VALIDATION_TOKEN
            else None
        )
        typed_offsets_index = _trusted_typed_offsets_index(batch)

        categorical64 = batch.node_categorical.to(dtype=torch.float64)
        categorical_features = (
            torch.sign(categorical64) * torch.log1p(torch.abs(categorical64))
        ).to(dtype=torch.float32)
        node_input = torch.cat(
            [node_features, categorical_features], dim=1
        )
        hidden = int(self.config["hidden_dim"])
        node_state = torch.zeros(
            (node_input.shape[0], hidden),
            dtype=node_input.dtype,
            device=node_input.device,
        )
        for type_code, encoder in enumerate(self.node_encoders):
            offsets = (
                typed_offsets_index.node_offsets(type_code)
                if typed_offsets_index is not None
                else torch.nonzero(
                    batch.node_type == type_code, as_tuple=False
                ).flatten()
            )
            if offsets.numel() == 0:
                continue
            node_state.index_copy_(
                0, offsets, encoder(node_input.index_select(0, offsets))
            )

        for block in self.message_blocks:
            node_state = block(
                node_state,
                batch.node_type,
                batch.edge_index,
                batch.edge_type,
                edge_features,
                _segment_ids_validation_token=(
                    segment_ids_validation_token
                ),
                _typed_offsets_index=typed_offsets_index,
            )

        graph_count = int(batch.graph_numeric.shape[0])
        typed_graph_id = batch.node_graph * len(NODE_TYPES) + batch.node_type
        type_sum = deterministic_segment_sum(
            node_state,
            typed_graph_id,
            graph_count * len(NODE_TYPES),
            _segment_ids_validation_token=segment_ids_validation_token,
        )
        type_count = deterministic_segment_sum(
            torch.ones(
                (node_state.shape[0], 1),
                dtype=node_state.dtype,
                device=node_state.device,
            ),
            typed_graph_id,
            graph_count * len(NODE_TYPES),
            _segment_ids_validation_token=segment_ids_validation_token,
        )
        type_mean = type_sum / type_count.clamp_min(1.0)
        pooled = type_mean.reshape(graph_count, len(NODE_TYPES) * hidden)
        interior = torch.sigmoid(
            self.readout(torch.cat([pooled, graph_features], dim=1)).squeeze(1)
        )
        terminal = torch.where(
            batch.terminal_processed,
            batch.terminal_target.to(dtype=interior.dtype),
            interior,
        )
        return torch.where(
            batch.absorbing_failure, torch.zeros_like(terminal), terminal
        )


def _collate_full_state_graph_arrays(
    graphs: Sequence[FullStateGraph],
    *,
    graphs_already_validated: bool = False,
    _graphs_validation_token: object | None = None,
) -> _CollatedFullStateGraphArrays:
    """Collate immutable graph arrays without touching a CUDA context.

    Public callers retain the fail-closed default.  The opt-in fast path is for
    graphs taken unchanged from a dataset that has just passed
    ``validate_full_state_kbe_dataset``.  Keeping this phase CPU-only lets the
    recovery prefetch thread overlap deterministic NumPy collation with the
    current GPU step while preserving the exact tensorization path.
    """

    graph_list = list(graphs)
    if not graph_list:
        raise ValueError("at least one full-state graph is required")
    graphs_have_private_proof = (
        _graphs_validation_token is _GRAPHS_VALIDATION_TOKEN
    )
    if not bool(graphs_already_validated) and not graphs_have_private_proof:
        for graph in graph_list:
            validate_full_state_graph(graph)
    context_hashes = {str(graph.context_sha256) for graph in graph_list}
    if len(context_hashes) != 1:
        raise ValueError("one graph batch cannot mix static contexts")

    node_numeric_rows: list[np.ndarray] = []
    node_categorical_rows: list[np.ndarray] = []
    node_type_rows: list[np.ndarray] = []
    node_graph_rows: list[np.ndarray] = []
    edge_index_rows: list[np.ndarray] = []
    edge_numeric_rows: list[np.ndarray] = []
    edge_type_rows: list[np.ndarray] = []
    node_offset = 0
    for graph_index, graph in enumerate(graph_list):
        node_count = int(graph.node_type.size)
        node_numeric_rows.append(graph.node_numeric)
        node_categorical_rows.append(graph.node_categorical)
        node_type_rows.append(graph.node_type.astype(np.int64, copy=False))
        node_graph_rows.append(
            np.full(node_count, graph_index, dtype=np.int64)
        )
        edge_index_rows.append(graph.edge_index + node_offset)
        edge_numeric_rows.append(graph.edge_numeric)
        edge_type_rows.append(graph.edge_type.astype(np.int64, copy=False))
        node_offset += node_count

    node_type_array = np.concatenate(node_type_rows)
    edge_type_array = np.concatenate(edge_type_rows)
    tensor_values: dict[str, tuple[Any, torch.dtype]] = {
        "node_type": (node_type_array, torch.long),
        "edge_type": (edge_type_array, torch.long),
    }
    node_slices: tuple[tuple[int, int], ...] | None = None
    edge_slices: tuple[tuple[int, int], ...] | None = None
    if graphs_have_private_proof or not bool(graphs_already_validated):
        node_order_array, node_slices = _group_type_offsets(
            node_type_array, len(NODE_TYPES)
        )
        edge_order_array, edge_slices = _group_type_offsets(
            edge_type_array, len(EDGE_TYPE_NAMES)
        )
        tensor_values["node_order"] = (node_order_array, torch.long)
        tensor_values["edge_order"] = (edge_order_array, torch.long)

    tensor_values.update(
        {
            "node_numeric": (np.vstack(node_numeric_rows), torch.float64),
            "node_categorical": (
                np.vstack(node_categorical_rows),
                torch.long,
            ),
            "node_graph": (np.concatenate(node_graph_rows), torch.long),
            "edge_index": (np.hstack(edge_index_rows), torch.long),
            "edge_numeric": (np.vstack(edge_numeric_rows), torch.float64),
            "graph_numeric": (
                np.vstack([graph.graph_numeric for graph in graph_list]),
                torch.float64,
            ),
            "absorbing_failure": (
                [bool(graph.absorbing_failure) for graph in graph_list],
                torch.bool,
            ),
            "terminal_processed": (
                [bool(graph.terminal_processed) for graph in graph_list],
                torch.bool,
            ),
            "terminal_target": (
                [float(graph.terminal_target) for graph in graph_list],
                torch.float32,
            ),
        }
    )
    return _CollatedFullStateGraphArrays(
        guard=_COLLATED_FULL_STATE_GRAPH_ARRAYS_TOKEN,
        tensor_values=MappingProxyType(tensor_values),
        node_slices=node_slices,
        edge_slices=edge_slices,
        segment_ids_prevalidated=(
            graphs_have_private_proof or not bool(graphs_already_validated)
        ),
    )


def _tensorize_collated_full_state_graph_arrays(
    collated: _CollatedFullStateGraphArrays,
    *,
    device: str | torch.device | None = None,
) -> FullStateGraphBatch:
    """Tensorize one internally collated graph batch on the requested device."""

    if (
        not isinstance(collated, _CollatedFullStateGraphArrays)
        or collated.guard is not _COLLATED_FULL_STATE_GRAPH_ARRAYS_TOKEN
        or not isinstance(collated.tensor_values, Mapping)
        or not collated.tensor_values
    ):
        raise ValueError("collated full-state graph arrays are invalid")
    target_device = torch.device("cpu" if device is None else device)
    tensors = _tensorize_full_state_graph_arrays(
        collated.tensor_values,
        target_device=target_device,
        coalesce_transfers=(
            _should_coalesce_full_state_graph_transfers(target_device)
        ),
    )
    node_type = tensors["node_type"]
    edge_type = tensors["edge_type"]
    typed_offsets_index: _TypedOffsetsIndex | None = None
    if collated.node_slices is not None and collated.edge_slices is not None:
        node_order = tensors["node_order"]
        edge_order = tensors["edge_order"]
        binding = _typed_offsets_binding(
            node_type,
            edge_type,
            node_order,
            edge_order,
            collated.node_slices,
            collated.edge_slices,
        )
        if binding is not None:
            typed_offsets_index = _mint_typed_offsets_index(
                node_order=node_order,
                edge_order=edge_order,
                node_slices=collated.node_slices,
                edge_slices=collated.edge_slices,
                binding=binding,
            )

    return FullStateGraphBatch(
        node_numeric=tensors["node_numeric"],
        node_categorical=tensors["node_categorical"],
        node_type=node_type,
        node_graph=tensors["node_graph"],
        edge_index=tensors["edge_index"],
        edge_numeric=tensors["edge_numeric"],
        edge_type=edge_type,
        graph_numeric=tensors["graph_numeric"],
        absorbing_failure=tensors["absorbing_failure"],
        terminal_processed=tensors["terminal_processed"],
        terminal_target=tensors["terminal_target"],
        _segment_ids_validation_token=(
            _SEGMENT_IDS_VALIDATION_TOKEN
            if collated.segment_ids_prevalidated
            else None
        ),
        _typed_offsets_index=typed_offsets_index,
    )


def batch_full_state_graphs(
    graphs: Sequence[FullStateGraph],
    *,
    device: str | torch.device | None = None,
    graphs_already_validated: bool = False,
    _graphs_validation_token: object | None = None,
) -> FullStateGraphBatch:
    """Batch graphs, optionally reusing validation from a trusted boundary."""

    collated = _collate_full_state_graph_arrays(
        graphs,
        graphs_already_validated=graphs_already_validated,
        _graphs_validation_token=_graphs_validation_token,
    )
    return _tensorize_collated_full_state_graph_arrays(
        collated,
        device=device,
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        dict(payload),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _feature_schema_payload() -> dict[str, Any]:
    return {
        "graph_schema": FULL_STATE_GRAPH_SCHEMA,
        "node_types": list(NODE_TYPES),
        "edge_types": list(EDGE_TYPE_NAMES),
        "node_numeric_features": list(NODE_NUMERIC_FEATURES),
        "node_categorical_features": list(NODE_CATEGORICAL_FEATURES),
        "edge_numeric_features": list(EDGE_NUMERIC_FEATURES),
        "graph_numeric_features": list(GRAPH_NUMERIC_FEATURES),
    }


def _require_finite_checkpoint_state(
    state_dict: Mapping[str, Any], *, stage: str
) -> None:
    for name, value in state_dict.items():
        if (
            torch.is_tensor(value)
            and (torch.is_floating_point(value) or torch.is_complex(value))
            and not bool(torch.all(torch.isfinite(value)))
        ):
            raise FloatingPointError(
                f"graph checkpoint state_dict is nonfinite {stage}: {name}"
            )


def save_full_state_graph_checkpoint(
    model: FullStateGraphCommittor,
    weights_path: str | Path,
    metadata_path: str | Path,
    *,
    context_sha256: str,
    source_commit: str,
    seed: int,
) -> dict[str, Any]:
    context_hash = str(context_sha256).lower()
    commit = str(source_commit).lower()
    if not _HEX_64.fullmatch(context_hash):
        raise ValueError("checkpoint context_sha256 must be 64 lowercase hex")
    if not _HEX_40.fullmatch(commit):
        raise ValueError("checkpoint source_commit must be 40 lowercase hex")
    seed_value = int(seed)
    if seed_value < 0:
        raise ValueError("checkpoint seed must be nonnegative")
    state_dict = {
        key: value.detach().cpu() for key, value in model.state_dict().items()
    }
    if not state_dict or not all(
        torch.is_tensor(value) for value in state_dict.values()
    ):
        raise ValueError("checkpoint state_dict must contain tensors only")
    _require_finite_checkpoint_state(state_dict, stage="before save")
    weights = Path(weights_path)
    metadata = Path(metadata_path)
    weights.parent.mkdir(parents=True, exist_ok=True)
    metadata.parent.mkdir(parents=True, exist_ok=True)
    weights_tmp = weights.with_name(f".{weights.name}.{os.getpid()}.tmp")
    metadata_tmp = metadata.with_name(f".{metadata.name}.{os.getpid()}.tmp")
    try:
        torch.save(state_dict, weights_tmp)
        os.replace(weights_tmp, weights)
        payload: dict[str, Any] = {
            "schema_version": GRAPH_MODEL_CHECKPOINT_SCHEMA,
            "model_config": dict(model.config),
            "feature_schema": _feature_schema_payload(),
            "context_sha256": context_hash,
            "source_commit": commit,
            "seed": seed_value,
            "weights_file": weights.name,
            "weights_sha256": _file_sha256(weights),
        }
        result = {
            **payload,
            "metadata_sha256": _canonical_json_sha256(payload),
        }
        metadata_tmp.write_text(
            json.dumps(
                result,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        os.replace(metadata_tmp, metadata)
        return result
    finally:
        for temporary in (weights_tmp, metadata_tmp):
            if temporary.exists():
                temporary.unlink()


def load_full_state_graph_checkpoint(
    weights_path: str | Path,
    metadata_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    expected_context_sha256: str | None = None,
) -> tuple[FullStateGraphCommittor, dict[str, Any]]:
    weights = Path(weights_path)
    metadata_file = Path(metadata_path)
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    supplied_metadata_hash = str(metadata.get("metadata_sha256", ""))
    payload = {
        key: value for key, value in metadata.items() if key != "metadata_sha256"
    }
    if not _HEX_64.fullmatch(supplied_metadata_hash) or (
        _canonical_json_sha256(payload) != supplied_metadata_hash
    ):
        raise ValueError("checkpoint metadata sha256 mismatch")
    if str(metadata.get("schema_version", "")) != GRAPH_MODEL_CHECKPOINT_SCHEMA:
        raise ValueError("unsupported graph model checkpoint schema")
    if metadata.get("feature_schema") != _feature_schema_payload():
        raise ValueError("graph checkpoint feature schema mismatch")
    context_hash = str(metadata.get("context_sha256", ""))
    if not _HEX_64.fullmatch(context_hash):
        raise ValueError("graph checkpoint context sha256 is invalid")
    if expected_context_sha256 is not None and context_hash != str(
        expected_context_sha256
    ):
        raise ValueError("graph checkpoint context compatibility mismatch")
    if str(metadata.get("weights_sha256", "")) != _file_sha256(weights):
        raise ValueError("graph checkpoint weights sha256 mismatch")
    if str(metadata.get("weights_file", "")) != weights.name:
        raise ValueError("graph checkpoint weights filename mismatch")
    if not _HEX_40.fullmatch(str(metadata.get("source_commit", ""))):
        raise ValueError("graph checkpoint source commit is invalid")
    raw_seed = metadata.get("seed")
    if isinstance(raw_seed, bool) or not isinstance(raw_seed, int) or raw_seed < 0:
        raise ValueError("graph checkpoint seed is invalid")

    state_dict = torch.load(weights, map_location="cpu", weights_only=True)
    if not isinstance(state_dict, Mapping) or not state_dict or not all(
        isinstance(key, str) and torch.is_tensor(value)
        for key, value in state_dict.items()
    ):
        raise ValueError("graph checkpoint must contain a tensor-only state_dict")
    _require_finite_checkpoint_state(state_dict, stage="after load")
    if not isinstance(metadata.get("model_config"), Mapping):
        raise ValueError("graph checkpoint model_config is invalid")
    model = FullStateGraphCommittor(metadata["model_config"])
    model.load_state_dict(dict(state_dict), strict=True)
    model.to(torch.device(device))
    return model, dict(metadata)
