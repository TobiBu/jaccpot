"""Dedicated prepare/evaluate pipeline for large-N GPU radix solidfmm runs."""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING, Any, Callable, Optional, Union

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from jaccpot._env import env_choice, env_float, env_int
from jaccpot._jax_compat import Tracer

# `_read_large_n_env_config` is re-imported although only its memoising wrapper
# is called here: it was a module attribute of this module before Tier 1.8, and
# the F16 lesson from `near_field.py` is that a module's attribute surface is
# wider than its import surface. Keeping it costs nothing and cannot break a
# caller that reaches it as `_large_n_pipeline._read_large_n_env_config`.
from ._lane_platform import lane_policy_backend
from ._large_n_env import _large_n_env_config_for_fmm
from ._large_n_nearfield import (
    build_large_n_leaf_particle_groups,
    build_large_n_nearfield_precompute,
    build_large_n_target_owned_blocks,
    build_large_n_target_owned_blocks_static,
    evaluate_large_n_nearfield_fast_lane,
    resolve_large_n_execution_config,
)
from ._large_n_types import (
    LargeNCompiledState,
    LargeNExecutionConfig,
    LargeNPreparedState,
    LargeNPrepareRequest,
    RadixFastNearfieldPayload,
    large_n_as_prepared_state,
    large_n_to_compiled_state,
)
from .dtypes import INDEX_DTYPE

if TYPE_CHECKING:  # pragma: no cover - annotations only, no runtime import
    # The engine lives in `_fmm_impl`, which reaches this module through the
    # mixins it inherits, so this import must stay under TYPE_CHECKING or it
    # would form the cycle ARCHITECTURE section 8 forbids. Unlike `self` on a
    # mixin, `fmm` here is an ordinary parameter, so naming the engine is both
    # valid and what lets the `fmm.<attribute>` reads below be checked at all
    # (audit E.4 bucket E).
    from ._fmm_impl import FMMEngine

__all__ = [
    "can_use_large_n_prepare_path",
    "evaluate_large_n_farfield_accelerations",
    "evaluate_large_n_nearfield_accelerations",
    "evaluate_large_n_potential",
    "evaluate_large_n_split_accelerations",
    "evaluate_large_n_state",
    "prepare_large_n_state",
    "record_fused_nearfield_caps",
    "resolve_large_n_l2p",
]


def _contains_jax_tracer(value: Any) -> bool:
    """Return ``True`` when a pytree contains any JAX tracer leaf.

    Parameters
    ----------
    value : Any
        Pytree to inspect.

    Returns
    -------
    bool
        ``True`` if any leaf is a tracer, which is the gate on every host-side
        decision this module makes.
    """
    return any(isinstance(leaf, Tracer) for leaf in jax.tree_util.tree_leaves(value))


def _build_radix_fast_lane_payloads(
    *,
    execution_config: LargeNExecutionConfig,
    leaf_particle_indices: Array,
    leaf_particle_mask: Array,
    target_block_source_leaf_ids_padded: Optional[Array],
    target_block_valid_mask_padded: Optional[Array],
    target_block_source_leaf_ids: Optional[Array],
    target_block_valid_mask: Optional[Array],
    target_block_offsets: Optional[Array],
    block_size: int,
    overflow_active_blocks: int,
    fused_device_mode: bool,
    fused_payload_enabled: bool,
    csr_lane: bool,
    nearfield_target_leaf_batch_size: int,
    nearfield_target_block_tile_size: int,
    nearfield_target_block_tile_scan_unroll: int,
    nearfield_target_block_batch_scan_unroll: int,
) -> tuple[Optional[RadixFastNearfieldPayload], Optional[RadixFastNearfieldPayload]]:
    """Build the radix fast-lane near-field payloads, or ``(None, None)``.

    Extracted verbatim from :func:`prepare_large_n_state` (audit item **F11**):
    the body, its guard and every value it computes are unchanged. The guard
    lives inside rather than at the call site so the driver reads as a single
    assignment, and ``(None, None)`` -- the values the driver initialised
    immediately before this block -- is what comes back when the lane does not
    apply.

    Parameters
    ----------
    execution_config : LargeNExecutionConfig
        Resolved large-N execution configuration; ``radix_fast_lane`` gates the
        whole build.
    leaf_particle_indices : Array
        Per-leaf particle indices. An empty array disables the lane.
    leaf_particle_mask : Array
        Validity mask aligned with ``leaf_particle_indices``.
    target_block_source_leaf_ids_padded : Optional[Array]
        Padded source-leaf ids per target block; ``None`` disables the lane.
    target_block_valid_mask_padded : Optional[Array]
        Padded validity mask for those ids; ``None`` disables the lane.
    target_block_source_leaf_ids : Optional[Array]
        Unpadded source-leaf ids, used for the overflow payload.
    target_block_valid_mask : Optional[Array]
        Unpadded validity mask, used for the overflow payload.
    target_block_offsets : Optional[Array]
        CSR offsets over target blocks.
    block_size : int
        Target-owned block size.
    overflow_active_blocks : int
        Active block count for the overflow payload.
    fused_device_mode : bool
        Whether the fused device lane is in force.
    fused_payload_enabled : bool
        Whether the fused payload is enabled for this build.
    csr_lane : bool
        Whether the CSR near-field lane will run
        (:func:`jaccpot.nearfield._fast_lane._nearfield_csr_lane_active`). The
        rectangle is then a one-block placeholder, so the per-particle source
        payload is never materialised from it.
    nearfield_target_leaf_batch_size : int
        Target-leaf batch size for the fast lane.
    nearfield_target_block_tile_size : int
        Fallback block tile size.
    nearfield_target_block_tile_scan_unroll : int
        Source-slot scan unroll factor.
    nearfield_target_block_batch_scan_unroll : int
        Target-batch scan unroll factor.

    Returns
    -------
    tuple[Optional[RadixFastNearfieldPayload], Optional[RadixFastNearfieldPayload]]
        The fast-lane payload and the overflow payload, either of which may be
        ``None``.
    """
    radix_fast_payload = None
    radix_overflow_payload = None
    if (
        bool(execution_config.radix_fast_lane)
        and target_block_source_leaf_ids_padded is not None
        and target_block_valid_mask_padded is not None
        and int(leaf_particle_indices.size) > 0
    ):
        source_slot_tile_raw = os.environ.get(
            "JACCPOT_LARGE_N_RADIX_FAST_SOURCE_SLOT_TILE",
            "64",
        )
        batch_tile_t = int(nearfield_target_leaf_batch_size)
        try:
            source_slot_tile = max(1, int(source_slot_tile_raw))
        except Exception:
            source_slot_tile = 64
        source_slot_scan_unroll = int(nearfield_target_block_tile_scan_unroll)
        target_batch_scan_unroll = int(nearfield_target_block_batch_scan_unroll)
        fallback_block_tile_size = int(nearfield_target_block_tile_size)

        target_particle_ids = jnp.asarray(leaf_particle_indices, dtype=INDEX_DTYPE)
        target_particle_mask = jnp.asarray(leaf_particle_mask, dtype=bool)
        source_leaf_ids_padded = jnp.asarray(
            target_block_source_leaf_ids_padded, dtype=INDEX_DTYPE
        )
        source_leaf_valid_padded = jnp.asarray(
            target_block_valid_mask_padded, dtype=bool
        )

        num_target_leaves = int(target_particle_ids.shape[0])
        target_leaf_ids = jnp.arange(num_target_leaves, dtype=INDEX_DTYPE)
        source_slots = int(source_leaf_ids_padded.shape[1]) * int(
            source_leaf_ids_padded.shape[2]
        )
        source_leaf_size = int(target_particle_ids.shape[1])

        source_leaf_ids_flat = source_leaf_ids_padded.reshape(
            (num_target_leaves, source_slots)
        )
        source_leaf_valid_flat = source_leaf_valid_padded.reshape(
            (num_target_leaves, source_slots)
        )
        safe_source_leaf_ids = jnp.where(
            source_leaf_valid_flat, source_leaf_ids_flat, 0
        )

        # through `_env`: the fused lane's CPU route scopes this to 0
        # (`runtime._lane_platform`)
        payload_max_mb = env_float(
            "JACCPOT_LARGE_N_RADIX_FAST_PAYLOAD_MAX_MB", 1024.0, minimum=0.0
        )
        est_payload_bytes = float(
            num_target_leaves
            * max(1, source_slots)
            * max(1, source_leaf_size)
            * (jnp.dtype(INDEX_DTYPE).itemsize + jnp.dtype(bool).itemsize)
        )
        est_payload_mb = est_payload_bytes / (1024.0 * 1024.0)

        # Never from the CSR lane's one-block placeholder: a materialised payload
        # selects the pairs kernel over the prepacked CSR lane, which then reads
        # only the first block of each leaf's neighbours (rel-L2 0.070 at 2e5 on
        # an A100 with the default 1024 MB budget, 2026-10-09; the benches set the
        # budget to 0 and never saw it).
        materialize_source_particle_payload = (
            source_slots > 0
            and not bool(csr_lane)
            and est_payload_mb <= payload_max_mb
            and ((not bool(fused_device_mode)) or bool(fused_payload_enabled))
        )
        if bool(materialize_source_particle_payload):
            source_particle_ids = target_particle_ids[safe_source_leaf_ids]
            source_particle_mask = (
                target_particle_mask[safe_source_leaf_ids]
                & source_leaf_valid_flat[:, :, None]
            )
        else:
            # Fused mode defaults to the smaller source-leaf fallback to keep
            # production memory stable; the source-particle payload can be
            # enabled explicitly for nearfield launch-count A/B tests.
            source_particle_ids = jnp.zeros((0, 0, 0), dtype=INDEX_DTYPE)
            source_particle_mask = jnp.zeros((0, 0, 0), dtype=bool)

        radix_fast_payload = RadixFastNearfieldPayload(
            target_leaf_ids=target_leaf_ids,
            target_particle_ids=target_particle_ids,
            target_particle_mask=target_particle_mask,
            source_leaf_ids=source_leaf_ids_padded,
            source_leaf_valid_mask=source_leaf_valid_padded,
            source_particle_ids=source_particle_ids,
            source_particle_mask=source_particle_mask,
            batch_tile_t=int(batch_tile_t),
            batch_tile_s=int(source_slot_tile),
            source_slot_scan_unroll=int(source_slot_scan_unroll),
            target_batch_scan_unroll=int(target_batch_scan_unroll),
            fallback_block_tile_size=int(fallback_block_tile_size),
            fallback_tile_scan_unroll=int(source_slot_scan_unroll),
            fallback_batch_scan_unroll=int(target_batch_scan_unroll),
        )

        if (
            (not bool(fused_device_mode))
            and overflow_active_blocks > 0
            and target_block_offsets is not None
            and target_block_source_leaf_ids is not None
            and target_block_valid_mask is not None
        ):
            overflow_counts = target_block_offsets[1:] - target_block_offsets[:-1]
            max_overflow_blocks = (
                int(jnp.max(overflow_counts))
                if int(overflow_counts.shape[0]) > 0
                else 0
            )
            if max_overflow_blocks > 0:
                overflow_block_tile = max(1, int(nearfield_target_block_tile_size))
                aligned_overflow_blocks = (
                    (max_overflow_blocks + overflow_block_tile - 1)
                    // overflow_block_tile
                ) * overflow_block_tile
                overflow_source_slots = int(aligned_overflow_blocks) * int(block_size)
                overflow_payload_max_mb_raw = os.environ.get(
                    "JACCPOT_LARGE_N_RADIX_OVERFLOW_PAYLOAD_MAX_MB",
                    "1024",
                )
                try:
                    overflow_payload_max_mb = max(
                        0.0,
                        float(overflow_payload_max_mb_raw),
                    )
                except Exception:
                    overflow_payload_max_mb = 1024.0
                est_overflow_payload_bytes = float(
                    num_target_leaves
                    * max(1, overflow_source_slots)
                    * max(1, source_leaf_size)
                    * (jnp.dtype(INDEX_DTYPE).itemsize + jnp.dtype(bool).itemsize)
                )
                est_overflow_payload_mb = est_overflow_payload_bytes / (1024.0 * 1024.0)
                if overflow_source_slots > 0 and (
                    est_overflow_payload_mb <= overflow_payload_max_mb
                ):
                    overflow_block_offsets = jnp.arange(
                        aligned_overflow_blocks,
                        dtype=INDEX_DTYPE,
                    )
                    overflow_block_idx = (
                        target_block_offsets[:-1, None]
                        + overflow_block_offsets[None, :]
                    )
                    overflow_block_valid = (
                        overflow_block_offsets[None, :] < overflow_counts[:, None]
                    )
                    safe_overflow_block_idx = jnp.where(
                        overflow_block_valid,
                        overflow_block_idx,
                        0,
                    )
                    overflow_source_leaf_ids_padded = jnp.where(
                        overflow_block_valid[:, :, None],
                        target_block_source_leaf_ids[safe_overflow_block_idx],
                        0,
                    )
                    overflow_source_leaf_valid_padded = (
                        target_block_valid_mask[safe_overflow_block_idx]
                        & overflow_block_valid[:, :, None]
                    )
                    overflow_source_leaf_ids_flat = (
                        overflow_source_leaf_ids_padded.reshape(
                            (num_target_leaves, overflow_source_slots)
                        )
                    )
                    overflow_source_leaf_valid_flat = (
                        overflow_source_leaf_valid_padded.reshape(
                            (num_target_leaves, overflow_source_slots)
                        )
                    )
                    safe_overflow_source_leaf_ids = jnp.where(
                        overflow_source_leaf_valid_flat,
                        overflow_source_leaf_ids_flat,
                        0,
                    )
                    overflow_source_particle_ids = target_particle_ids[
                        safe_overflow_source_leaf_ids
                    ]
                    overflow_source_particle_mask = (
                        target_particle_mask[safe_overflow_source_leaf_ids]
                        & overflow_source_leaf_valid_flat[:, :, None]
                    )
                    radix_overflow_payload = RadixFastNearfieldPayload(
                        target_leaf_ids=target_leaf_ids,
                        target_particle_ids=target_particle_ids,
                        target_particle_mask=target_particle_mask,
                        source_leaf_ids=overflow_source_leaf_ids_padded,
                        source_leaf_valid_mask=overflow_source_leaf_valid_padded,
                        source_particle_ids=overflow_source_particle_ids,
                        source_particle_mask=overflow_source_particle_mask,
                        batch_tile_t=int(batch_tile_t),
                        batch_tile_s=int(source_slot_tile),
                        source_slot_scan_unroll=int(source_slot_scan_unroll),
                        target_batch_scan_unroll=int(target_batch_scan_unroll),
                        fallback_block_tile_size=int(fallback_block_tile_size),
                        fallback_tile_scan_unroll=int(source_slot_scan_unroll),
                        fallback_batch_scan_unroll=int(target_batch_scan_unroll),
                    )
    return radix_fast_payload, radix_overflow_payload


def _apply_speed_prepared_target_block_layout(
    *,
    execution_config: LargeNExecutionConfig,
    fused_device_mode: bool,
    static_target_blocks_used: bool,
    num_leaves: int,
    block_size: int,
    nearfield_target_block_tile_size: int,
    target_leaf_block_counts: Optional[Array],
    target_block_leaf_ids: Array,
    target_block_source_leaf_ids: Array,
    target_block_valid_mask: Array,
    target_block_offsets: Array,
    target_block_source_leaf_ids_padded: Optional[Array],
    target_block_valid_mask_padded: Optional[Array],
) -> tuple[
    Array,
    Array,
    Array,
    Array,
    Optional[Array],
    Optional[Array],
]:
    """Apply the speed-prepared target-block layout, or pass the inputs through.

    Extracted verbatim from :func:`prepare_large_n_state` (audit item **F11**);
    the body, its guards and every value it computes are unchanged.

    All six returned arrays are **also parameters**, and that is not redundancy:
    each already holds a value before this block in the driver, and the block
    only conditionally reassigns them. Taking them in and handing them back is
    what makes the guarded path return the caller's own values rather than
    ``None`` -- returning ``None`` on the untaken path would silently drop a
    prepared layout, which is a wrong near field rather than a crash.

    Parameters
    ----------
    execution_config : LargeNExecutionConfig
        Resolved large-N execution configuration; ``speed_prepared_layout``
        gates the whole block.
    fused_device_mode : bool
        Whether the fused device lane is in force; the layout applies only when
        it is not.
    static_target_blocks_used : bool
        Whether the static target-block path already supplied the blocks.
    num_leaves : int
        Leaf count for the CSR offsets.
    block_size : int
        Target-owned block size.
    nearfield_target_block_tile_size : int
        Fallback block tile size.
    target_leaf_block_counts : Optional[Array]
        Per-leaf block counts, or ``None`` when the layout is not prepared.
    target_block_leaf_ids : Array
        Leaf id per target block, in and out.
    target_block_source_leaf_ids : Array
        Source-leaf ids per target block, in and out.
    target_block_valid_mask : Array
        Validity mask over those ids, in and out.
    target_block_offsets : Array
        CSR offsets over target blocks, in and out.
    target_block_source_leaf_ids_padded : Optional[Array]
        Padded source-leaf ids, in and out.
    target_block_valid_mask_padded : Optional[Array]
        Padded validity mask, in and out.

    Returns
    -------
    Array
        ``target_block_leaf_ids``, reassigned where the layout applied and
        passed through otherwise. The same holds for all five below.
    Array
        ``target_block_source_leaf_ids``.
    Array
        ``target_block_valid_mask``.
    Array
        ``target_block_offsets``.
    Optional[Array]
        ``target_block_source_leaf_ids_padded``.
    Optional[Array]
        ``target_block_valid_mask_padded``.

    Raises
    ------
    RuntimeError
        If the fused payload's static target-block cap is exceeded after
        auto-sizing -- carried over verbatim with the block.
    """
    if bool(execution_config.speed_prepared_layout) and (not bool(fused_device_mode)):
        if (
            not bool(static_target_blocks_used)
            and block_size > 0
            and int(target_block_source_leaf_ids.shape[0]) > 0
            and target_leaf_block_counts is not None
        ):
            fast_blocks_raw = os.environ.get(
                "JACCPOT_LARGE_N_SPEED_PREPARED_FAST_BLOCKS",
                "8",
            )
            try:
                fast_blocks = max(1, int(fast_blocks_raw))
            except Exception:
                fast_blocks = 8
            max_leaf_blocks = int(jnp.max(target_leaf_block_counts))
            logical_fast_blocks = min(fast_blocks, max_leaf_blocks)
            target_block_tile_size = int(nearfield_target_block_tile_size)
            speed_layout_max_mb_raw = os.environ.get(
                "JACCPOT_LARGE_N_SPEED_PREPARED_MAX_MB",
                "256",
            )
            try:
                speed_layout_max_mb = max(0.0, float(speed_layout_max_mb_raw))
            except Exception:
                speed_layout_max_mb = 256.0

            def _aligned_block_count(block_count: int) -> int:
                return (
                    (max(1, int(block_count)) + target_block_tile_size - 1)
                    // target_block_tile_size
                ) * target_block_tile_size

            def _layout_mb(block_count: int) -> float:
                return float(
                    num_leaves
                    * max(1, int(block_count))
                    * block_size
                    * (jnp.dtype(INDEX_DTYPE).itemsize + jnp.dtype(bool).itemsize)
                ) / (1024.0 * 1024.0)

            auto_full_blocks_raw = (
                str(
                    os.environ.get(
                        "JACCPOT_LARGE_N_SPEED_PREPARED_AUTO_FULL_BLOCKS",
                        "1",
                    )
                )
                .strip()
                .lower()
            )
            auto_full_blocks = auto_full_blocks_raw in {"1", "true", "yes", "on"}
            if bool(auto_full_blocks) and max_leaf_blocks > logical_fast_blocks:
                candidate_aligned_blocks = _aligned_block_count(max_leaf_blocks)
                if _layout_mb(candidate_aligned_blocks) <= speed_layout_max_mb:
                    logical_fast_blocks = int(max_leaf_blocks)

            aligned_fast_blocks = _aligned_block_count(logical_fast_blocks)
            est_layout_bytes = float(
                num_leaves
                * max(1, aligned_fast_blocks)
                * block_size
                * (jnp.dtype(INDEX_DTYPE).itemsize + jnp.dtype(bool).itemsize)
            )
            est_layout_mb = est_layout_bytes / (1024.0 * 1024.0)
            if logical_fast_blocks > 0 and est_layout_mb <= speed_layout_max_mb:
                block_idx_offsets = jnp.arange(aligned_fast_blocks, dtype=INDEX_DTYPE)
                block_idx = target_block_offsets[:-1, None] + block_idx_offsets[None, :]
                block_valid = (
                    block_idx_offsets[None, :] < int(logical_fast_blocks)
                ) & (block_idx_offsets[None, :] < target_leaf_block_counts[:, None])
                safe_block_idx = jnp.where(block_valid, block_idx, 0)
                target_block_source_leaf_ids_padded = jnp.where(
                    block_valid[:, :, None],
                    target_block_source_leaf_ids[safe_block_idx],
                    0,
                )
                target_block_valid_mask_padded = (
                    target_block_valid_mask[safe_block_idx] & block_valid[:, :, None]
                )
                if not bool(fused_device_mode):
                    # Compact overflow blocks so fallback target-block kernels only
                    # process high-degree tail work instead of all blocks.
                    offsets_np = np.asarray(target_block_offsets, dtype=np.int64)
                    source_np = np.asarray(target_block_source_leaf_ids)
                    valid_np = np.asarray(target_block_valid_mask)
                    block_leaf_ids_np = np.asarray(
                        target_block_leaf_ids, dtype=np.int64
                    )
                    counts_np = np.diff(offsets_np)
                    fast_counts_np = np.minimum(
                        counts_np, np.int64(logical_fast_blocks)
                    )
                    overflow_counts_np = counts_np - fast_counts_np
                    overflow_offsets_np = np.zeros((num_leaves + 1,), dtype=np.int64)
                    overflow_offsets_np[1:] = np.cumsum(
                        overflow_counts_np, dtype=np.int64
                    )
                    overflow_total = int(overflow_offsets_np[-1])
                    if overflow_total > 0:
                        block_ids_np = np.arange(
                            block_leaf_ids_np.shape[0], dtype=np.int64
                        )
                        block_local_idx_np = (
                            block_ids_np - offsets_np[block_leaf_ids_np]
                        )
                        keep_np = (
                            block_local_idx_np >= fast_counts_np[block_leaf_ids_np]
                        )
                        overflow_source_np = source_np[keep_np]
                        overflow_valid_np = valid_np[keep_np]
                        overflow_leaf_ids_np = block_leaf_ids_np[keep_np]
                        if int(overflow_source_np.shape[0]) != int(overflow_total):
                            raise RuntimeError(
                                "overflow compaction mismatch: "
                                f"expected={overflow_total}, got={overflow_source_np.shape[0]}"
                            )
                    else:
                        overflow_source_np = np.zeros(
                            (0, block_size),
                            dtype=source_np.dtype,
                        )
                        overflow_valid_np = np.zeros(
                            (0, block_size),
                            dtype=valid_np.dtype,
                        )
                        overflow_leaf_ids_np = np.zeros((0,), dtype=np.int64)
                    if overflow_total > 0:
                        target_block_source_leaf_ids = jnp.asarray(
                            overflow_source_np,
                            dtype=INDEX_DTYPE,
                        )
                        target_block_valid_mask = jnp.asarray(
                            overflow_valid_np, dtype=bool
                        )
                        target_block_leaf_ids = jnp.asarray(
                            overflow_leaf_ids_np,
                            dtype=INDEX_DTYPE,
                        )
                        target_block_offsets = jnp.asarray(
                            overflow_offsets_np,
                            dtype=INDEX_DTYPE,
                        )
                    else:
                        target_block_source_leaf_ids = jnp.zeros(
                            (0, block_size),
                            dtype=INDEX_DTYPE,
                        )
                        target_block_valid_mask = jnp.zeros((0, block_size), dtype=bool)
                        target_block_leaf_ids = jnp.zeros((0,), dtype=INDEX_DTYPE)
                        target_block_offsets = jnp.zeros(
                            (num_leaves + 1,), dtype=INDEX_DTYPE
                        )
                    target_leaf_block_counts = (
                        target_block_offsets[1:] - target_block_offsets[:-1]
                    )
    return (
        target_block_leaf_ids,
        target_block_source_leaf_ids,
        target_block_valid_mask,
        target_block_offsets,
        target_block_source_leaf_ids_padded,
        target_block_valid_mask_padded,
    )


def _size_fused_static_overflow_profile(
    *,
    fmm: "FMMEngine",
    fused_device_mode: bool,
    overflow_active_blocks: int,
    overflow_profile_fixed_cap: int,
    block_size: int,
    target_block_leaf_ids: Array,
    target_block_source_leaf_ids: Array,
    target_block_valid_mask: Array,
) -> tuple[int, Array, Array, Array, int]:
    """Size the fused static overflow profile and pad the target blocks to it.

    Extracted verbatim from :func:`prepare_large_n_state` (audit item **F11**).
    Sizing is static: a named fixed cap, else (fused) the first build's block
    count, kept on the engine, or (not fused) this build's own count. The
    adaptive ladder that grew the cap with headroom went with adaptive sizing in
    the 2026-10 cleanup (X4); static sizing had been the default throughout.

    Parameters
    ----------
    fmm : FMMEngine
        Engine whose ``_large_n_overflow_profile_cap`` carries the fused lane's
        capacity between builds.
    fused_device_mode : bool
        Whether the fused device lane is in force.
    overflow_active_blocks : int
        Active overflow blocks this build needs.
    overflow_profile_fixed_cap : int
        Configured fixed cap, or non-positive to derive one.
    block_size : int
        Target-owned block size, in and out.
    target_block_leaf_ids : Array
        Leaf id per target block, in and out -- padded to the chosen capacity.
    target_block_source_leaf_ids : Array
        Source-leaf ids per target block, in and out.
    target_block_valid_mask : Array
        Validity mask over those ids, in and out.

    Returns
    -------
    int
        ``block_size``, passed through or reassigned.
    Array
        ``target_block_leaf_ids``, padded where the profile required it.
    Array
        ``target_block_source_leaf_ids``.
    Array
        ``target_block_valid_mask``.
    int
        ``overflow_profile_capacity`` -- the sized capacity. Both branches of
        the guard assign it, which is why it needs no prior value.

    Raises
    ------
    RuntimeError
        If the active block count exceeds the fixed overflow profile cap --
        carried over verbatim with the block.
    """
    if bool(fused_device_mode):
        overflow_profile_capacity = int(overflow_profile_fixed_cap)
        if overflow_profile_capacity <= 0:
            overflow_profile_capacity = int(
                getattr(fmm, "_large_n_overflow_profile_cap", 0)
            )
            if overflow_profile_capacity <= 0:
                overflow_profile_capacity = int(overflow_active_blocks)
            setattr(
                fmm, "_large_n_overflow_profile_cap", int(overflow_profile_capacity)
            )
        if overflow_active_blocks > overflow_profile_capacity:
            raise RuntimeError(
                "static runtime sizing overflow cap exceeded: "
                f"active_blocks={overflow_active_blocks} cap={overflow_profile_capacity}. "
                "Increase JACCPOT_LARGE_N_OVERFLOW_PROFILE_FIXED_CAP."
            )
        if overflow_active_blocks < overflow_profile_capacity:
            pad_rows = int(overflow_profile_capacity - overflow_active_blocks)
            block_size = int(target_block_source_leaf_ids.shape[1])
            target_block_leaf_ids = jnp.concatenate(
                [
                    target_block_leaf_ids,
                    jnp.zeros((pad_rows,), dtype=INDEX_DTYPE),
                ],
                axis=0,
            )
            target_block_source_leaf_ids = jnp.concatenate(
                [
                    target_block_source_leaf_ids,
                    jnp.zeros((pad_rows, block_size), dtype=INDEX_DTYPE),
                ],
                axis=0,
            )
            target_block_valid_mask = jnp.concatenate(
                [
                    target_block_valid_mask,
                    jnp.zeros((pad_rows, block_size), dtype=bool),
                ],
                axis=0,
            )
    else:
        overflow_profile_capacity = int(overflow_profile_fixed_cap)
        if (
            overflow_profile_capacity > 0
            and overflow_active_blocks > overflow_profile_capacity
        ):
            raise RuntimeError(
                "static runtime sizing overflow cap exceeded: "
                f"active_blocks={overflow_active_blocks} cap={overflow_profile_capacity}. "
                "Increase JACCPOT_LARGE_N_OVERFLOW_PROFILE_FIXED_CAP."
            )
        if overflow_profile_capacity <= 0:
            overflow_profile_capacity = int(overflow_active_blocks)
        elif overflow_active_blocks < overflow_profile_capacity:
            pad_rows = int(overflow_profile_capacity - overflow_active_blocks)
            block_size = int(target_block_source_leaf_ids.shape[1])
            target_block_leaf_ids = jnp.concatenate(
                [
                    target_block_leaf_ids,
                    jnp.zeros((pad_rows,), dtype=INDEX_DTYPE),
                ],
                axis=0,
            )
            target_block_source_leaf_ids = jnp.concatenate(
                [
                    target_block_source_leaf_ids,
                    jnp.zeros((pad_rows, block_size), dtype=INDEX_DTYPE),
                ],
                axis=0,
            )
            target_block_valid_mask = jnp.concatenate(
                [
                    target_block_valid_mask,
                    jnp.zeros((pad_rows, block_size), dtype=bool),
                ],
                axis=0,
            )
    return (
        block_size,
        target_block_leaf_ids,
        target_block_source_leaf_ids,
        target_block_valid_mask,
        overflow_profile_capacity,
    )


def _trim_radix_fast_lane_neighbor_list(
    *,
    execution_config: LargeNExecutionConfig,
    fmm: "FMMEngine",
    fused_device_mode: bool,
    neighbor_payload: Any,
    state_neighbor_list: Any,
    precomputed_target_leaf_ids: Optional[Array],
    precomputed_source_leaf_ids: Optional[Array],
    precomputed_valid_pairs: Optional[Array],
    neighbor_profile_fixed_cap: int,
) -> tuple[Any, Optional[Array], Optional[Array], Optional[Array]]:
    """Trim the neighbour list for the radix fast lane, or take the other branch.

    Extracted verbatim from :func:`prepare_large_n_state` (audit item **F11**).

    The guard is an ``if``/``else`` and **both** branches assign the three
    ``state_*`` outputs, which is why they need no prior value and why the
    extraction covers the whole statement rather than the ``if`` body -- moving
    one branch and leaving the other would bind them on one path only.

    Sizing is static (the adaptive ladder went with adaptive sizing in the
    2026-10 cleanup, X4): a named fixed cap, else the widest list seen so far
    (fused) or this build's own width.

    Parameters
    ----------
    execution_config : LargeNExecutionConfig
        Resolved large-N execution configuration; ``radix_fast_lane`` selects
        the trimming branch.
    fmm : FMMEngine
        Engine carrying the bootstrapped neighbour profile capacity between
        builds.
    fused_device_mode : bool
        Whether the fused device lane is in force.
    neighbor_payload : Any
        Neighbour list built by the dual/downward stage.
    state_neighbor_list : Any
        The list as it stands before trimming, in and out.
    precomputed_target_leaf_ids : Optional[Array]
        Precomputed target-leaf ids, when the near-field precompute supplied
        them.
    precomputed_source_leaf_ids : Optional[Array]
        Precomputed source-leaf ids.
    precomputed_valid_pairs : Optional[Array]
        Precomputed validity mask over those pairs.
    neighbor_profile_fixed_cap : int
        Configured fixed neighbour-edge cap, or non-positive to derive one.

    Returns
    -------
    Any
        ``state_neighbor_list``, trimmed on the fast-lane branch and passed
        through otherwise.
    Optional[Array]
        ``state_target_leaf_ids``.
    Optional[Array]
        ``state_source_leaf_ids``.
    Optional[Array]
        ``state_valid_pairs``.

    Raises
    ------
    RuntimeError
        If the active neighbour-edge count exceeds the fixed profile cap --
        carried over verbatim with the block.
    """
    if bool(execution_config.radix_fast_lane):
        # Memory trim for radix fast lane:
        # neighbor_leaf_positions duplicates information recoverable from
        # offsets+neighbors and is not needed by the fast-lane accel path.
        # Keep it out of prepared state to reduce resident memory.
        state_neighbor_list = neighbor_payload._replace(neighbor_leaf_positions=None)
        # The radix fast-lane evaluator does not require generic edge-list
        # precompute vectors. Keeping them optional/empty avoids carrying
        # topology-varying edge payloads that can trigger extra recompiles.
        state_target_leaf_ids = None
        state_source_leaf_ids = None
        state_valid_pairs = None
        neighbor_edges = jnp.asarray(state_neighbor_list.neighbors, dtype=INDEX_DTYPE)
        neighbor_active_edges = int(neighbor_edges.shape[0])
        neighbor_profile_capacity = int(neighbor_profile_fixed_cap)
        if neighbor_profile_capacity <= 0:
            if bool(fused_device_mode):
                # Unnamed cap: the width follows the neighbour list, which the
                # flat walk sizes from its count and never shrinks. Pinning it
                # to the FIRST prepare's width made any later, wider list (a
                # rollout's segment retry, a denser state) fail here instead of
                # recompiling once.
                stored = int(getattr(fmm, "_large_n_neighbor_edges_profile_cap", 0))
                neighbor_profile_capacity = max(stored, int(neighbor_active_edges))
                if 0 < stored < neighbor_profile_capacity:
                    setattr(
                        fmm,
                        "_large_n_neighbor_edges_profile_reprofiles",
                        int(
                            getattr(
                                fmm, "_large_n_neighbor_edges_profile_reprofiles", 0
                            )
                        )
                        + 1,
                    )
                setattr(
                    fmm,
                    "_large_n_neighbor_edges_profile_cap",
                    int(neighbor_profile_capacity),
                )
            else:
                neighbor_profile_capacity = int(neighbor_active_edges)

        if (
            neighbor_profile_capacity > 0
            and neighbor_active_edges > neighbor_profile_capacity
        ):
            raise RuntimeError(
                "static runtime sizing neighbor-edge cap exceeded: "
                f"active_edges={neighbor_active_edges} cap={neighbor_profile_capacity}. "
                "Increase JACCPOT_LARGE_N_NEIGHBOR_EDGE_PROFILE_FIXED_CAP."
            )

        if (
            neighbor_profile_capacity > 0
            and neighbor_active_edges < neighbor_profile_capacity
        ):
            pad_edges = int(neighbor_profile_capacity - neighbor_active_edges)
            neighbor_edges = jnp.concatenate(
                [
                    neighbor_edges,
                    jnp.zeros((pad_edges,), dtype=INDEX_DTYPE),
                ],
                axis=0,
            )
            state_neighbor_list = state_neighbor_list._replace(neighbors=neighbor_edges)
    else:
        state_target_leaf_ids = precomputed_target_leaf_ids
        state_source_leaf_ids = precomputed_source_leaf_ids
        state_valid_pairs = precomputed_valid_pairs
    return (
        state_neighbor_list,
        state_target_leaf_ids,
        state_source_leaf_ids,
        state_valid_pairs,
    )


def _build_tree_and_dual_downward_artifacts(
    *,
    fmm: "FMMEngine",
    request: LargeNPrepareRequest,
    positions_arr: Array,
    masses_arr: Array,
    tree_artifacts: Optional[Any],
    dual_downward_artifacts: Optional[Any],
    built_tree_artifacts: Optional[Any],
    built_dual_downward_artifacts: Optional[Any],
    supplied_force_scale: Optional[Array],
    criterion_active: bool,
    disable_fused_tree_dual_prepare: bool,
    refresh_timing_active: bool,
    now: Callable[[], float],
    fused_seed: bool = False,
) -> tuple[Optional[Any], Optional[Any], float]:
    """Build the tree/upward and dual/downward artifacts, fused or staged.

    Extracted verbatim from :func:`prepare_large_n_state` (audit item **F11**);
    the body, both branches of its guard and every value it computes are
    unchanged, including the fused-prepare ``RuntimeError``.

    This block was the one the four earlier seams left alone: it read **26**
    driver locals, which is the width at which extraction stops paying for
    itself. Fifteen of those are fields of :class:`LargeNPrepareRequest`, so
    once the request bundle existed the interface fell to twelve and the seam
    became worth taking. The bundle is what made this extraction possible, not
    merely tidier.

    ``now`` is passed in because the driver's ``_now`` is a closure over
    ``refresh_timing_active``; handing it across keeps the timing behaviour
    identical rather than re-deriving it here.

    Parameters
    ----------
    fmm : FMMEngine
        Engine supplying the prepare and traversal methods.
    request : LargeNPrepareRequest
        The resolved build request; supplies bounds, leaf size, order, the MAC
        parameters, the runtime overrides and the retry sink.
    positions_arr : Array
        Particle positions.
    masses_arr : Array
        Particle masses.
    tree_artifacts : Optional[Any]
        Caller-injected tree artifacts, in and out -- ``None`` means build them.
    dual_downward_artifacts : Optional[Any]
        Caller-injected dual/downward artifacts, in and out.
    built_tree_artifacts : Optional[Any]
        Artifacts already built earlier in this call, if any.
    built_dual_downward_artifacts : Optional[Any]
        Dual/downward artifacts already built earlier in this call, if any.
    supplied_force_scale : Optional[Array]
        Externally injected force scale, threaded through to the build.
    criterion_active : bool
        Whether a force-scale criterion is active; it forces the staged path.
    disable_fused_tree_dual_prepare : bool
        Environment switch turning the fused tree/dual prepare off.
    refresh_timing_active : bool
        Whether refresh timing is being accumulated.
    now : Callable[[], float]
        The driver's clock, returning ``0.0`` when timing is inactive.
    fused_seed : bool
        A fused device-mode prepare (the strict runner's): the Dehnen criterion's
        force scale is seeded from the fused lane's own kernels
        (``_fused_force_scale_seed``) rather than the general prepass.

    Returns
    -------
    Optional[Any]
        ``tree_artifacts``, built here or passed through.
    Optional[Any]
        ``dual_downward_artifacts``, built here or passed through.
    float
        ``stage_t0``, the stage start stamp the driver continues timing from.

    Raises
    ------
    RuntimeError
        If the fused tree/dual prepare fails in a way the staged path cannot
        recover -- carried over verbatim with the block.
    """
    _now = now
    bounds = request.bounds
    leaf_size = request.leaf_size
    max_order = request.max_order
    theta_val = request.theta_val
    mac_type_val = request.mac_type_val
    refine_local_val = request.refine_local_val
    max_refine_levels_val = request.max_refine_levels_val
    aspect_threshold_val = request.aspect_threshold_val
    jit_tree_override = request.jit_tree_override
    allow_stateful_cache = request.allow_stateful_cache
    runtime_traversal_config = request.runtime_traversal_config
    runtime_m2l_chunk_size = request.runtime_m2l_chunk_size
    runtime_l2l_chunk_size = request.runtime_l2l_chunk_size
    upward_center_mode = request.upward_center_mode
    record_retry = request.record_retry
    if (
        not bool(disable_fused_tree_dual_prepare)
        and not criterion_active
        and tree_artifacts is None
        and dual_downward_artifacts is None
    ):
        stage_t0 = _now()
        tree_artifacts, dual_downward_artifacts = (
            fmm._prepare_state_tree_upward_and_dual_downward(
                positions_arr=positions_arr,
                masses_arr=masses_arr,
                bounds=bounds,
                leaf_size=int(leaf_size),
                max_order=int(max_order),
                refine_local_val=refine_local_val,
                max_refine_levels_val=max_refine_levels_val,
                aspect_threshold_val=aspect_threshold_val,
                jit_tree_override=jit_tree_override,
                upward_center_mode=upward_center_mode,
                allow_stateful_cache=allow_stateful_cache,
                theta_val=theta_val,
                mac_type_val=mac_type_val,
                runtime_traversal_config=runtime_traversal_config,
                runtime_m2l_chunk_size=runtime_m2l_chunk_size,
                runtime_l2l_chunk_size=runtime_l2l_chunk_size,
                record_retry=record_retry,
            )
        )
        if refresh_timing_active:
            elapsed = float(_now() - stage_t0)
            setattr(
                fmm,
                "_refresh_timing_tree_upward_seconds",
                float(getattr(fmm, "_refresh_timing_tree_upward_seconds", 0.0))
                + elapsed,
            )
            setattr(
                fmm,
                "_refresh_timing_dual_downward_seconds",
                float(getattr(fmm, "_refresh_timing_dual_downward_seconds", 0.0)) + 0.0,
            )
    else:
        stage_t0 = _now()
        if tree_artifacts is None:
            tree_artifacts = fmm._prepare_state_tree_and_upward(
                positions_arr=positions_arr,
                masses_arr=masses_arr,
                bounds=bounds,
                leaf_size=int(leaf_size),
                max_order=int(max_order),
                refine_local_val=refine_local_val,
                max_refine_levels_val=max_refine_levels_val,
                aspect_threshold_val=aspect_threshold_val,
                jit_tree_override=jit_tree_override,
                upward_center_mode=upward_center_mode,
                allow_stateful_cache=allow_stateful_cache,
            )
        if refresh_timing_active and built_tree_artifacts:
            setattr(
                fmm,
                "_refresh_timing_tree_upward_seconds",
                float(getattr(fmm, "_refresh_timing_tree_upward_seconds", 0.0))
                + float(_now() - stage_t0),
            )

        stage_t0 = _now()
        force_scale_nodes = None
        if criterion_active and dual_downward_artifacts is None:
            force_scale_nodes = fmm._resolve_force_scale_nodes_for_prepare(
                tree_artifacts=tree_artifacts,
                supplied_force_scale=supplied_force_scale,
                fused_seed=bool(fused_seed),
                positions_arr=positions_arr,
                masses_arr=masses_arr,
                bounds=bounds,
                leaf_size=int(leaf_size),
                max_order=int(max_order),
                jit_tree=jit_tree_override,
                upward_center_mode=upward_center_mode,
                runtime_traversal_config=runtime_traversal_config,
                runtime_m2l_chunk_size=runtime_m2l_chunk_size,
                runtime_l2l_chunk_size=runtime_l2l_chunk_size,
                record_retry=record_retry,
                refine_local_val=refine_local_val,
                max_refine_levels_val=max_refine_levels_val,
                aspect_threshold_val=aspect_threshold_val,
            )
            if force_scale_nodes is None:
                # Unreachable via the public surface, but the consequence of it
                # ever becoming reachable is a silent unit force scale, so refuse.
                raise RuntimeError(
                    "the large-N lane was asked to run the Dehnen paper MAC but "
                    "no per-node force scale could be resolved; the traversal "
                    "would silently fall back to a unit scale, i.e. a threshold "
                    "of eps*1 rather than eps*min_b|a_b|"
                )
        if dual_downward_artifacts is None:
            dual_downward_artifacts = fmm._prepare_state_dual_and_downward(
                tree_artifacts=tree_artifacts,
                force_scale_nodes=force_scale_nodes,
                upward_center_mode=upward_center_mode,
                theta_val=theta_val,
                mac_type_val=mac_type_val,
                dehnen_radius_scale=fmm.dehnen_radius_scale,
                runtime_traversal_config=runtime_traversal_config,
                runtime_m2l_chunk_size=runtime_m2l_chunk_size,
                runtime_l2l_chunk_size=runtime_l2l_chunk_size,
                record_retry=record_retry,
                refine_local_val=refine_local_val,
                max_refine_levels_val=max_refine_levels_val,
                aspect_threshold_val=aspect_threshold_val,
                allow_stateful_cache=allow_stateful_cache,
            )
        if refresh_timing_active and built_dual_downward_artifacts:
            setattr(
                fmm,
                "_refresh_timing_dual_downward_seconds",
                float(getattr(fmm, "_refresh_timing_dual_downward_seconds", 0.0))
                + float(_now() - stage_t0),
            )
    return tree_artifacts, dual_downward_artifacts, stage_t0


#: the static target-block cap an eager prepare settled on, which the traced strict
#: refresh builds its fixed shape with
_STATIC_TARGET_BLOCKS_CAP_ATTR = "_large_n_fused_static_target_blocks_resolved_cap"
#: ``(num_leaves, block_size, cap)`` an eager prepare built the static target blocks
#: with; the traced strict refresh refuses to start without it
_STATIC_TARGET_BLOCKS_PREFLIGHT_ATTR = (
    "_large_n_fused_payload_static_target_block_preflight"
)


def _eager_static_target_block_cap(
    fmm: "FMMEngine",
    *,
    max_count: int,
    block_size: int,
    large_n_env_cfg: dict[str, Any],
) -> int:
    """The static target-block cap an EAGER prepare settles on, kept on ``fmm``.

    The densest leaf's directed near edges (``max_count``) in blocks of
    ``block_size``, with the configured headroom and caps ladder when the cap is
    ``auto`` or too small, never below the cap an earlier eager prepare kept (it
    grows monotonically), so the traced strict refresh reuses the identical fixed
    shape (zero recompile). Extracted from :func:`prepare_large_n_state` for the
    strict particle carry's caps-only prepare, which measures ``max_count``
    without building the neighbour CSR.

    Parameters
    ----------
    fmm : FMMEngine
        Engine whose ``_large_n_fused_static_target_blocks_resolved_cap`` is read
        and written.
    max_count : int
        The longest directed near-neighbour row.
    block_size : int
        Target-owned block size.
    large_n_env_cfg : dict[str, Any]
        ``_large_n_env_config_for_fmm(fmm)``.

    Returns
    -------
    int
        The cap, at least 1.
    """
    cached = int(getattr(fmm, _STATIC_TARGET_BLOCKS_CAP_ATTR, 0) or 0)
    max_per_leaf = int(large_n_env_cfg["static_target_blocks_max_per_leaf"])
    required = (
        (int(max_count) + int(block_size) - 1) // int(block_size)
        if int(block_size) > 0
        else 0
    )
    required = max(1, int(required))
    if bool(large_n_env_cfg.get("static_target_blocks_auto", False)) or (
        max_per_leaf < required
    ):
        target = max(
            1,
            int(
                np.ceil(
                    required
                    * float(large_n_env_cfg.get("static_target_blocks_headroom", 1.25))
                )
            ),
        )
        # the first rung of the ladder that fits, else the target itself
        candidate = next(
            (
                int(cap)
                for cap in large_n_env_cfg.get("static_target_blocks_cap_options", ())
                if int(cap) >= target
            ),
            target,
        )
    else:
        candidate = max_per_leaf
    cap = max(cached, int(candidate), 1)
    setattr(fmm, _STATIC_TARGET_BLOCKS_CAP_ATTR, int(cap))
    return int(cap)


def record_fused_nearfield_caps(
    fmm: "FMMEngine",
    *,
    num_particles: int,
    num_leaves: int,
    leaf_cap: int,
    max_leaf_neighbors: int,
) -> None:
    """What an eager fused prepare's near-field stage leaves on the engine.

    The strict particle carry's caps-only prepare builds no near-field payload,
    but the traced refresh is sized from what an eager one records: the static
    target-block cap (:func:`_eager_static_target_block_cap`, 1 on the CSR lane)
    and the preflight key the traced refresh refuses to start without. Recorded
    exactly as :func:`prepare_large_n_state` records them on a fused eager build
    (whose static blocks always fit: the cap is sized to the densest row). The
    neighbour-edge and overflow-profile caps it also keeps follow from shapes
    alone, and the traced refresh records the same.

    Parameters
    ----------
    fmm : FMMEngine
        The engine.
    num_particles : int
        ``N`` (the execution configuration is resolved for it).
    num_leaves : int
        Leaf rows of the neighbour CSR.
    leaf_cap : int
        The tree's leaf capacity (the leaf groups' width).
    max_leaf_neighbors : int
        The longest directed near-neighbour row the eager walk measured.
    """
    from jaccpot.nearfield._fast_lane import _nearfield_csr_lane_active

    execution_config = resolve_large_n_execution_config(
        fmm, num_particles=int(num_particles)
    )
    large_n_env_cfg = _large_n_env_config_for_fmm(fmm)
    block_size = int(execution_config.target_owned_block_size)
    cap = _eager_static_target_block_cap(
        fmm,
        max_count=int(max_leaf_neighbors),
        block_size=block_size,
        large_n_env_cfg=large_n_env_cfg,
    )
    if _nearfield_csr_lane_active(bool(getattr(fmm, "use_pallas", False))):
        cap = 1
        setattr(fmm, _STATIC_TARGET_BLOCKS_CAP_ATTR, 1)
    fused_payload_enabled = str(
        os.environ.get("JACCPOT_LARGE_N_RADIX_FAST_PAYLOAD_IN_FUSED", "1")
    ).strip().lower() in {"1", "true", "yes", "on"}
    leaf_groups = (
        bool(execution_config.retain_leaf_groups)
        and int(num_leaves) > 0
        and int(leaf_cap) > 0
    )
    if (
        fused_payload_enabled
        and bool(large_n_env_cfg["static_target_blocks_enabled"])
        and bool(execution_config.speed_prepared_layout)
        and block_size > 0
        and leaf_groups
    ):
        setattr(
            fmm,
            _STATIC_TARGET_BLOCKS_PREFLIGHT_ATTR,
            (int(num_leaves), int(block_size), int(cap)),
        )


@jax.named_scope("fmm_large_n_state")
def prepare_large_n_state(
    fmm: "FMMEngine",
    *,
    request: LargeNPrepareRequest,
    positions_arr: Array,
    masses_arr: Array,
    input_dtype: jnp.dtype,
    tree_artifacts: Optional[Any] = None,
    dual_downward_artifacts: Optional[Any] = None,
    supplied_force_scale: Optional[Array] = None,
    fused_device_mode: bool = False,
    execution_config_override: Optional[Any] = None,
    large_n_env_cfg_override: Optional[dict[str, Any]] = None,
    return_compiled_state: bool = False,
) -> Union[LargeNPreparedState, LargeNCompiledState]:
    """Prepare the slim large-N state using the dedicated narrow path.
    "Narrow" is the point: this path materialises only the artifacts the fast
    lane reads, which is what keeps peak memory tractable at galaxy scale. The
    twenty-seven parameters are the already-resolved runtime configuration --
    the caller (``PrepareMixin``) owns resolution, and nothing is re-resolved
    here.

    Parameters
    ----------
    fmm : FMMEngine
        The engine, typed loosely to avoid the ARCHITECTURE section 8 import
        cycle.
    request : LargeNPrepareRequest
        The resolved build request -- bounds, leaf size, order, MAC parameters,
        runtime overrides and the retry sink. These were sixteen keyword
        arguments until audit item F11; both call sites passed the same sixteen
        names in the same order, so they were already a bundle and the signature
        did not say so. Unpacked into locals immediately below, which is what
        keeps the body unchanged.
    positions_arr : Array
        Particle positions in the caller's order.
    masses_arr : Array
        Particle masses, same order.
    input_dtype : jnp.dtype
        Dtype the caller supplied, recorded so outputs can be cast back.
    tree_artifacts : Optional[Any]
        Reuse an already-built tree instead of building one.
    dual_downward_artifacts : Optional[Any]
        Reuse an already-built downward plan.
    supplied_force_scale : Optional[Array]
        Per-node force scale for the Dehnen paper MAC. Required by that MAC --
        see ``Raises``.
    fused_device_mode : bool
        Run the fused device-resident refresh rather than the eager path.
    execution_config_override : Optional[Any]
        Pre-resolved large-N execution policy.
    large_n_env_cfg_override : Optional[dict[str, Any]]
        Pre-read environment configuration, for tests.
    return_compiled_state : bool
        Return a ``LargeNCompiledState`` rather than a ``LargeNPreparedState``.

    Returns
    -------
    Union[LargeNPreparedState, LargeNCompiledState]
        The prepared state, compiled variant when ``return_compiled_state``.

    Raises
    ------
    RuntimeError
        If the Dehnen paper MAC is requested with no resolvable per-node force
        scale -- the traversal would silently fall back to a unit scale, i.e. a
        different acceptance threshold -- or if a fused-payload static cap was
        not preflighted or is exceeded, or a compaction invariant fails.
    """
    # Unpacked into the names the body already uses, so this change is a
    # signature change only -- the 880 lines below are untouched.
    bounds = request.bounds
    leaf_size = request.leaf_size
    theta_val = request.theta_val
    mac_type_val = request.mac_type_val
    refine_local_val = request.refine_local_val
    max_refine_levels_val = request.max_refine_levels_val
    aspect_threshold_val = request.aspect_threshold_val
    jit_tree_override = request.jit_tree_override
    allow_stateful_cache = request.allow_stateful_cache
    runtime_traversal_config = request.runtime_traversal_config
    runtime_m2l_chunk_size = request.runtime_m2l_chunk_size
    runtime_l2l_chunk_size = request.runtime_l2l_chunk_size
    upward_center_mode = request.upward_center_mode
    record_retry = request.record_retry
    collected_retries = request.collected_retries

    # no host stage timers inside the fused lane (X6 removed the switch that
    # allowed them, JACCPOT_STATIC_STRICT_FUSED_DISABLE_HOT_TIMING=0)
    refresh_timing_active = bool(
        getattr(fmm, "_refresh_timing_active", False)
    ) and not bool(fused_device_mode)

    def _now() -> float:
        if not refresh_timing_active:
            return 0.0
        return float(time.perf_counter())

    def _elapsed(start: float) -> float:
        return float(_now() - start)

    disable_fused_tree_dual_prepare = str(
        os.environ.get("JACCPOT_LARGE_N_DISABLE_FUSED_TREE_DUAL_PREPARE", "0")
    ).strip().lower() in {"1", "true", "yes", "on"}

    built_tree_artifacts = tree_artifacts is None
    built_dual_downward_artifacts = dual_downward_artifacts is None

    # The Dehnen mass-dependent MAC needs its per-node force scale resolved
    # *between* the tree/upward build and the dual build: the criterion's
    # threshold is `eps * min_b |a_b|` (eq 16a) or `eps * min_b f_b` (eq 16b), and
    # `_prepare_state_dual_and_downward` builds the policy state from whatever
    # `force_scale_nodes` it is handed. Handing it None is not a no-op --
    # `build_adaptive_policy_state` substitutes `jnp.ones(...)`, so the traversal
    # would run a threshold of `eps * 1`: a different criterion, entirely
    # silently. The fused tree+dual helper leaves no seam for the prepass, so a
    # criterion run takes the unfused path.
    criterion_active = bool(
        getattr(fmm, "_uses_paper_style_force_scale", None)
    ) and bool(fmm._uses_paper_style_force_scale())

    (
        tree_artifacts,
        dual_downward_artifacts,
        stage_t0,
    ) = _build_tree_and_dual_downward_artifacts(
        fmm=fmm,
        request=request,
        positions_arr=positions_arr,
        masses_arr=masses_arr,
        tree_artifacts=tree_artifacts,
        dual_downward_artifacts=dual_downward_artifacts,
        built_tree_artifacts=built_tree_artifacts,
        built_dual_downward_artifacts=built_dual_downward_artifacts,
        supplied_force_scale=supplied_force_scale,
        criterion_active=criterion_active,
        disable_fused_tree_dual_prepare=disable_fused_tree_dual_prepare,
        refresh_timing_active=refresh_timing_active,
        now=_now,
        fused_seed=bool(fused_device_mode),
    )

    stage_t0 = _now()
    retry_events_tuple = tuple(collected_retries)
    if allow_stateful_cache:
        fmm._recent_retry_events = retry_events_tuple

    if execution_config_override is None:
        execution_config = resolve_large_n_execution_config(
            fmm,
            num_particles=int(positions_arr.shape[0]),
        )
    else:
        execution_config = execution_config_override

    if large_n_env_cfg_override is None:
        large_n_env_cfg = _large_n_env_config_for_fmm(fmm)
    else:
        large_n_env_cfg = large_n_env_cfg_override
    nearfield_delayed_scatter_chunks_per_superchunk = int(
        large_n_env_cfg["nearfield_delayed_scatter_chunks_per_superchunk"]
    )
    nearfield_chunk_scan_batch_size = int(
        large_n_env_cfg["nearfield_chunk_scan_batch_size"]
    )
    nearfield_chunk_scan_unroll = int(large_n_env_cfg["nearfield_chunk_scan_unroll"])
    nearfield_superchunk_scan_unroll = int(
        large_n_env_cfg["nearfield_superchunk_scan_unroll"]
    )
    nearfield_sorted_scatter_hint = bool(
        large_n_env_cfg["nearfield_sorted_scatter_hint"]
    )
    nearfield_grouped_sorted_scatter = bool(
        large_n_env_cfg["nearfield_grouped_sorted_scatter"]
    )
    nearfield_superchunk_target_reduce = bool(
        large_n_env_cfg["nearfield_superchunk_target_reduce"]
    )
    nearfield_disable_chunk_cond = bool(large_n_env_cfg["nearfield_disable_chunk_cond"])
    nearfield_target_leaf_batch_size = int(
        large_n_env_cfg["nearfield_target_leaf_batch_size"]
    )
    nearfield_target_block_tile_size = int(
        large_n_env_cfg["nearfield_target_block_tile_size"]
    )
    nearfield_target_block_tile_scan_unroll = int(
        large_n_env_cfg["nearfield_target_block_tile_scan_unroll"]
    )
    nearfield_target_block_batch_scan_unroll = int(
        large_n_env_cfg["nearfield_target_block_batch_scan_unroll"]
    )
    nearfield_target_block_overflow_fast_max_blocks = int(
        large_n_env_cfg["nearfield_target_block_overflow_fast_max_blocks"]
    )
    static_target_blocks_enabled = bool(large_n_env_cfg["static_target_blocks_enabled"])
    static_target_blocks_max_per_leaf = int(
        large_n_env_cfg["static_target_blocks_max_per_leaf"]
    )
    overflow_profile_fixed_cap = int(
        large_n_env_cfg.get("overflow_profile_fixed_cap", 0)
    )
    neighbor_profile_fixed_cap = int(
        large_n_env_cfg.get("neighbor_profile_fixed_cap", 0)
    )

    nearfield_total_t0 = stage_t0
    nearfield_stage_sum = 0.0

    def _record_nf(attr: str, start: float) -> None:
        nonlocal nearfield_stage_sum
        elapsed = float(_now() - start)
        nearfield_stage_sum += elapsed
        if refresh_timing_active:
            setattr(fmm, attr, float(getattr(fmm, attr, 0.0)) + elapsed)

    disable_specialized_large_n_nearfield = bool(
        large_n_env_cfg["disable_specialized_large_n_nearfield"]
    )
    substage_t0 = _now()
    if bool(execution_config.retain_leaf_groups):
        leaf_particle_indices, leaf_particle_mask = build_large_n_leaf_particle_groups(
            tree_artifacts.tree,
            dual_downward_artifacts.neighbor_list,
            max_leaf_size=int(tree_artifacts.leaf_cap),
        )
    else:
        leaf_particle_indices = jnp.zeros((0, 0), dtype=INDEX_DTYPE)
        leaf_particle_mask = jnp.zeros((0, 0), dtype=bool)
    _record_nf("_refresh_timing_nearfield_leaf_groups_seconds", substage_t0)

    substage_t0 = _now()
    skip_generic_nearfield_precompute = bool(fused_device_mode) and bool(
        execution_config.radix_fast_lane
    )
    if skip_generic_nearfield_precompute:
        precomputed_target_leaf_ids = None
        precomputed_source_leaf_ids = None
        precomputed_valid_pairs = None
        precomputed_chunk_sort_indices = None
        precomputed_chunk_group_ids = None
        precomputed_chunk_unique_indices = None
    else:
        nearfield_artifacts = build_large_n_nearfield_precompute(
            tree=tree_artifacts.tree,
            neighbor_list=dual_downward_artifacts.neighbor_list,
            leaf_particle_indices=leaf_particle_indices,
            leaf_particle_mask=leaf_particle_mask,
            execution_config=execution_config,
        )
        precomputed_target_leaf_ids = nearfield_artifacts.target_leaf_ids
        precomputed_source_leaf_ids = nearfield_artifacts.source_leaf_ids
        precomputed_valid_pairs = nearfield_artifacts.valid_pairs
        precomputed_chunk_sort_indices = nearfield_artifacts.chunk_sort_indices
        precomputed_chunk_group_ids = nearfield_artifacts.chunk_group_ids
        precomputed_chunk_unique_indices = nearfield_artifacts.chunk_unique_indices
    _record_nf("_refresh_timing_nearfield_precompute_seconds", substage_t0)

    substage_t0 = _now()
    neighbor_payload = dual_downward_artifacts.neighbor_list
    payload_block_leaf_ids = getattr(neighbor_payload, "target_block_leaf_ids", None)
    payload_block_source_leaf_ids = getattr(
        neighbor_payload, "target_block_source_leaf_ids", None
    )
    payload_block_valid_mask = getattr(
        neighbor_payload, "target_block_valid_mask", None
    )
    payload_block_offsets = getattr(neighbor_payload, "target_block_offsets", None)
    num_leaves = int(jnp.asarray(neighbor_payload.leaf_indices).shape[0])
    target_blocks_leaf_major = False
    block_size = int(execution_config.target_owned_block_size)
    payload_block_size = (
        block_size
        if bool(fused_device_mode) and bool(skip_generic_nearfield_precompute)
        else int(getattr(neighbor_payload, "target_block_size", 0))
    )
    target_block_source_leaf_ids_padded = None
    target_block_valid_mask_padded = None
    static_target_blocks_used = False
    # Declared here and asserted non-None after the branch chain below, rather
    # than left to the chain to bind. Every path does bind all four -- the last
    # `elif` is unconditional once `static_target_blocks_used` is False, and when
    # it is True the static branch above has already bound them -- but that is a
    # correlation between a flag and a binding, which no type checker can follow
    # (41 "possibly unbound" reports, all false; audit E.4 bucket D).
    #
    # `None`, not zero-sized sentinels, on purpose: a sentinel would turn a
    # broken invariant into a silently wrong force, which is the one failure mode
    # this library must not have. `None` keeps it loud.
    target_block_leaf_ids: Optional[Array] = None
    target_block_source_leaf_ids: Optional[Array] = None
    target_block_valid_mask: Optional[Array] = None
    target_block_offsets: Optional[Array] = None
    fused_payload_enabled = str(
        os.environ.get(
            "JACCPOT_LARGE_N_RADIX_FAST_PAYLOAD_IN_FUSED",
            "1",
        )
    ).strip().lower() in {"1", "true", "yes", "on"}
    allow_static_target_blocks_in_fused = (not bool(fused_device_mode)) or bool(
        fused_payload_enabled
    )
    traced_target_block_payload = _contains_jax_tracer(
        (
            getattr(neighbor_payload, "offsets", None),
            getattr(neighbor_payload, "neighbors", None),
            leaf_particle_indices,
        )
    )
    # Resolve the effective static-target-block cap. On an eager prepare we can
    # inspect the concrete neighbour degree and auto-size the cap to fit the
    # densest leaf (mirrors the neighbor/overflow cap profiling); the resolved
    # cap is cached on the fmm so the traced strict refresh reuses the identical
    # fixed shape (zero-recompile). Grows monotonically across eager refreshes.
    resolved_cap_attr = _STATIC_TARGET_BLOCKS_CAP_ATTR
    cached_static_cap = int(getattr(fmm, resolved_cap_attr, 0) or 0)
    from jaccpot.nearfield._fast_lane import _nearfield_csr_lane_active

    # The CSR near-field lane reads the neighbour CSR directly; the rectangle
    # becomes a one-block placeholder (selects the prepacked layout, never read).
    # Only when the near field is on Pallas: the pure-JAX route reads the rectangle.
    csr_lane = _nearfield_csr_lane_active(bool(getattr(fmm, "use_pallas", False)))
    if bool(traced_target_block_payload):
        effective_static_cap = (
            cached_static_cap
            if cached_static_cap > 0
            else int(static_target_blocks_max_per_leaf)
        )
    else:
        _sb_offsets = jnp.asarray(
            getattr(neighbor_payload, "offsets", jnp.zeros((1,), dtype=INDEX_DTYPE)),
            dtype=INDEX_DTYPE,
        )
        if int(_sb_offsets.shape[0]) >= 2:
            _sb_max_count = int(jnp.max(_sb_offsets[1:] - _sb_offsets[:-1]))
        else:
            _sb_max_count = 0
        effective_static_cap = _eager_static_target_block_cap(
            fmm,
            max_count=_sb_max_count,
            block_size=int(block_size),
            large_n_env_cfg=large_n_env_cfg,
        )
    if csr_lane:
        effective_static_cap = 1
        setattr(fmm, resolved_cap_attr, 1)

    preflight_key = (
        int(num_leaves),
        int(block_size),
        int(effective_static_cap),
    )
    preflight_attr = _STATIC_TARGET_BLOCKS_PREFLIGHT_ATTR
    preflight_ok = getattr(fmm, preflight_attr, None) == preflight_key
    if (
        bool(fused_device_mode)
        and bool(fused_payload_enabled)
        and bool(static_target_blocks_enabled)
        and bool(execution_config.speed_prepared_layout)
        and block_size > 0
        and int(leaf_particle_indices.size) > 0
        and bool(traced_target_block_payload)
        and not bool(preflight_ok)
    ):
        raise RuntimeError(
            "fused payload static target-block cap was not preflighted before "
            "entering traced strict refresh: "
            f"num_leaves={int(num_leaves)} block_size={int(block_size)} "
            f"max_blocks_per_leaf={int(effective_static_cap)}. "
            "Run an eager prepare/refresh with the same cap first."
        )
    if (
        bool(allow_static_target_blocks_in_fused)
        and bool(static_target_blocks_enabled)
        and bool(execution_config.speed_prepared_layout)
        and block_size > 0
        and int(leaf_particle_indices.size) > 0
    ):
        (
            static_source_leaf_ids_padded,
            static_valid_mask_padded,
            static_capacity_ok,
        ) = build_large_n_target_owned_blocks_static(
            tree=tree_artifacts.tree,
            neighbor_list=neighbor_payload,
            block_size=block_size,
            max_blocks_per_leaf=int(effective_static_cap),
            check_capacity=(not csr_lane)
            and not (
                bool(fused_device_mode)
                and bool(fused_payload_enabled)
                and bool(traced_target_block_payload)
                and bool(preflight_ok)
            ),
        )
        if (
            not csr_lane
            and bool(fused_device_mode)
            and bool(fused_payload_enabled)
            and not bool(traced_target_block_payload)
            and not bool(static_capacity_ok)
        ):
            raise RuntimeError(
                "fused payload static target-block cap exceeded after auto-size: "
                f"num_leaves={int(num_leaves)} block_size={int(block_size)} "
                f"max_blocks_per_leaf={int(effective_static_cap)}. This should not "
                "happen with auto-sizing; set "
                "JACCPOT_LARGE_N_STATIC_TARGET_BLOCKS_MAX_PER_LEAF=auto, raise the "
                "cap options ladder, or disable "
                "JACCPOT_LARGE_N_RADIX_FAST_PAYLOAD_IN_FUSED."
            )
        if (
            bool(fused_device_mode)
            and bool(fused_payload_enabled)
            and not bool(traced_target_block_payload)
            and bool(static_capacity_ok)
        ):
            setattr(fmm, preflight_attr, preflight_key)
        if bool(static_capacity_ok):
            target_block_source_leaf_ids_padded = static_source_leaf_ids_padded
            target_block_valid_mask_padded = static_valid_mask_padded
            target_block_source_leaf_ids = jnp.zeros((0, block_size), dtype=INDEX_DTYPE)
            target_block_valid_mask = jnp.zeros((0, block_size), dtype=bool)
            target_block_leaf_ids = jnp.zeros((0,), dtype=INDEX_DTYPE)
            target_block_offsets = jnp.zeros((num_leaves + 1,), dtype=INDEX_DTYPE)
            target_blocks_leaf_major = True
            static_target_blocks_used = True
    if (
        not bool(static_target_blocks_used)
        and int(execution_config.target_owned_block_size) > 0
        and payload_block_leaf_ids is not None
        and payload_block_source_leaf_ids is not None
        and payload_block_valid_mask is not None
        and payload_block_size == int(execution_config.target_owned_block_size)
    ):
        target_block_leaf_ids = jnp.asarray(payload_block_leaf_ids, dtype=INDEX_DTYPE)
        target_block_source_leaf_ids = jnp.asarray(
            payload_block_source_leaf_ids, dtype=INDEX_DTYPE
        )
        target_block_valid_mask = jnp.asarray(payload_block_valid_mask, dtype=bool)
        if payload_block_offsets is not None:
            payload_offsets = jnp.asarray(payload_block_offsets, dtype=INDEX_DTYPE)
            if payload_offsets.shape == (num_leaves + 1,):
                target_block_offsets = payload_offsets
                target_blocks_leaf_major = True
            else:
                if int(target_block_leaf_ids.shape[0]) > 0:
                    block_counts = jnp.bincount(
                        target_block_leaf_ids, length=num_leaves
                    )
                    target_block_offsets = jnp.concatenate(
                        [
                            jnp.zeros((1,), dtype=INDEX_DTYPE),
                            jnp.cumsum(block_counts, dtype=INDEX_DTYPE),
                        ]
                    )
                else:
                    target_block_offsets = jnp.zeros(
                        (num_leaves + 1,), dtype=INDEX_DTYPE
                    )
        else:
            if int(target_block_leaf_ids.shape[0]) > 0:
                block_counts = jnp.bincount(target_block_leaf_ids, length=num_leaves)
                target_block_offsets = jnp.concatenate(
                    [
                        jnp.zeros((1,), dtype=INDEX_DTYPE),
                        jnp.cumsum(block_counts, dtype=INDEX_DTYPE),
                    ]
                )
            else:
                target_block_offsets = jnp.zeros((num_leaves + 1,), dtype=INDEX_DTYPE)
    elif (not bool(static_target_blocks_used)) and (not bool(fused_device_mode)):
        (
            target_block_leaf_ids,
            target_block_source_leaf_ids,
            target_block_valid_mask,
            target_block_offsets,
        ) = build_large_n_target_owned_blocks(
            tree=tree_artifacts.tree,
            neighbor_list=neighbor_payload,
            block_size=int(execution_config.target_owned_block_size),
        )
        target_blocks_leaf_major = True
    elif not bool(static_target_blocks_used):
        # Fused mode fallback: avoid tracer-unsafe dynamic target-block build.
        target_block_leaf_ids = jnp.zeros((0,), dtype=INDEX_DTYPE)
        target_block_source_leaf_ids = jnp.zeros((0, block_size), dtype=INDEX_DTYPE)
        target_block_valid_mask = jnp.zeros((0, block_size), dtype=bool)
        target_block_offsets = jnp.zeros((num_leaves + 1,), dtype=INDEX_DTYPE)
        target_blocks_leaf_major = True
    if (
        target_block_leaf_ids is None
        or target_block_source_leaf_ids is None
        or target_block_valid_mask is None
        or target_block_offsets is None
    ):  # pragma: no cover - unreachable, see the declarations above
        raise RuntimeError(
            "large-N target-block arrays were not bound: the branch chain above "
            "must bind all four on every path. This is an internal invariant, "
            "not a configuration error."
        )
    _record_nf("_refresh_timing_nearfield_target_blocks_seconds", substage_t0)

    substage_t0 = _now()
    if int(target_block_leaf_ids.shape[0]) > 0 and not bool(target_blocks_leaf_major):
        # Normalize to stable leaf-major ordering once at prepare time so the
        # runtime TONB kernel can reduce contiguous target runs without
        # per-batch sort overhead.
        block_order = jnp.argsort(target_block_leaf_ids, stable=True)
        target_block_leaf_ids = target_block_leaf_ids[block_order]
        target_block_source_leaf_ids = target_block_source_leaf_ids[block_order]
        target_block_valid_mask = target_block_valid_mask[block_order]
        block_counts = jnp.bincount(target_block_leaf_ids, length=num_leaves)
        target_block_offsets = jnp.concatenate(
            [
                jnp.zeros((1,), dtype=INDEX_DTYPE),
                jnp.cumsum(block_counts, dtype=INDEX_DTYPE),
            ]
        )
    _record_nf("_refresh_timing_nearfield_block_sort_seconds", substage_t0)

    if bool(execution_config.speed_prepared_layout):
        target_leaf_block_counts = target_block_offsets[1:] - target_block_offsets[:-1]
    else:
        target_leaf_block_counts = None

    substage_t0 = _now()
    (
        target_block_leaf_ids,
        target_block_source_leaf_ids,
        target_block_valid_mask,
        target_block_offsets,
        target_block_source_leaf_ids_padded,
        target_block_valid_mask_padded,
    ) = _apply_speed_prepared_target_block_layout(
        execution_config=execution_config,
        fused_device_mode=fused_device_mode,
        static_target_blocks_used=static_target_blocks_used,
        num_leaves=num_leaves,
        block_size=block_size,
        nearfield_target_block_tile_size=nearfield_target_block_tile_size,
        target_leaf_block_counts=target_leaf_block_counts,
        target_block_leaf_ids=target_block_leaf_ids,
        target_block_source_leaf_ids=target_block_source_leaf_ids,
        target_block_valid_mask=target_block_valid_mask,
        target_block_offsets=target_block_offsets,
        target_block_source_leaf_ids_padded=target_block_source_leaf_ids_padded,
        target_block_valid_mask_padded=target_block_valid_mask_padded,
    )
    _record_nf("_refresh_timing_nearfield_speed_layout_seconds", substage_t0)

    substage_t0 = _now()
    overflow_active_blocks = int(target_block_source_leaf_ids.shape[0])
    (
        block_size,
        target_block_leaf_ids,
        target_block_source_leaf_ids,
        target_block_valid_mask,
        overflow_profile_capacity,
    ) = _size_fused_static_overflow_profile(
        fmm=fmm,
        fused_device_mode=fused_device_mode,
        overflow_active_blocks=overflow_active_blocks,
        overflow_profile_fixed_cap=overflow_profile_fixed_cap,
        block_size=block_size,
        target_block_leaf_ids=target_block_leaf_ids,
        target_block_source_leaf_ids=target_block_source_leaf_ids,
        target_block_valid_mask=target_block_valid_mask,
    )
    _record_nf("_refresh_timing_nearfield_overflow_profile_seconds", substage_t0)

    radix_fast_payload, radix_overflow_payload = _build_radix_fast_lane_payloads(
        execution_config=execution_config,
        leaf_particle_indices=leaf_particle_indices,
        leaf_particle_mask=leaf_particle_mask,
        target_block_source_leaf_ids_padded=target_block_source_leaf_ids_padded,
        target_block_valid_mask_padded=target_block_valid_mask_padded,
        target_block_source_leaf_ids=target_block_source_leaf_ids,
        target_block_valid_mask=target_block_valid_mask,
        target_block_offsets=target_block_offsets,
        block_size=block_size,
        overflow_active_blocks=overflow_active_blocks,
        fused_device_mode=fused_device_mode,
        fused_payload_enabled=fused_payload_enabled,
        csr_lane=csr_lane,
        nearfield_target_leaf_batch_size=nearfield_target_leaf_batch_size,
        nearfield_target_block_tile_size=nearfield_target_block_tile_size,
        nearfield_target_block_tile_scan_unroll=nearfield_target_block_tile_scan_unroll,
        nearfield_target_block_batch_scan_unroll=nearfield_target_block_batch_scan_unroll,
    )
    _record_nf("_refresh_timing_nearfield_radix_payload_seconds", substage_t0)

    substage_t0 = _now()
    state_neighbor_list = neighbor_payload
    (
        state_neighbor_list,
        state_target_leaf_ids,
        state_source_leaf_ids,
        state_valid_pairs,
    ) = _trim_radix_fast_lane_neighbor_list(
        execution_config=execution_config,
        fmm=fmm,
        fused_device_mode=fused_device_mode,
        neighbor_payload=neighbor_payload,
        state_neighbor_list=state_neighbor_list,
        precomputed_target_leaf_ids=precomputed_target_leaf_ids,
        precomputed_source_leaf_ids=precomputed_source_leaf_ids,
        precomputed_valid_pairs=precomputed_valid_pairs,
        neighbor_profile_fixed_cap=neighbor_profile_fixed_cap,
    )
    _record_nf("_refresh_timing_nearfield_neighbor_padding_seconds", substage_t0)

    substage_t0 = _now()
    out_state = LargeNPreparedState(
        tree=tree_artifacts.tree,
        local_data=dual_downward_artifacts.downward.locals,
        neighbor_list=state_neighbor_list,
        nearfield_leaf_particle_indices=leaf_particle_indices,
        nearfield_leaf_particle_mask=leaf_particle_mask,
        nearfield_target_leaf_ids=state_target_leaf_ids,
        nearfield_source_leaf_ids=state_source_leaf_ids,
        nearfield_valid_pairs=state_valid_pairs,
        nearfield_chunk_sort_indices=precomputed_chunk_sort_indices,
        nearfield_chunk_group_ids=precomputed_chunk_group_ids,
        nearfield_chunk_unique_indices=precomputed_chunk_unique_indices,
        nearfield_target_block_leaf_ids=target_block_leaf_ids,
        nearfield_target_block_source_leaf_ids=target_block_source_leaf_ids,
        nearfield_target_block_valid_mask=target_block_valid_mask,
        nearfield_target_block_offsets=target_block_offsets,
        nearfield_target_block_source_leaf_ids_padded=(
            target_block_source_leaf_ids_padded
        ),
        nearfield_target_block_valid_mask_padded=target_block_valid_mask_padded,
        nearfield_target_block_size=int(execution_config.target_owned_block_size),
        max_leaf_size=int(tree_artifacts.leaf_cap),
        local_order=int(dual_downward_artifacts.downward.locals.order),
        input_dtype=jnp.dtype(input_dtype),
        working_dtype=jnp.dtype(positions_arr.dtype),
        theta=float(theta_val),
        topology_key=tree_artifacts.topology_key,
        retry_events=retry_events_tuple,
        execution_backend="large_n",
        expansion_basis="solidfmm",
        nearfield_mode=str(execution_config.nearfield_mode),
        nearfield_edge_chunk_size=int(execution_config.nearfield_edge_chunk_size),
        nearfield_delayed_scatter_chunks_per_superchunk=int(
            nearfield_delayed_scatter_chunks_per_superchunk
        ),
        nearfield_chunk_scan_batch_size=int(nearfield_chunk_scan_batch_size),
        nearfield_chunk_scan_unroll=int(nearfield_chunk_scan_unroll),
        nearfield_superchunk_scan_unroll=int(nearfield_superchunk_scan_unroll),
        nearfield_sorted_scatter_hint=bool(nearfield_sorted_scatter_hint),
        nearfield_grouped_sorted_scatter=bool(nearfield_grouped_sorted_scatter),
        nearfield_superchunk_target_reduce=bool(nearfield_superchunk_target_reduce),
        nearfield_disable_chunk_cond=bool(nearfield_disable_chunk_cond),
        nearfield_target_leaf_batch_size=int(nearfield_target_leaf_batch_size),
        nearfield_target_block_tile_size=int(nearfield_target_block_tile_size),
        nearfield_target_block_tile_scan_unroll=int(
            nearfield_target_block_tile_scan_unroll
        ),
        nearfield_target_block_batch_scan_unroll=int(
            nearfield_target_block_batch_scan_unroll
        ),
        nearfield_target_block_overflow_fast_max_blocks=int(
            nearfield_target_block_overflow_fast_max_blocks
        ),
        nearfield_target_block_overflow_profile_capacity=int(overflow_profile_capacity),
        nearfield_target_block_overflow_active_blocks=int(overflow_active_blocks),
        speed_prepared_layout=bool(execution_config.speed_prepared_layout),
        radix_fast_lane=bool(execution_config.radix_fast_lane),
        disable_specialized_large_n_nearfield=bool(
            disable_specialized_large_n_nearfield
        ),
        radix_fast_payload=radix_fast_payload,
        radix_overflow_payload=radix_overflow_payload,
        compact_far_pairs=getattr(dual_downward_artifacts, "compact_far_pairs", None),
        force_scale_far_sorted=getattr(
            dual_downward_artifacts, "force_scale_far_sorted", None
        ),
    )
    _record_nf("_refresh_timing_nearfield_state_pack_seconds", substage_t0)
    if refresh_timing_active:
        setattr(
            fmm,
            "_refresh_timing_nearfield_seconds",
            float(getattr(fmm, "_refresh_timing_nearfield_seconds", 0.0))
            + float(_now() - stage_t0),
        )
        setattr(
            fmm,
            "_refresh_timing_nearfield_residual_seconds",
            float(getattr(fmm, "_refresh_timing_nearfield_residual_seconds", 0.0))
            + max(
                0.0,
                float(_now() - nearfield_total_t0) - float(nearfield_stage_sum),
            ),
        )
    if bool(return_compiled_state):
        return large_n_to_compiled_state(out_state)
    return out_state


def resolve_large_n_l2p() -> tuple[str, int, str]:
    """The fused lane's far-field evaluation (L2P): layout, chunk and kernel.

    Read at trace time from the environment, by :func:`evaluate_large_n_state` and
    by the differentiable lane's far half
    (:func:`~jaccpot.runtime._large_n_grad.large_n_farfield_l2p_at`), so the two
    evaluate the far field the same way.

    * layout (``JACCPOT_L2P_LAYOUT``): ``"particle"`` (default) evaluates every
      particle in its own leaf's expansion, chunk by chunk; ``"leaf"`` sweeps
      padded ``[leaves, max_leaf_size]`` blocks, whose residuals were the step's
      temporary peak (3.7-6 slots per particle on cell leaves). Same arithmetic:
      bitwise equal forces at 8e6 on an A100 (docs/fused_memory_2026-10.md,
      round 2).
    * chunk (``JACCPOT_L2P_PARTICLE_CHUNK``): particles per chunk of the
      particle layout's ``"xla"`` kernel.
    * kernel (``JACCPOT_L2P_KERNEL``): the particle layout's kernel, ``"pallas"``
      (the sm_80+ default, :mod:`jaccpot.pallas.l2p_real`), ``"interpret"`` or
      the XLA vmap of the autodiff form (``"xla"``, elsewhere). Opt-in: the
      Mosaic GPU port of the Pallas kernel, ``"mosaic"``, ``"mosaic_select"`` or
      ``"mosaic_interpret"`` (:mod:`jaccpot.pallas.l2p_real_mosaic`, spike S1b).

    Returns
    -------
    tuple[str, int, str]
        ``(layout, chunk, kernel)``.
    """
    layout = env_choice("JACCPOT_L2P_LAYOUT", "particle", ("leaf", "particle"))
    chunk = env_int("JACCPOT_L2P_PARTICLE_CHUNK", 1 << 21, minimum=1)
    kernel = env_choice(
        "JACCPOT_L2P_KERNEL",
        "auto",
        (
            "auto",
            "pallas",
            "xla",
            "interpret",
            "mosaic",
            "mosaic_select",
            "mosaic_interpret",
        ),
    )
    if kernel == "auto":
        from jaccpot.pallas.cascade_real_level import pallas_cascade_level_supported

        kernel = "pallas" if pallas_cascade_level_supported() else "xla"
    return layout, chunk, kernel


def _large_n_fastlane_eval_fn(
    fmm: Any,
    state: Any,
    *,
    body: Callable[..., Any],
    cache_key: tuple[Any, ...],
) -> Optional[Callable[..., Any]]:
    """Return a cached ``jax.jit`` of ``body``, or None to run it eagerly.

    The radix fast-lane acceleration evaluate was dispatched **op by op**: the
    index gathers, the fused Pallas near-field call, the L2P expansion gradient
    and the scatter-add each went to the device as their own executable, with
    nothing able to fuse or overlap across the boundaries. That is the fixed cost
    behind the paper's figure 04 -- measured on an idle A100, ``large_n_gpu``,
    leaf 64, p=4, real basis, evaluating a prebuilt tree:

    =======  =========  ========  =======
    N        op-by-op   compiled  factor
    =======  =========  ========  =======
    4096      187.2 ms   13.9 ms   13.5x
    16384     189.0 ms   16.7 ms   11.3x
    =======  =========  ========  =======

    ...and the output is **bit-identical** (max abs diff 0.0): compiling the same
    graph does not reassociate it. The near field alone accounted for 185 ms of
    the 187 (measured via JACCPOT_LARGE_N_EVAL_DIAG_MODE: zero 1.0 ms,
    permutation_only 2.5 ms, far_only 1.7 ms, near_only 185.2 ms), and it barely
    moved from N=2048 to N=65536 -- a constant, which is why figure 04's fit gave
    alpha=0.20 at R^2=0.89 over three decades.

    Returns None -- meaning "run eagerly" -- when compiling would be wrong or
    pointless:

    * the state already contains tracers, i.e. an outer ``jax.jit``/``grad`` is
      in charge and nesting a second one would only re-trace;
    * ``JACCPOT_LARGE_N_EVAL_JIT=0``, the escape hatch for A/B measurement and
      for bisecting a suspected compile problem.

    The compile is paid once per (state structure, shapes, tuning) and cached on
    the solver, so a refresh loop reusing topology recompiles nothing. ``jax.jit``
    keys on the pytree structure and leaf avals by itself; ``cache_key`` adds the
    Python-level constants the body closes over, which jit cannot see.

    Parameters
    ----------
    fmm : Any
        The engine, whose per-solver cache the compiled function is stored on.
    state : Any
        Prepared state -- with the traced force parameters, ``(state, params)``,
        when ``body`` takes them -- whose tracers mean "run eagerly"; jit keys on
        its pytree structure itself.
    body : Callable[..., Any]
        The evaluation to compile: ``body(state)`` or ``body(state, params)``.
    cache_key : tuple[Any, ...]
        The Python-level constants ``body`` closes over. These are invisible to
        ``jax.jit``, so omitting one would silently reuse a stale executable.

    Returns
    -------
    Optional[Callable[..., Any]]
        The cached compiled callable, or ``None`` to signal the caller should
        run ``body`` eagerly -- which is the escape hatch for measuring the
        compile's benefit and for bisecting a suspected compile problem.
    """

    if not str(os.environ.get("JACCPOT_LARGE_N_EVAL_JIT", "1")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return None
    if _contains_jax_tracer(state):
        return None

    cache = getattr(fmm, "_large_n_fastlane_eval_jit_cache", None)
    if cache is None:
        cache = {}
        try:
            setattr(fmm, "_large_n_fastlane_eval_jit_cache", cache)
        except Exception:  # pragma: no cover - defensive, fmm is a normal object
            return None
    cached = cache.get(cache_key)
    if cached is None:
        cached = jax.jit(body)
        cache[cache_key] = cached
    return cached


def evaluate_large_n_state(
    fmm: "FMMEngine",
    state: Union[LargeNPreparedState, LargeNCompiledState],
    *,
    target_indices: Optional[Array],
    return_potential: bool,
    max_acc_derivative_order: int,
    sorted_output: bool = False,
    return_force_scale: bool = False,
    force_params: Any = None,
) -> Any:
    """Evaluate large-N prepared state for the full particle set.

    Acceleration evaluation on the production large-N path is locked to the
    radix fast-lane payload route. ``return_potential`` here still falls back to
    the compiled generic evaluator (not at scale: 30.75 GiB at 25M);
    :func:`evaluate_large_n_potential` is the fast lane's own potential.

    Parameters
    ----------
    fmm : FMMEngine
        The engine, typed loosely to avoid the import cycle.
    state : Union[LargeNPreparedState, LargeNCompiledState]
        Prepared or compiled large-N state.
    target_indices : Optional[Array]
        Must be ``None`` -- this lane evaluates the full particle set only.
    return_potential : bool
        Also return potentials, which routes to the compiled generic evaluator
        rather than the fast lane.
    max_acc_derivative_order : int
        Must be ``0``; acceleration derivatives are not wired on this lane.
    sorted_output : bool
        Return the accelerations in the tree's (Morton) order, row ``j`` for the
        particle ``state.tree.particle_indices[j]`` of the input, instead of
        gathering them back into input order: the gather and the inverse
        permutation it reads are not computed at all. Fast-lane accelerations
        only.
    return_force_scale : bool
        Also return eq (16b)'s force scale ``f_b`` per particle, in the same
        order as the accelerations: the near half from the near-field kernel's
        force-scale lane plus the far half the prepare stored on the state
        (``force_scale_far_sorted``; zero when absent). The per-step threshold
        of ``mac_type='dehnen_error'`` on the fused lane. Fast-lane accelerations
        only.
    force_params : Any
        A :class:`~jaccpot.runtime.fused_topology.ForceParams` overriding the
        engine's ``G`` and softening: Python floats are compile-time literals, as
        the engine's own are; arrays (in the working dtype) are arguments of the
        compiled evaluation, so one program serves every value. ``None`` takes
        the engine's. Fast-lane accelerations only.

    Returns
    -------
    Any
        Accelerations, or ``(accelerations, potentials)`` when
        ``return_potential`` is set, or ``(accelerations, f_b)`` with
        ``return_force_scale``.

    Raises
    ------
    NotImplementedError
        If ``target_indices`` is given, or ``max_acc_derivative_order`` is
        non-zero, or ``sorted_output``, ``return_force_scale`` or
        ``force_params`` off the fast-lane acceleration route. All are unimplemented rather than invalid,
        so they raise loudly instead of silently ignoring the request.
    RuntimeError
        If the state was not prepared with ``nearfield_mode='bucketed'``, or
        carries no radix fast-lane payload. A wiring fault, not user input.
    """

    from .kernels.core import (
        _evaluate_local_expansions_for_particles,
        _evaluate_local_expansions_particle_major,
        _evaluate_tree_compiled_impl,
    )

    if target_indices is not None:
        raise NotImplementedError(
            "Large-N runtime path currently supports full-particle evaluation only."
        )
    if int(max_acc_derivative_order) != 0:
        raise NotImplementedError(
            "Large-N runtime path currently does not support acceleration derivatives."
        )

    state_prepared = large_n_as_prepared_state(state)
    if isinstance(state, LargeNCompiledState):
        max_leaf_size = int(state.max_leaf_size)
        local_order = int(state.local_order)
    else:
        max_leaf_size = int(state_prepared.max_leaf_size)
        local_order = int(
            getattr(
                state_prepared,
                "local_order",
                getattr(state_prepared.local_data, "order", 0),
            )
        )

    leaf_nodes = jnp.asarray(
        state_prepared.neighbor_list.leaf_indices, dtype=INDEX_DTYPE
    )
    node_ranges = jnp.asarray(state_prepared.tree.node_ranges, dtype=INDEX_DTYPE)
    nearfield_mode = str(state_prepared.nearfield_mode).strip().lower()
    if nearfield_mode != "bucketed":
        raise RuntimeError(
            "large_n evaluation requires nearfield_mode='bucketed' prepared state"
        )
    if (not bool(getattr(state_prepared, "radix_fast_lane", False))) and (
        not bool(return_potential)
    ):
        raise RuntimeError(
            "large_n acceleration evaluation requires radix fast-lane state; "
            "prepare state with the large_n_gpu radix profile before accel-only evaluate"
        )
    if (
        bool(getattr(state_prepared, "radix_fast_lane", False))
        and (not bool(return_potential))
        and (getattr(state_prepared, "radix_fast_payload", None) is not None)
    ):
        eval_diag_mode = (
            str(os.environ.get("JACCPOT_LARGE_N_EVAL_DIAG_MODE", "full"))
            .strip()
            .lower()
        )
        if eval_diag_mode not in {
            "full",
            "near_only",
            "far_only",
            "local_only",
            "near_zero",
            "far_zero",
            "permutation_only",
            "zero",
        }:
            eval_diag_mode = "full"
        disable_near_eval = str(
            os.environ.get("JACCPOT_LARGE_N_EVAL_DISABLE_NEAR", "0")
        ).strip().lower() in {"1", "true", "yes", "on"}
        disable_far_eval = str(
            os.environ.get("JACCPOT_LARGE_N_EVAL_DISABLE_FAR", "0")
        ).strip().lower() in {"1", "true", "yes", "on"}
        if eval_diag_mode in {
            "far_only",
            "local_only",
            "near_zero",
            "permutation_only",
            "zero",
        }:
            disable_near_eval = True
        if eval_diag_mode in {"near_only", "far_zero", "permutation_only", "zero"}:
            disable_far_eval = True
        if jnp.issubdtype(state_prepared.input_dtype, jnp.floating):
            output_dtype = state_prepared.input_dtype
        else:
            output_dtype = state_prepared.working_dtype
        if eval_diag_mode == "zero":
            return jnp.zeros_like(state_prepared.positions_sorted).astype(output_dtype)
        keep_sorted = bool(sorted_output)

        l2p_layout, l2p_chunk, l2p_kernel = resolve_large_n_l2p()

        want_scale = bool(return_force_scale)

        def _fastlane_body(state_in: Any, params_in: Any = None) -> Any:
            # the engine's G and softening (literals), or the caller's parameters
            g_far = float(getattr(fmm, "G")) if params_in is None else params_in.G
            near_kw = (
                {}
                if params_in is None
                else {"G": params_in.G, "softening_sq": params_in.eps2}
            )
            near_scale = jnp.zeros_like(state_in.positions_sorted[:, 0])
            if bool(disable_near_eval):
                near_acc = jnp.zeros_like(state_in.positions_sorted)
            elif want_scale:
                near_acc, near_scale = evaluate_large_n_nearfield_fast_lane(
                    fmm,
                    state_in,
                    return_potential=False,
                    return_force_scale=True,
                    **near_kw,
                )
            else:
                near_acc = evaluate_large_n_nearfield_fast_lane(
                    fmm,
                    state_in,
                    return_potential=False,
                    **near_kw,
                )
            scale_sorted = None
            if want_scale:
                far_scale = getattr(state_in, "force_scale_far_sorted", None)
                scale_sorted = (
                    near_scale if far_scale is None else near_scale + far_scale
                )
            if bool(disable_far_eval):
                far_acc = jnp.zeros_like(state_in.positions_sorted)
            elif l2p_layout == "particle":
                far_grad = _evaluate_local_expansions_particle_major(
                    state_in.local_data,
                    state_in.positions_sorted,
                    leaf_nodes=jnp.asarray(
                        state_in.neighbor_list.leaf_indices, dtype=INDEX_DTYPE
                    ),
                    node_ranges=jnp.asarray(
                        state_in.tree.node_ranges, dtype=INDEX_DTYPE
                    ),
                    order=local_order,
                    chunk=l2p_chunk,
                    kernel=l2p_kernel,
                )
                far_acc = -g_far * far_grad
            else:
                far_grad, _, _ = _evaluate_local_expansions_for_particles(
                    state_in.local_data,
                    state_in.positions_sorted,
                    leaf_nodes=jnp.asarray(
                        state_in.neighbor_list.leaf_indices, dtype=INDEX_DTYPE
                    ),
                    node_ranges=jnp.asarray(
                        state_in.tree.node_ranges, dtype=INDEX_DTYPE
                    ),
                    max_leaf_size=max_leaf_size,
                    order=local_order,
                    expansion_basis="solidfmm",
                    return_potential=False,
                    max_acc_derivative_order=0,
                )
                far_acc = -g_far * far_grad
            if eval_diag_mode == "permutation_only":
                accelerations_sorted = state_in.positions_sorted * jnp.asarray(
                    0.0,
                    dtype=state_in.positions_sorted.dtype,
                )
            else:
                accelerations_sorted = near_acc + far_acc
            if keep_sorted:
                acc_out = jnp.asarray(accelerations_sorted).astype(output_dtype)
                if want_scale:
                    return acc_out, jnp.asarray(scale_sorted).astype(output_dtype)
                return acc_out
            accelerations_sorted = jnp.asarray(accelerations_sorted)
            # each sorted row to its input row through the sort permutation: the
            # sum fuses into the scatter's contiguous reads, and the inverse
            # permutation is not needed. The gather form, with the sum fused into
            # it, read the near field's three component arrays and the far field
            # at a random index per particle: 2.44 ms at 8e6 and 39.7 ms at 1e8 on
            # an A100 (+ the inverse's scatter, 16 ms at 1e8). Materialising the
            # sum before the gather (an optimization barrier) recovered 1.2 of the
            # 1.8 ms at 8e6, for +10 B/p of peak at 2e6.
            perm = jnp.asarray(state_in.tree.particle_indices, dtype=INDEX_DTYPE)
            acc_out = (
                jnp.zeros(accelerations_sorted.shape, output_dtype)
                .at[perm]
                .set(
                    accelerations_sorted.astype(output_dtype),
                    unique_indices=True,
                    mode="promise_in_bounds",
                )
            )
            if want_scale:
                scale_out = (
                    jnp.zeros(scale_sorted.shape, output_dtype)
                    .at[perm]
                    .set(
                        scale_sorted.astype(output_dtype),
                        unique_indices=True,
                        mode="promise_in_bounds",
                    )
                )
                return acc_out, scale_out
            return acc_out

        # the parameters' part of the key: the engine's values, or the caller's
        # static values and the structure of its traced ones (not their values)
        params_key: tuple = (
            (float(getattr(fmm, "G")), float(getattr(fmm, "softening")))
            if force_params is None
            else (
                jax.tree_util.tree_structure(force_params),
                tuple(
                    (jnp.shape(x), jnp.result_type(x).name)
                    for x in jax.tree_util.tree_leaves(force_params)
                ),
            )
        )
        compiled = _large_n_fastlane_eval_fn(
            fmm,
            state_prepared if force_params is None else (state_prepared, force_params),
            body=_fastlane_body,
            cache_key=(
                "fastlane_accel",
                str(eval_diag_mode),
                bool(disable_near_eval),
                bool(disable_far_eval),
                int(max_leaf_size),
                int(local_order),
                jnp.dtype(output_dtype).name,
                *params_key,
                str(getattr(fmm, "softening_kernel", "plummer")),
                bool(getattr(fmm, "use_pallas", False)),
                l2p_layout,
                int(l2p_chunk),
                l2p_kernel,
                keep_sorted,
                want_scale,
            ),
        )
        if force_params is None:
            if compiled is not None:
                return compiled(state_prepared)
            return _fastlane_body(state_prepared)
        if compiled is not None:
            return compiled(state_prepared, force_params)
        return _fastlane_body(state_prepared, force_params)

    if force_params is not None:
        raise NotImplementedError(
            "force_params is wired on the radix fast-lane acceleration route only"
        )
    if sorted_output:
        raise NotImplementedError(
            "sorted_output is wired on the radix fast-lane acceleration route only"
        )
    if return_force_scale:
        raise NotImplementedError(
            "return_force_scale is wired on the radix fast-lane acceleration route "
            "only"
        )

    nearfield_edge_chunk_size = int(state_prepared.nearfield_edge_chunk_size)
    eval_out = _evaluate_tree_compiled_impl(
        state_prepared.tree,
        state_prepared.positions_sorted,
        state.masses_sorted,
        state_prepared.local_data,
        state_prepared.neighbor_list,
        leaf_nodes,
        node_ranges,
        jnp.asarray(state_prepared.neighbor_list.offsets, dtype=INDEX_DTYPE),
        jnp.asarray(state_prepared.neighbor_list.neighbors, dtype=INDEX_DTYPE),
        jnp.asarray(state_prepared.neighbor_list.counts, dtype=INDEX_DTYPE),
        (
            jnp.asarray(
                state_prepared.nearfield_leaf_particle_indices, dtype=INDEX_DTYPE
            )
            if int(state_prepared.nearfield_leaf_particle_indices.size) > 0
            else jnp.zeros((0, 0), dtype=INDEX_DTYPE)
        ),
        (
            jnp.asarray(state_prepared.nearfield_leaf_particle_mask, dtype=bool)
            if int(state_prepared.nearfield_leaf_particle_mask.size) > 0
            else jnp.zeros((0, 0), dtype=bool)
        ),
        leaf_nodes,
        node_ranges,
        (
            jnp.asarray(state_prepared.nearfield_target_leaf_ids, dtype=INDEX_DTYPE)
            if state_prepared.nearfield_target_leaf_ids is not None
            else jnp.zeros((0,), dtype=INDEX_DTYPE)
        ),
        (
            jnp.asarray(state_prepared.nearfield_source_leaf_ids, dtype=INDEX_DTYPE)
            if state_prepared.nearfield_source_leaf_ids is not None
            else jnp.zeros((0,), dtype=INDEX_DTYPE)
        ),
        (
            jnp.asarray(state_prepared.nearfield_valid_pairs, dtype=bool)
            if state_prepared.nearfield_valid_pairs is not None
            else jnp.zeros((0,), dtype=bool)
        ),
        (
            jnp.asarray(state_prepared.nearfield_chunk_sort_indices, dtype=INDEX_DTYPE)
            if state_prepared.nearfield_chunk_sort_indices is not None
            else jnp.zeros((0, 0), dtype=INDEX_DTYPE)
        ),
        (
            jnp.asarray(state_prepared.nearfield_chunk_group_ids, dtype=INDEX_DTYPE)
            if state_prepared.nearfield_chunk_group_ids is not None
            else jnp.zeros((0, 0), dtype=INDEX_DTYPE)
        ),
        (
            jnp.asarray(
                state_prepared.nearfield_chunk_unique_indices, dtype=INDEX_DTYPE
            )
            if state_prepared.nearfield_chunk_unique_indices is not None
            else jnp.zeros((0, 0), dtype=INDEX_DTYPE)
        ),
        (
            jnp.asarray(
                state_prepared.nearfield_target_block_offsets, dtype=INDEX_DTYPE
            )
            if state_prepared.nearfield_target_block_offsets is not None
            else jnp.zeros((leaf_nodes.shape[0] + 1,), dtype=INDEX_DTYPE)
        ),
        (
            jnp.asarray(
                state_prepared.nearfield_target_block_leaf_ids, dtype=INDEX_DTYPE
            )
            if state_prepared.nearfield_target_block_leaf_ids is not None
            else jnp.zeros((0,), dtype=INDEX_DTYPE)
        ),
        (
            jnp.asarray(
                state_prepared.nearfield_target_block_source_leaf_ids, dtype=INDEX_DTYPE
            )
            if state_prepared.nearfield_target_block_source_leaf_ids is not None
            else jnp.zeros((0, 0), dtype=INDEX_DTYPE)
        ),
        (
            jnp.asarray(state_prepared.nearfield_target_block_valid_mask, dtype=bool)
            if state_prepared.nearfield_target_block_valid_mask is not None
            else jnp.zeros((0, 0), dtype=bool)
        ),
        (
            jnp.asarray(
                state_prepared.nearfield_target_block_source_leaf_ids_padded,
                dtype=INDEX_DTYPE,
            )
            if state_prepared.nearfield_target_block_source_leaf_ids_padded is not None
            else jnp.zeros((leaf_nodes.shape[0], 0, 0), dtype=INDEX_DTYPE)
        ),
        (
            jnp.asarray(
                state_prepared.nearfield_target_block_valid_mask_padded,
                dtype=bool,
            )
            if state_prepared.nearfield_target_block_valid_mask_padded is not None
            else jnp.zeros((leaf_nodes.shape[0], 0, 0), dtype=bool)
        ),
        G=float(getattr(fmm, "G")),
        softening=float(getattr(fmm, "softening")),
        softening_kernel=getattr(fmm, "softening_kernel", None),
        order=local_order,
        expansion_basis="solidfmm",
        max_leaf_size=max_leaf_size,
        return_potential=bool(return_potential),
        nearfield_mode=nearfield_mode,
        nearfield_edge_chunk_size=nearfield_edge_chunk_size,
        nearfield_delayed_scatter_chunks_per_superchunk=int(
            state_prepared.nearfield_delayed_scatter_chunks_per_superchunk
        ),
        nearfield_chunk_scan_batch_size=int(
            state_prepared.nearfield_chunk_scan_batch_size
        ),
        nearfield_chunk_scan_unroll=int(state_prepared.nearfield_chunk_scan_unroll),
        nearfield_superchunk_scan_unroll=int(
            state_prepared.nearfield_superchunk_scan_unroll
        ),
        nearfield_sorted_scatter_hint=bool(
            state_prepared.nearfield_sorted_scatter_hint
        ),
        nearfield_grouped_sorted_scatter=bool(
            state_prepared.nearfield_grouped_sorted_scatter
        ),
        nearfield_superchunk_target_reduce=bool(
            state_prepared.nearfield_superchunk_target_reduce
        ),
        nearfield_disable_chunk_cond=bool(state_prepared.nearfield_disable_chunk_cond),
        nearfield_target_leaf_batch_size=int(
            state_prepared.nearfield_target_leaf_batch_size
        ),
        nearfield_target_block_tile_size=int(
            state_prepared.nearfield_target_block_tile_size
        ),
        nearfield_target_block_tile_scan_unroll=int(
            state_prepared.nearfield_target_block_tile_scan_unroll
        ),
        nearfield_target_block_batch_scan_unroll=int(
            state_prepared.nearfield_target_block_batch_scan_unroll
        ),
        nearfield_target_block_overflow_fast_max_blocks=int(
            state_prepared.nearfield_target_block_overflow_fast_max_blocks
        ),
        disable_specialized_large_n_nearfield=bool(
            state_prepared.disable_specialized_large_n_nearfield
        ),
    )

    if jnp.issubdtype(state_prepared.input_dtype, jnp.floating):
        output_dtype = state_prepared.input_dtype
    else:
        output_dtype = state_prepared.working_dtype

    # The early return comes before the unpack so the two-value case is bound and
    # used in one place; splitting them left `potentials_sorted` bound under one
    # `return_potential` test and read under another, which reads as possibly
    # unbound even though it never is.
    if not return_potential:
        accelerations_sorted = eval_out
        return jnp.asarray(accelerations_sorted)[
            state_prepared.inverse_permutation
        ].astype(output_dtype)

    accelerations_sorted, potentials_sorted = eval_out
    accelerations = jnp.asarray(accelerations_sorted)[
        state_prepared.inverse_permutation
    ].astype(output_dtype)
    potentials = jnp.asarray(potentials_sorted)[
        state_prepared.inverse_permutation
    ].astype(output_dtype)
    return accelerations, potentials


def evaluate_large_n_potential(
    fmm: "FMMEngine",
    state: Union[LargeNPreparedState, LargeNCompiledState],
    *,
    sorted_output: bool = False,
    force_params: Any = None,
) -> Array:
    """The radix fast lane's potential per particle: O(N), no acceleration.

    The potential twin of :func:`evaluate_large_n_state`'s fast-lane acceleration
    route, for the fused lane's energy diagnostic: the near field from the CSR
    direct kernel's fourth lane (``evaluate_large_n_nearfield_fast_lane(
    return_potential=True)``; the self pair excluded), the far field from the
    particle-major L2P's value (:func:`_evaluate_local_potential_particle_major`,
    XLA: the Pallas L2P has gradients only), ``-G`` times that, and the scatter to
    input order. ``evaluate_large_n_state(return_potential=True)`` leaves the fast
    lane for the generic evaluator instead, which at 25M asked for a 30.75 GiB
    buffer. The program is compiled under a key of its own, so no acceleration
    program changes.

    Parameters
    ----------
    fmm : FMMEngine
        The engine, typed loosely to avoid the import cycle.
    state : Union[LargeNPreparedState, LargeNCompiledState]
        Prepared or compiled large-N state on the radix fast lane.
    sorted_output : bool
        Return the potential in the tree's (Morton) order instead of the input's.
    force_params : Any
        A :class:`~jaccpot.runtime.fused_topology.ForceParams` overriding ``G`` and
        the softening, as in :func:`evaluate_large_n_state` (arrays are arguments
        of the compiled program); ``None`` takes the engine's.

    Returns
    -------
    Array
        ``[N]`` physical potential ``-G sum_j m_j psi(r_ij)`` (``j != i``) in the
        state's input dtype.

    Raises
    ------
    RuntimeError
        If the state is not on the radix fast lane or carries no payload.
    """
    from .kernels._evaluate import _evaluate_local_potential_particle_major

    state_prepared = large_n_as_prepared_state(state)
    if not bool(getattr(state_prepared, "radix_fast_lane", False)) or (
        getattr(state_prepared, "radix_fast_payload", None) is None
    ):
        raise RuntimeError(
            "the fast-lane potential needs a radix fast-lane state with its payload "
            "(the large_n_gpu radix profile)"
        )
    if isinstance(state, LargeNCompiledState):
        local_order = int(state.local_order)
    else:
        local_order = int(
            getattr(
                state_prepared,
                "local_order",
                getattr(state_prepared.local_data, "order", 0),
            )
        )
    if jnp.issubdtype(state_prepared.input_dtype, jnp.floating):
        output_dtype = state_prepared.input_dtype
    else:
        output_dtype = state_prepared.working_dtype
    l2p_chunk = env_int("JACCPOT_L2P_PARTICLE_CHUNK", 1 << 21, minimum=1)
    keep_sorted = bool(sorted_output)

    def _fastlane_potential_body(state_in: Any, params_in: Any = None) -> Any:
        g_far = float(getattr(fmm, "G")) if params_in is None else params_in.G
        near_kw = (
            {}
            if params_in is None
            else {"G": params_in.G, "softening_sq": params_in.eps2}
        )
        _, near_pot = evaluate_large_n_nearfield_fast_lane(
            fmm, state_in, return_potential=True, **near_kw
        )
        far_value = _evaluate_local_potential_particle_major(
            state_in.local_data,
            state_in.positions_sorted,
            leaf_nodes=jnp.asarray(
                state_in.neighbor_list.leaf_indices, dtype=INDEX_DTYPE
            ),
            node_ranges=jnp.asarray(state_in.tree.node_ranges, dtype=INDEX_DTYPE),
            order=local_order,
            chunk=l2p_chunk,
        )
        potential_sorted = jnp.asarray(near_pot) + (-g_far) * far_value
        if keep_sorted:
            return potential_sorted.astype(output_dtype)
        perm = jnp.asarray(state_in.tree.particle_indices, dtype=INDEX_DTYPE)
        return (
            jnp.zeros(potential_sorted.shape, output_dtype)
            .at[perm]
            .set(
                potential_sorted.astype(output_dtype),
                unique_indices=True,
                mode="promise_in_bounds",
            )
        )

    params_key: tuple = (
        (float(getattr(fmm, "G")), float(getattr(fmm, "softening")))
        if force_params is None
        else (
            jax.tree_util.tree_structure(force_params),
            tuple(
                (jnp.shape(x), jnp.result_type(x).name)
                for x in jax.tree_util.tree_leaves(force_params)
            ),
        )
    )
    compiled = _large_n_fastlane_eval_fn(
        fmm,
        state_prepared if force_params is None else (state_prepared, force_params),
        body=_fastlane_potential_body,
        cache_key=(
            "fastlane_potential",
            int(local_order),
            jnp.dtype(output_dtype).name,
            *params_key,
            str(getattr(fmm, "softening_kernel", "plummer")),
            bool(getattr(fmm, "use_pallas", False)),
            int(l2p_chunk),
            keep_sorted,
        ),
    )
    args = (state_prepared,) if force_params is None else (state_prepared, force_params)
    if compiled is not None:
        return compiled(*args)
    return _fastlane_potential_body(*args)


def _resolve_split_eval_state(
    state: Union[LargeNPreparedState, LargeNCompiledState],
) -> tuple[LargeNPreparedState, int, int, Any]:
    """Validate and unpack a radix fast-lane state for near/far split evaluation.

    Parameters
    ----------
    state : Union[LargeNPreparedState, LargeNCompiledState]
        Prepared or compiled large-N state on the radix fast lane.

    Returns
    -------
    tuple[LargeNPreparedState, int, int, Any]
        ``(state_prepared, max_leaf_size, local_order, output_dtype)``.

    Raises
    ------
    RuntimeError
        If the state is not on the radix fast lane or carries no payload.
    """
    state_prepared = large_n_as_prepared_state(state)
    if not bool(getattr(state_prepared, "radix_fast_lane", False)) or (
        getattr(state_prepared, "radix_fast_payload", None) is None
    ):
        raise RuntimeError(
            "split near/far evaluation needs a radix fast-lane state with its payload "
            "(the large_n_gpu radix profile)"
        )
    if isinstance(state, LargeNCompiledState):
        max_leaf_size = int(state.max_leaf_size)
        local_order = int(state.local_order)
    else:
        max_leaf_size = int(state_prepared.max_leaf_size)
        local_order = int(
            getattr(
                state_prepared,
                "local_order",
                getattr(state_prepared.local_data, "order", 0),
            )
        )
    if jnp.issubdtype(state_prepared.input_dtype, jnp.floating):
        output_dtype = state_prepared.input_dtype
    else:
        output_dtype = state_prepared.working_dtype
    return state_prepared, max_leaf_size, local_order, output_dtype


def _scatter_sorted_to_input(
    values_sorted: Array,
    state_in: LargeNPreparedState,
    output_dtype: Any,
) -> Array:
    """Scatter a sorted per-particle array back to input order.

    Uses the exact bijective scatter permutation ``state_in.tree.particle_indices``
    of :func:`evaluate_large_n_state` so split near/far outputs match the combined
    evaluation order.

    Parameters
    ----------
    values_sorted : Array
        Per-particle values in Morton (tree) order.
    state_in : LargeNPreparedState
        Prepared state supplying ``tree.particle_indices``.
    output_dtype : Any
        Floating dtype of the returned array.

    Returns
    -------
    Array
        Per-particle values in caller input order with ``output_dtype``.
    """
    perm = jnp.asarray(state_in.tree.particle_indices, dtype=INDEX_DTYPE)
    return (
        jnp.zeros(values_sorted.shape, output_dtype)
        .at[perm]
        .set(
            jnp.asarray(values_sorted).astype(output_dtype),
            unique_indices=True,
            mode="promise_in_bounds",
        )
    )


def _force_params_cache_key(fmm: Any, force_params: Any) -> tuple:
    """Build the cache-key fragment for optional traced or static force parameters.

    Parameters
    ----------
    fmm : Any
        Engine supplying default ``G`` and ``softening``.
    force_params : Any
        Optional :class:`~jaccpot.runtime.fused_topology.ForceParams`.

    Returns
    -------
    tuple
        Hashable cache-key fragment.
    """
    if force_params is None:
        return (float(getattr(fmm, "G")), float(getattr(fmm, "softening")))
    return (
        jax.tree_util.tree_structure(force_params),
        tuple(
            (jnp.shape(x), jnp.result_type(x).name)
            for x in jax.tree_util.tree_leaves(force_params)
        ),
    )


def _eval_farfield_l2p_sorted(
    state_in: LargeNPreparedState,
    g_far: Any,
    *,
    local_order: int,
    max_leaf_size: int,
    l2p_layout: str,
    l2p_chunk: int,
    l2p_kernel: str,
) -> Array:
    """Evaluate far-field L2P accelerations in Morton order without altering float order.

    Matches the L2P branch of :func:`evaluate_large_n_state` expression for expression.

    Parameters
    ----------
    state_in : LargeNPreparedState
        Prepared state carrying precomputed ``local_data`` and ``positions_sorted``.
    g_far : Any
        Gravitational constant ``G`` (Python float literal or traced scalar).
    local_order : int
        Local expansion order ``p``. Static under ``jit``.
    max_leaf_size : int
        Leaf capacity used by the leaf-layout L2P kernel. Static under ``jit``.
    l2p_layout : str
        ``"particle"`` or ``"leaf"`` from :func:`resolve_large_n_l2p`.
    l2p_chunk : int
        Particle chunk width for the particle-major XLA L2P kernel.
    l2p_kernel : str
        L2P kernel selector from :func:`resolve_large_n_l2p`.

    Returns
    -------
    Array
        ``[N, 3]`` far-field accelerations in Morton order and working dtype.
    """
    from .kernels.core import (
        _evaluate_local_expansions_for_particles,
        _evaluate_local_expansions_particle_major,
    )

    leaf_nodes = jnp.asarray(state_in.neighbor_list.leaf_indices, dtype=INDEX_DTYPE)
    node_ranges = jnp.asarray(state_in.tree.node_ranges, dtype=INDEX_DTYPE)
    if l2p_layout == "particle":
        far_grad = _evaluate_local_expansions_particle_major(
            state_in.local_data,
            state_in.positions_sorted,
            leaf_nodes=leaf_nodes,
            node_ranges=node_ranges,
            order=local_order,
            chunk=l2p_chunk,
            kernel=l2p_kernel,
        )
        return -g_far * far_grad
    far_grad, _, _ = _evaluate_local_expansions_for_particles(
        state_in.local_data,
        state_in.positions_sorted,
        leaf_nodes=leaf_nodes,
        node_ranges=node_ranges,
        max_leaf_size=max_leaf_size,
        order=local_order,
        expansion_basis="solidfmm",
        return_potential=False,
        max_acc_derivative_order=0,
    )
    return -g_far * far_grad


def evaluate_large_n_farfield_accelerations(
    fmm: "FMMEngine",
    state: Union[LargeNPreparedState, LargeNCompiledState],
    *,
    sorted_output: bool = False,
    force_params: Any = None,
) -> Array:
    """Evaluate far-field (L2P-only) accelerations on a radix fast-lane state.

    Executes the exact L2P expression and bijective scatter of
    :func:`evaluate_large_n_state` without running near-field P2P.

    Parameters
    ----------
    fmm : FMMEngine
        The engine, typed loosely to avoid the import cycle.
    state : Union[LargeNPreparedState, LargeNCompiledState]
        Prepared or compiled large-N state on the radix fast lane.
    sorted_output : bool
        Return accelerations in Morton (tree) order instead of caller input order.
    force_params : Any
        Optional :class:`~jaccpot.runtime.fused_topology.ForceParams` overriding
        ``G`` (and ``eps2``, unused by far-field L2P). ``None`` takes the engine's.

    Returns
    -------
    Array
        ``[N, 3]`` far-field accelerations in the state's output dtype.
    """
    state_prepared, max_leaf_size, local_order, output_dtype = (
        _resolve_split_eval_state(state)
    )
    l2p_layout, l2p_chunk, l2p_kernel = resolve_large_n_l2p()
    keep_sorted = bool(sorted_output)

    def _far_body(state_in: Any, params_in: Any = None) -> Array:
        g_far = float(getattr(fmm, "G")) if params_in is None else params_in.G
        far_acc = _eval_farfield_l2p_sorted(
            state_in,
            g_far,
            local_order=local_order,
            max_leaf_size=max_leaf_size,
            l2p_layout=l2p_layout,
            l2p_chunk=l2p_chunk,
            l2p_kernel=l2p_kernel,
        )
        if keep_sorted:
            return jnp.asarray(far_acc).astype(output_dtype)
        return _scatter_sorted_to_input(far_acc, state_in, output_dtype)

    params_key = _force_params_cache_key(fmm, force_params)
    compiled = _large_n_fastlane_eval_fn(
        fmm,
        state_prepared if force_params is None else (state_prepared, force_params),
        body=_far_body,
        cache_key=(
            "fastlane_farfield_accel",
            int(max_leaf_size),
            int(local_order),
            jnp.dtype(output_dtype).name,
            *params_key,
            bool(getattr(fmm, "use_pallas", False)),
            l2p_layout,
            int(l2p_chunk),
            l2p_kernel,
            keep_sorted,
        ),
    )
    args = (state_prepared,) if force_params is None else (state_prepared, force_params)
    if compiled is not None:
        return compiled(*args)
    return _far_body(*args)


def evaluate_large_n_nearfield_accelerations(
    fmm: "FMMEngine",
    state: Union[LargeNPreparedState, LargeNCompiledState],
    *,
    positions: Optional[Array] = None,
    masses: Optional[Array] = None,
    sorted_output: bool = False,
    force_params: Any = None,
    differentiable: bool = False,
) -> Array:
    """Evaluate near-field (P2P-only) accelerations on a frozen fast-lane topology.

    When ``positions`` and/or ``masses`` are supplied (in caller input order),
    they are gathered into ``state``'s Morton order via ``tree.particle_indices``
    and evaluated against ``state``'s fixed P2P interaction list without
    rebuilding the tree or recomputing multipole/local expansions.

    Parameters
    ----------
    fmm : FMMEngine
        The engine, typed loosely to avoid the import cycle.
    state : Union[LargeNPreparedState, LargeNCompiledState]
        Prepared or compiled large-N state on the radix fast lane.
    positions : Optional[Array]
        Optional ``[N, 3]`` particle positions in caller input order. ``None``
        evaluates at ``state.positions_sorted``.
    masses : Optional[Array]
        Optional ``[N]`` particle masses in caller input order. ``None``
        evaluates at ``state.masses_sorted``.
    sorted_output : bool
        Return accelerations in Morton (tree) order instead of caller input order.
    force_params : Any
        Optional :class:`~jaccpot.runtime.fused_topology.ForceParams` overriding
        ``G`` and ``eps2``. ``None`` takes the engine's.
    differentiable : bool
        Route Pallas near-field kernels through their autodiff rules so
        ``jax.grad`` / ``jax.vjp`` / ``jax.jvp`` work on the Pallas lane.

    Returns
    -------
    Array
        ``[N, 3]`` near-field accelerations in the state's output dtype.

    Raises
    ------
    ValueError
        If ``positions`` or ``masses`` does not match the state's particle shape.
    """
    state_prepared, max_leaf_size, _, output_dtype = _resolve_split_eval_state(state)
    positions_arr = None if positions is None else jnp.asarray(positions)
    masses_arr = None if masses is None else jnp.asarray(masses)
    if (
        positions_arr is not None
        and positions_arr.shape != state_prepared.positions_sorted.shape
    ):
        raise ValueError(
            "positions must have shape "
            f"{tuple(state_prepared.positions_sorted.shape)}, "
            f"got {tuple(positions_arr.shape)}"
        )
    if (
        masses_arr is not None
        and masses_arr.shape != state_prepared.masses_sorted.shape
    ):
        raise ValueError(
            "masses must have shape "
            f"{tuple(state_prepared.masses_sorted.shape)}, "
            f"got {tuple(masses_arr.shape)}"
        )

    keep_sorted = bool(sorted_output)
    want_diff = bool(differentiable)

    def _near_body(
        state_in: Any,
        pos_in: Any = None,
        masses_in: Any = None,
        params_in: Any = None,
    ) -> Array:
        near_kw = (
            {}
            if params_in is None
            else {"G": params_in.G, "softening_sq": params_in.eps2}
        )
        perm = jnp.asarray(state_in.tree.particle_indices, dtype=INDEX_DTYPE)
        pos_sorted = (
            None
            if pos_in is None
            else jnp.asarray(pos_in, dtype=state_in.working_dtype)[perm]
        )
        m_sorted = (
            None
            if masses_in is None
            else jnp.asarray(masses_in, dtype=state_in.working_dtype)[perm]
        )
        near_acc = evaluate_large_n_nearfield_fast_lane(
            fmm,
            state_in,
            return_potential=False,
            positions_sorted=pos_sorted,
            masses_sorted=m_sorted,
            differentiable=want_diff,
            **near_kw,
        )
        if keep_sorted:
            return jnp.asarray(near_acc).astype(output_dtype)
        return _scatter_sorted_to_input(near_acc, state_in, output_dtype)

    if want_diff:
        return _near_body(state_prepared, positions_arr, masses_arr, force_params)

    params_key = _force_params_cache_key(fmm, force_params)
    eval_args: tuple[Any, ...] = (
        state_prepared,
        positions_arr,
        masses_arr,
        force_params,
    )
    compiled = _large_n_fastlane_eval_fn(
        fmm,
        eval_args,
        body=_near_body,
        cache_key=(
            "fastlane_nearfield_accel",
            int(max_leaf_size),
            jnp.dtype(output_dtype).name,
            positions_arr is not None,
            masses_arr is not None,
            *params_key,
            str(getattr(fmm, "softening_kernel", "plummer")),
            bool(getattr(fmm, "use_pallas", False)),
            keep_sorted,
        ),
    )
    if compiled is not None:
        return compiled(*eval_args)
    return _near_body(*eval_args)


def evaluate_large_n_split_accelerations(
    fmm: "FMMEngine",
    state: Union[LargeNPreparedState, LargeNCompiledState],
    *,
    sorted_output: bool = False,
    force_params: Any = None,
) -> tuple[Array, Array]:
    """Evaluate near-field and far-field accelerations separately in one call.

    Computes ``(a_near, a_far)`` using the exact same P2P and L2P expressions and
    bijective scatter as :func:`evaluate_large_n_state`, without rebuilding the
    tree or running duplicate index setup. When ``state.input_dtype`` equals
    ``state.working_dtype``, ``a_near + a_far`` is bit-identical to
    :func:`evaluate_large_n_state` on CPU; when ``input_dtype`` is wider (e.g.
    float64 state over a float32 force), summing in ``input_dtype`` agrees to
    within 0.5 ULP of ``working_dtype``.

    Parameters
    ----------
    fmm : FMMEngine
        The engine, typed loosely to avoid the import cycle.
    state : Union[LargeNPreparedState, LargeNCompiledState]
        Prepared or compiled large-N state on the radix fast lane.
    sorted_output : bool
        Return both arrays in Morton (tree) order instead of caller input order.
    force_params : Any
        Optional :class:`~jaccpot.runtime.fused_topology.ForceParams` overriding
        ``G`` and ``eps2``. ``None`` takes the engine's.

    Returns
    -------
    tuple[Array, Array]
        ``(a_near, a_far)``, each ``[N, 3]`` in the state's output dtype.
    """
    state_prepared, max_leaf_size, local_order, output_dtype = (
        _resolve_split_eval_state(state)
    )
    l2p_layout, l2p_chunk, l2p_kernel = resolve_large_n_l2p()
    keep_sorted = bool(sorted_output)

    def _split_body(state_in: Any, params_in: Any = None) -> tuple[Array, Array]:
        g_far = float(getattr(fmm, "G")) if params_in is None else params_in.G
        near_kw = (
            {}
            if params_in is None
            else {"G": params_in.G, "softening_sq": params_in.eps2}
        )
        near_acc = evaluate_large_n_nearfield_fast_lane(
            fmm,
            state_in,
            return_potential=False,
            **near_kw,
        )
        far_acc = _eval_farfield_l2p_sorted(
            state_in,
            g_far,
            local_order=local_order,
            max_leaf_size=max_leaf_size,
            l2p_layout=l2p_layout,
            l2p_chunk=l2p_chunk,
            l2p_kernel=l2p_kernel,
        )
        if keep_sorted:
            return (
                jnp.asarray(near_acc).astype(output_dtype),
                jnp.asarray(far_acc).astype(output_dtype),
            )
        return (
            _scatter_sorted_to_input(near_acc, state_in, output_dtype),
            _scatter_sorted_to_input(far_acc, state_in, output_dtype),
        )

    params_key = _force_params_cache_key(fmm, force_params)
    compiled = _large_n_fastlane_eval_fn(
        fmm,
        state_prepared if force_params is None else (state_prepared, force_params),
        body=_split_body,
        cache_key=(
            "fastlane_split_accel",
            int(max_leaf_size),
            int(local_order),
            jnp.dtype(output_dtype).name,
            *params_key,
            str(getattr(fmm, "softening_kernel", "plummer")),
            bool(getattr(fmm, "use_pallas", False)),
            l2p_layout,
            int(l2p_chunk),
            l2p_kernel,
            keep_sorted,
        ),
    )
    args = (state_prepared,) if force_params is None else (state_prepared, force_params)
    if compiled is not None:
        return compiled(*args)
    return _split_body(*args)


def _record_large_n_decline(fmm: Any, reason: str) -> None:
    """Record why the large-N prepare path declined, for runtime diagnostics.

    The lane is selected silently, so a caller that configures a feature the lane
    does not support sees only an unexplained slowdown. Surfacing the reason makes
    "my large-N run is slow" answerable without bisecting the selection predicate.

    Parameters
    ----------
    fmm : Any
        The engine the reason is recorded on.
    reason : str
        Why the lane declined, phrased for the user who will read it back.

    Returns
    -------
    None
        Records the reason on ``fmm`` in place.
    """

    try:
        fmm._large_n_path_declined_reason = str(reason)
    except AttributeError:  # pragma: no cover - defensive, fmm is always a solver
        pass


def can_use_large_n_prepare_path(
    fmm: "FMMEngine",
    *,
    positions_arr: Array,
    masses_arr: Array,
    allow_stateful_cache: bool,
) -> bool:
    """Decide whether prepare_state should dispatch to the large-N path.
    Declining is silent by design -- the caller just uses the general path --
    which is why every rejection also goes through
    :func:`_record_large_n_decline`.

    Parameters
    ----------
    fmm : FMMEngine
        The engine whose configuration is being tested.
    positions_arr : Array
        Particle positions; consulted for count and concreteness.
    masses_arr : Array
        Particle masses, likewise.
    allow_stateful_cache : bool
        Whether process-level caches may be used.

    Returns
    -------
    bool
        ``True`` when the large-N path should be dispatched.

    Raises
    ------
    RuntimeError
        If the ``large_n_gpu`` preset asks for ``mac_type='dehnen_theta'``, which
        the lane cannot honour. The preset pins the lane, so declining silently
        would be wrong; it raises instead.

    Notes
    -----
    The ``large_n_gpu`` preset is the only switch that opens the lane, and the lane
    still declines (silently) off a GPU backend, off the radix tree or the real
    basis, with adaptive or mixed order, and for a traced call. So on a CPU the
    preset prepares an ``FMMPreparedState`` on the general path -- unless the
    engine takes the fused lane's CPU route (``RuntimePolicyConfig(
    cpu_fused_lane=True)``, :func:`~jaccpot.runtime._lane_platform.lane_policy_backend`). The engine's
    ``runtime_path="large_n"`` used to open it under any preset too (and turn the
    ``dehnen_theta`` decline into a raise); X4 of the 2026-10 cleanup stopped
    consulting it, and Z-b removed it.
    """

    if str(getattr(fmm, "preset", "")).strip().lower() != "large_n_gpu":
        return False
    if not allow_stateful_cache:
        return False
    if lane_policy_backend(fmm) != "gpu":
        return False
    if str(getattr(fmm, "tree_type", "")).strip().lower() != "radix":
        return False
    if str(getattr(fmm, "expansion_basis", "")).strip().lower() != "solidfmm":
        return False
    if bool(getattr(fmm, "adaptive_order", False)):
        return False
    if bool(getattr(fmm, "mixed_order_farfield", False)):
        return False
    if (
        bool(getattr(fmm, "_uses_per_node_effective_theta", None))
        and fmm._uses_per_node_effective_theta()
    ):
        # `dehnen_theta` folds the criterion into `geometry.radius` *before* the
        # dual build, via `_apply_per_node_effective_theta`. This lane has no such
        # step, so it would run the plain geometric MAC at the solver's theta --
        # and paper mode pins that at 1.0, so acceptance would be wildly loose
        # rather than merely different. The mode is refuted anyway (see
        # `_uses_per_node_effective_theta`), so refuse rather than plumb it.
        _record_large_n_decline(fmm, "per_node_effective_theta")
        raise RuntimeError(
            "preset='large_n_gpu' runs the large-N prepare path, which cannot run "
            "mac_type='dehnen_theta': the criterion is folded into per-node opening "
            "angles before the dual build, which this lane does not do, so it would "
            "silently run the geometric MAC at theta=1.0. Use "
            "mac_type='dehnen_error' (which this lane does carry) or "
            "mac_type='dehnen'."
        )
    if int(positions_arr.shape[0]) != int(masses_arr.shape[0]):
        return False
    return True
