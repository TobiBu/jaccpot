"""Canonical near-field helpers for the large-N runtime path."""

from __future__ import annotations

import math
import os
from numbers import Real
from typing import TYPE_CHECKING, Any, Optional, Union

import jax
import jax.numpy as jnp
from jaxtyping import Array
from yggdrax.interactions import NodeNeighborList
from yggdrax.tree import Tree

from jaccpot._env import env_flag
from jaccpot._searchsorted import searchsorted_method
from jaccpot.nearfield._fast_lane import (
    compute_leaf_p2p_accelerations_radix_fast_lane,
    compute_leaf_p2p_accelerations_radix_payload_pairs_only,
)
from jaccpot.nearfield.near_field import (
    compute_leaf_p2p_accelerations,
    compute_leaf_p2p_accelerations_target_block_pairs_only,
    prepare_bucketed_scatter_schedules_from_groups,
    prepare_leaf_neighbor_pairs,
)
from jaccpot.softening import is_per_particle_softening

from ._large_n_types import LargeNExecutionConfig, LargeNPreparedState
from ._nearfield_cache import NearfieldPrecomputeArtifacts
from .dtypes import INDEX_DTYPE, as_index

if TYPE_CHECKING:  # pragma: no cover - annotations only, no runtime import
    # The engine lives in `_fmm_impl`, which reaches this module through the
    # mixins it inherits, so this import must stay under TYPE_CHECKING or it
    # would form the cycle ARCHITECTURE section 8 forbids. Unlike `self` on a
    # mixin, `fmm` here is an ordinary parameter, so naming the engine is both
    # valid and what lets the `fmm.<attribute>` reads below be checked at all
    # (audit E.4 bucket E).
    from ._fmm_impl import FMMEngine

__all__ = [
    "build_large_n_leaf_particle_groups",
    "build_large_n_nearfield_precompute",
    "build_large_n_target_owned_blocks",
    "build_large_n_target_owned_blocks_static",
    "evaluate_large_n_nearfield_fast_lane",
    "normalize_large_n_nearfield_diag_mode",
    "resolve_large_n_execution_config",
]

# 4 since 2026-10 (cleanup D2; Odisseo's value since 2026-07): the rectangle is
# ceil(longest row / block) blocks of `block` source leaves, at least 8 blocks, so 32
# left 256 slots per target leaf even where a leaf has a handful of neighbours.
_RADIX_FAST_LANE_DEFAULT_TARGET_BLOCK_SIZE = 4
_LARGE_N_NEARFIELD_DIAG_MODES = frozenset(
    ("full", "self_only", "pairs_only", "overflow_only", "zero")
)


def normalize_large_n_nearfield_diag_mode() -> str:
    """Read the large-N near-field diagnostic mode from the environment.

    Set by ``JACCPOT_LARGE_N_NEARFIELD_DIAG_MODE``. An unrecognised value falls
    back to ``"full"`` rather than raising, since this only selects how much
    diagnostic work runs.

    Returns
    -------
    str
        A recognised diagnostic mode; ``"full"`` by default.
    """
    mode = (
        str(os.environ.get("JACCPOT_LARGE_N_NEARFIELD_DIAG_MODE", "full"))
        .strip()
        .lower()
    )
    return mode if mode in _LARGE_N_NEARFIELD_DIAG_MODES else "full"


def build_large_n_leaf_particle_groups(
    tree: Tree,
    neighbor_list: NodeNeighborList,
    *,
    max_leaf_size: Optional[int] = None,
) -> tuple[Array, Array]:
    """Return explicit per-leaf particle membership for radix full evaluation.

    Parameters
    ----------
    tree : Tree
        Tree supplying the node ranges and particle permutation.
    neighbor_list : NodeNeighborList
        Neighbour list supplying which nodes are leaves.
    max_leaf_size : Optional[int]
        Slot capacity per leaf; ``None`` derives it from the tree's widest leaf.

    Returns
    -------
    tuple[Array, Array]
        ``(particle_indices, mask)``, both ``(num_leaves, max_leaf_size)``, with
        the mask marking the occupied slots in the padding.
    """

    node_ranges = jnp.asarray(tree.node_ranges, dtype=INDEX_DTYPE)
    leaf_nodes = jnp.asarray(neighbor_list.leaf_indices, dtype=INDEX_DTYPE)
    if leaf_nodes.size == 0:
        width = 0 if max_leaf_size is None else int(max_leaf_size)
        return (
            jnp.zeros((0, width), dtype=INDEX_DTYPE),
            jnp.zeros((0, width), dtype=bool),
        )

    leaf_ranges = node_ranges[leaf_nodes]
    counts = leaf_ranges[:, 1] - leaf_ranges[:, 0] + 1
    width = int(jnp.max(counts)) if max_leaf_size is None else int(max_leaf_size)
    if width <= 0:
        return (
            jnp.zeros((leaf_nodes.shape[0], 0), dtype=INDEX_DTYPE),
            jnp.zeros((leaf_nodes.shape[0], 0), dtype=bool),
        )

    offsets = jnp.arange(width, dtype=INDEX_DTYPE)
    particle_idx = leaf_ranges[:, 0][:, None] + offsets[None, :]
    particle_mask = offsets[None, :] < counts[:, None]
    return jnp.asarray(particle_idx, dtype=INDEX_DTYPE), jnp.asarray(
        particle_mask, dtype=bool
    )


def resolve_large_n_execution_config(
    fmm: "FMMEngine",
    *,
    num_particles: int,
) -> LargeNExecutionConfig:
    """Resolve near-field policy for the locked large-N radix fast path.

    The production large-N GPU radix/solidfmm path is locked to radix fast-lane
    execution. If no valid explicit target block size is provided via
    ``JACCPOT_LARGE_N_TARGET_BLOCK_SIZE``, the fast lane defaults to block size 4.

    Parameters
    ----------
    fmm : FMMEngine
        The engine whose configuration is being checked. Typed loosely to avoid
        importing the engine here, which would close the ARCHITECTURE §8 cycle.
    num_particles : int
        Particle count, used to size the resolved schedule.

    Returns
    -------
    LargeNExecutionConfig
        The resolved near-field execution policy.

    Raises
    ------
    ValueError
        If the engine's configuration is not the locked fast-lane combination.
        All four requirements are checked separately, so the message names the
        one that failed: ``tree_type='radix'``, ``preset='large_n_gpu'``,
        ``expansion_basis='solidfmm'`` and a ``working_dtype`` of float32 (the
        production force, the preset's default) or float64 (the validation lane,
        asked for explicitly). (A fifth, ``grouped_interactions=False``, always
        holds since the grouped far field went in the 2026-10 cleanup, X3.)
    """

    nearfield_mode = "bucketed"
    edge_chunk_size = int(
        fmm._resolve_nearfield_edge_chunk_size(
            num_particles=int(num_particles),
            nearfield_mode=nearfield_mode,
        )
    )
    retain_pair_vectors = (
        str(getattr(fmm, "memory_objective", "")).strip().lower() != "minimum_memory"
    )
    target_owned_block_size = int(
        os.environ.get("JACCPOT_LARGE_N_TARGET_BLOCK_SIZE", "0")
    )
    if target_owned_block_size < 0:
        target_owned_block_size = 0

    tree_type = str(getattr(fmm, "tree_type", "")).strip().lower()
    preset = str(getattr(fmm, "preset", "")).strip().lower()
    basis = str(getattr(fmm, "expansion_basis", "")).strip().lower()
    working_dtype = jnp.dtype(getattr(fmm, "working_dtype", jnp.float32))

    if tree_type != "radix":
        raise ValueError("radix_fast_lane requires tree_type='radix'")
    if preset != "large_n_gpu":
        raise ValueError("radix_fast_lane requires preset='large_n_gpu'")
    if basis != "solidfmm":
        raise ValueError("radix_fast_lane requires expansion_basis='solidfmm'")
    # float64 is the validation lane (S2, 2026-10-15): the fused lane's Pallas
    # kernels are dtype-generic and pinned against their float64 XLA lanes
    # (tests/unit/operators/test_pallas_float64_sweep.py); no budget applies to it
    if working_dtype not in (jnp.dtype(jnp.float32), jnp.dtype(jnp.float64)):
        raise ValueError(
            "radix_fast_lane requires working_dtype float32 or float64, "
            f"got {working_dtype}"
        )
    if int(target_owned_block_size) <= 0:
        target_owned_block_size = int(_RADIX_FAST_LANE_DEFAULT_TARGET_BLOCK_SIZE)

    radix_fast_lane = True
    # Fast lane is a fixed-shape TONB path; force prepare-time canonical layout.
    speed_prepared_layout = True
    precompute_scatter = False

    return LargeNExecutionConfig(
        nearfield_mode=nearfield_mode,
        nearfield_edge_chunk_size=edge_chunk_size,
        retain_leaf_groups=True,
        retain_pair_vectors=retain_pair_vectors,
        precompute_scatter=precompute_scatter,
        target_owned_block_size=target_owned_block_size,
        speed_prepared_layout=speed_prepared_layout,
        radix_fast_lane=radix_fast_lane,
    )


def build_large_n_target_owned_blocks(
    *,
    tree: Tree,
    neighbor_list: NodeNeighborList,
    block_size: int,
) -> tuple[Array, Array, Array, Array]:
    """Precompute target-owned source-leaf blocks for the large-N nearfield path.

    Target-owned means each target leaf owns the blocks it reads, so the
    evaluation scatters nothing across targets. The dynamic sibling of
    :func:`build_large_n_target_owned_blocks_static`, which trades a capacity
    limit for fixed shapes.

    Parameters
    ----------
    tree : Tree
        Tree supplying leaf identity.
    neighbor_list : NodeNeighborList
        Neighbour list defining each target leaf's sources.
    block_size : int
        Source leaves per block.

    Returns
    -------
    tuple[Array, Array, Array, Array]
        ``(block_target_leaf, block_source_leaf_ids, block_valid,
        blocks_per_leaf)``.
    """

    k = int(block_size)
    if k <= 0:
        num_leaves = int(
            jnp.asarray(neighbor_list.leaf_indices, dtype=INDEX_DTYPE).shape[0]
        )
        return (
            jnp.zeros((0,), dtype=INDEX_DTYPE),
            jnp.zeros((0, 0), dtype=INDEX_DTYPE),
            jnp.zeros((0, 0), dtype=bool),
            jnp.zeros((num_leaves + 1,), dtype=INDEX_DTYPE),
        )

    node_ranges = jnp.asarray(tree.node_ranges, dtype=INDEX_DTYPE)
    leaf_nodes = jnp.asarray(neighbor_list.leaf_indices, dtype=INDEX_DTYPE)
    offsets = jnp.asarray(neighbor_list.offsets, dtype=INDEX_DTYPE)
    neighbors = jnp.asarray(neighbor_list.neighbors, dtype=INDEX_DTYPE)
    if int(leaf_nodes.shape[0]) == 0 or int(neighbors.shape[0]) == 0:
        return (
            jnp.zeros((0,), dtype=INDEX_DTYPE),
            jnp.zeros((0, k), dtype=INDEX_DTYPE),
            jnp.zeros((0, k), dtype=bool),
            jnp.zeros((int(leaf_nodes.shape[0]) + 1,), dtype=INDEX_DTYPE),
        )

    _, source_leaf_ids, valid_pairs = prepare_leaf_neighbor_pairs(
        node_ranges,
        leaf_nodes,
        offsets,
        neighbors,
        sort_by_source=False,
    )
    counts = offsets[1:] - offsets[:-1]
    blocks_per_leaf = (counts + as_index(k - 1)) // as_index(k)
    block_offsets = jnp.concatenate(
        [
            jnp.zeros((1,), dtype=INDEX_DTYPE),
            jnp.cumsum(blocks_per_leaf, dtype=INDEX_DTYPE),
        ]
    )
    total_blocks = int(block_offsets[-1])
    if total_blocks == 0:
        return (
            jnp.zeros((0,), dtype=INDEX_DTYPE),
            jnp.zeros((0, k), dtype=INDEX_DTYPE),
            jnp.zeros((0, k), dtype=bool),
            jnp.asarray(block_offsets, dtype=INDEX_DTYPE),
        )

    block_ids = jnp.arange(total_blocks, dtype=INDEX_DTYPE)
    block_target_leaf_ids = jnp.searchsorted(
        block_offsets[1:],
        block_ids,
        side="right",
        method=searchsorted_method(),
    )
    local_block_idx = block_ids - block_offsets[block_target_leaf_ids]
    edge_start = offsets[block_target_leaf_ids] + local_block_idx * as_index(k)
    edge_stop = offsets[block_target_leaf_ids + as_index(1)]
    edge_offsets = jnp.arange(k, dtype=INDEX_DTYPE)
    edge_idx = edge_start[:, None] + edge_offsets[None, :]
    in_leaf = edge_idx < edge_stop[:, None]
    safe_edge_idx = jnp.where(in_leaf, edge_idx, 0)
    edge_valid = in_leaf & valid_pairs[safe_edge_idx]
    block_source_leaf_ids = jnp.where(
        edge_valid,
        source_leaf_ids[safe_edge_idx],
        0,
    )
    return (
        jnp.asarray(block_target_leaf_ids, dtype=INDEX_DTYPE),
        jnp.asarray(block_source_leaf_ids, dtype=INDEX_DTYPE),
        jnp.asarray(edge_valid, dtype=bool),
        jnp.asarray(block_offsets, dtype=INDEX_DTYPE),
    )


def build_large_n_target_owned_blocks_static(
    *,
    tree: Tree,
    neighbor_list: NodeNeighborList,
    block_size: int,
    max_blocks_per_leaf: int,
    check_capacity: bool = True,
) -> tuple[Array, Array, bool]:
    """Build fixed-capacity target-owned source-leaf blocks.

    Returns ``(source_leaf_ids_padded, valid_mask_padded, capacity_ok)`` where
    the first two tensors have shape ``(num_leaves, max_blocks_per_leaf,
    block_size)``. If any leaf needs more than ``max_blocks_per_leaf`` blocks,
    ``capacity_ok`` is false and callers should fall back to the dynamic
    builder.

    The point of the fixed capacity is static shapes: a ``jit``-ed evaluation
    needs the block tensors' shapes not to depend on the neighbour statistics.
    Returning ``capacity_ok=False`` rather than raising is what lets the caller
    degrade to the dynamic builder instead of failing.

    Parameters
    ----------
    tree : Tree
        Tree supplying leaf identity.
    neighbor_list : NodeNeighborList
        Neighbour list defining each target leaf's sources.
    block_size : int
        Source leaves per block.
    max_blocks_per_leaf : int
        Fixed per-leaf block capacity.
    check_capacity : bool
        Verify that no leaf needs more than ``max_blocks_per_leaf`` blocks. When
        ``False`` the check is skipped and ``capacity_ok`` comes back ``True``
        **without having been verified**, while any leaf needing more than
        ``max_blocks_per_leaf * block_size`` sources has the excess silently
        dropped -- a missing near-field contribution, not an error. Only pass
        ``False`` when capacity is already known to hold.

    Returns
    -------
    tuple[Array, Array, bool]
        ``(source_leaf_ids_padded, valid_mask_padded, capacity_ok)``. On a
        capacity failure the two tensors are zeros and ``capacity_ok`` is
        ``False``, so a caller must check it before using them.
    """

    k = int(block_size)
    max_blocks = int(max_blocks_per_leaf)
    leaf_nodes = jnp.asarray(neighbor_list.leaf_indices, dtype=INDEX_DTYPE)
    num_leaves = int(leaf_nodes.shape[0])
    if k <= 0 or max_blocks <= 0:
        return (
            jnp.zeros((num_leaves, 0, 0), dtype=INDEX_DTYPE),
            jnp.zeros((num_leaves, 0, 0), dtype=bool),
            False,
        )

    node_ranges = jnp.asarray(tree.node_ranges, dtype=INDEX_DTYPE)
    offsets = jnp.asarray(neighbor_list.offsets, dtype=INDEX_DTYPE)
    neighbors = jnp.asarray(neighbor_list.neighbors, dtype=INDEX_DTYPE)
    if num_leaves == 0:
        return (
            jnp.zeros((0, max_blocks, k), dtype=INDEX_DTYPE),
            jnp.zeros((0, max_blocks, k), dtype=bool),
            True,
        )
    if int(neighbors.shape[0]) == 0:
        # Tiny-N edge case: no neighbor edges exist yet; keep static
        # target-block layout shape-stable with all-invalid slots.
        return (
            jnp.zeros((num_leaves, max_blocks, k), dtype=INDEX_DTYPE),
            jnp.zeros((num_leaves, max_blocks, k), dtype=bool),
            True,
        )

    counts = offsets[1:] - offsets[:-1]
    if bool(check_capacity):
        max_count = int(jnp.max(counts)) if int(counts.shape[0]) > 0 else 0
        if max_count > max_blocks * k:
            return (
                jnp.zeros((num_leaves, max_blocks, k), dtype=INDEX_DTYPE),
                jnp.zeros((num_leaves, max_blocks, k), dtype=bool),
                False,
            )

    total_nodes = int(node_ranges.shape[0])
    leaf_lookup = jnp.full((total_nodes,), -1, dtype=INDEX_DTYPE)
    leaf_lookup = leaf_lookup.at[leaf_nodes].set(
        jnp.arange(num_leaves, dtype=INDEX_DTYPE)
    )

    block_offsets = jnp.arange(max_blocks, dtype=INDEX_DTYPE)
    slot_offsets = jnp.arange(k, dtype=INDEX_DTYPE)
    edge_idx = (
        offsets[:-1, None, None]
        + block_offsets[None, :, None] * as_index(k)
        + slot_offsets[None, None, :]
    )
    edge_stop = offsets[1:, None, None]
    in_leaf = edge_idx < edge_stop
    safe_edge_idx = jnp.where(in_leaf, edge_idx, 0)
    source_leaf_ids = leaf_lookup[neighbors[safe_edge_idx]]
    valid_mask = in_leaf & (source_leaf_ids >= 0)
    return (
        jnp.where(valid_mask, source_leaf_ids, 0).astype(INDEX_DTYPE),
        jnp.asarray(valid_mask, dtype=bool),
        True,
    )


def build_large_n_nearfield_precompute(
    *,
    tree: Tree,
    neighbor_list: NodeNeighborList,
    leaf_particle_indices: Array,
    leaf_particle_mask: Array,
    execution_config: LargeNExecutionConfig,
) -> NearfieldPrecomputeArtifacts:
    """Build only the near-field artifacts needed by the large-N path.

    Deliberately narrower than the general near-field precompute: the large-N
    lane's whole purpose is to not materialise artifacts it will not read.

    Parameters
    ----------
    tree : Tree
        Tree being prepared.
    neighbor_list : NodeNeighborList
        Near-field neighbour list.
    leaf_particle_indices : Array
        ``(num_leaves, max_leaf_size)`` particle membership.
    leaf_particle_mask : Array
        Occupancy mask of the same shape.
    execution_config : LargeNExecutionConfig
        Resolved policy from :func:`resolve_large_n_execution_config`.

    Returns
    -------
    NearfieldPrecomputeArtifacts
        Only the artifacts the large-N lane consumes.

    Raises
    ------
    RuntimeError
        If the engine is not in ``nearfield_mode='bucketed'``. A RuntimeError
        rather than a ValueError because reaching here in another mode is a
        wiring fault, not bad user input.
    """

    if str(execution_config.nearfield_mode).strip().lower() != "bucketed":
        raise RuntimeError(
            "large_n nearfield precompute requires nearfield_mode='bucketed'"
        )

    if (not bool(execution_config.retain_pair_vectors)) and (
        not bool(execution_config.precompute_scatter)
    ):
        # Minimum-memory large-N runs do not benefit from retaining explicit
        # leaf-pair vectors when we are also skipping scatter-schedule
        # precomputation; the kernel can derive the edge order on demand.
        return NearfieldPrecomputeArtifacts(
            target_leaf_ids=None,
            source_leaf_ids=None,
            valid_pairs=None,
            chunk_sort_indices=None,
            chunk_group_ids=None,
            chunk_unique_indices=None,
        )

    target_leaf_ids, source_leaf_ids, valid_pairs = prepare_leaf_neighbor_pairs(
        jnp.asarray(tree.node_ranges, dtype=INDEX_DTYPE),
        jnp.asarray(neighbor_list.leaf_indices, dtype=INDEX_DTYPE),
        jnp.asarray(neighbor_list.offsets, dtype=INDEX_DTYPE),
        jnp.asarray(neighbor_list.neighbors, dtype=INDEX_DTYPE),
        sort_by_source=False,
    )

    chunk_sort_indices = None
    chunk_group_ids = None
    chunk_unique_indices = None
    if bool(execution_config.precompute_scatter):
        (
            chunk_sort_indices,
            chunk_group_ids,
            chunk_unique_indices,
        ) = prepare_bucketed_scatter_schedules_from_groups(
            leaf_particle_indices,
            leaf_particle_mask,
            target_leaf_ids,
            valid_pairs,
            edge_chunk_size=int(execution_config.nearfield_edge_chunk_size),
        )

    return NearfieldPrecomputeArtifacts(
        target_leaf_ids=(
            target_leaf_ids if bool(execution_config.retain_pair_vectors) else None
        ),
        source_leaf_ids=(
            source_leaf_ids if bool(execution_config.retain_pair_vectors) else None
        ),
        valid_pairs=(
            valid_pairs if bool(execution_config.retain_pair_vectors) else None
        ),
        chunk_sort_indices=chunk_sort_indices,
        chunk_group_ids=chunk_group_ids,
        chunk_unique_indices=chunk_unique_indices,
    )


@jax.named_scope("fmm_near")
def evaluate_large_n_nearfield_fast_lane(
    fmm: "FMMEngine",
    state: LargeNPreparedState,
    *,
    return_potential: bool,
    positions_sorted: Any = None,
    masses_sorted: Any = None,
    differentiable: bool = False,
    return_force_scale: bool = False,
    G: Optional[Union[float, Array]] = None,
    softening_sq: Optional[Union[float, Array]] = None,
) -> Any:
    """Evaluate the radix fast-lane nearfield path (payload-driven).

    ``positions_sorted`` / ``masses_sorted`` override the prepared state's frozen
    arrays so a gradient path can evaluate at LIVE inputs on a frozen topology;
    both default to the state's own arrays, so production callers are unaffected.
    ``differentiable`` routes the fused Pallas lanes through their ``custom_vjp``
    wrappers (``pallas_call`` itself has no autodiff rule).

    Parameters
    ----------
    fmm : FMMEngine
        The engine, typed loosely to avoid the ARCHITECTURE §8 import cycle.
    state : LargeNPreparedState
        Prepared state carrying the frozen topology and the radix payload.
    return_potential : bool
        Also return potentials alongside accelerations.
    positions_sorted : Any
        Live positions overriding the state's frozen ones; ``None`` uses the
        state's.
    masses_sorted : Any
        Live masses, same convention.
    differentiable : bool
        Route the Pallas lanes through their ``custom_vjp`` wrappers. Required
        for a gradient; ``pallas_call`` alone has no autodiff rule, so leaving
        this ``False`` under ``jax.grad`` fails rather than silently
        approximating.

    return_force_scale : bool
        Return ``(acc, f_near)`` with eq (16b)'s near-field force scale per sorted
        particle (the CSR direct kernel's fourth lane) for the fused lane's
        per-step ``dehnen_error`` threshold. The overflow additions below are
        acceleration only, so their pairs are missing from ``f_near``: the scale
        errs low, i.e. the criterion stricter, never looser. Accelerations only.
    G : Optional[Union[float, Array]]
        The gravitational constant, overriding the engine's: a Python float is a
        compile-time literal, an array may be traced (the fused lane's traced force
        parameters). ``None`` takes ``fmm.G``.
    softening_sq : Optional[Union[float, Array]]
        The softening squared, overriding the engine's, likewise. ``None`` squares
        ``fmm.softening``. A potential off the fused Pallas lane (the generic
        path) takes a Python float only.

    Returns
    -------
    Any
        Accelerations, or ``(accelerations, potentials)`` when
        ``return_potential`` is set.

    Raises
    ------
    RuntimeError
        If the prepared state carries no ``radix_fast_payload``. A wiring fault
        rather than user input, as above.
    ValueError
        If both ``return_potential`` and ``return_force_scale`` are set: they
        share the near-field kernel's fourth lane.
    NotImplementedError
        If an array ``softening_sq`` comes with a potential the generic path
        evaluates.
    """

    if bool(return_potential) and bool(return_force_scale):
        raise ValueError("return_potential and return_force_scale are exclusive")
    # the engine's own parameters unless overridden (the fused lane's force params)
    g_value = getattr(fmm, "G") if G is None else G
    softening_combine = getattr(fmm, "softening_combine", None)
    use_pallas = bool(getattr(fmm, "use_pallas", False))
    # Resolve once: every read below goes through these, never through the state,
    # so a live-input gradient evaluation cannot silently pick up frozen arrays
    # for part of the near field (which would be a subtly wrong gradient).
    live_positions = (
        state.positions_sorted if positions_sorted is None else positions_sorted
    )
    live_masses = state.masses_sorted if masses_sorted is None else masses_sorted
    if softening_sq is not None:
        base_softening: Union[float, Array] = 0.0
        soft_kw: dict[str, Any] = {"softening_sq": softening_sq}
    elif state.softening_sorted is not None:
        base_softening = state.softening_sorted
        soft_kw = {}
    elif is_per_particle_softening(getattr(fmm, "softening")):
        base_softening = jnp.asarray(
            getattr(fmm, "softening"), dtype=live_positions.dtype
        )[jnp.asarray(state.tree.particle_indices, dtype=INDEX_DTYPE)]
        soft_kw = {}
    else:
        base_softening = float(getattr(fmm, "softening"))
        soft_kw = {}

    if bool(return_potential):
        # Fused Pallas potential fast lane: only for the clean case with no
        # overflow / target-block payloads (their potential is not accumulated
        # on the fast lane). Otherwise delegate to the canonical generic path.
        overflow_payload_pot = getattr(state, "radix_overflow_payload", None)
        has_target_block_pot = (
            state.nearfield_target_block_source_leaf_ids is not None
            and int(state.nearfield_target_block_source_leaf_ids.size) > 0
        )
        if (
            use_pallas
            and state.radix_fast_payload is not None
            and (overflow_payload_pot is None and not has_target_block_pot)
        ):
            from jaccpot.pallas.nearfield_fused_leaf import (
                pallas_nearfield_fused_supported,
            )

            # interpret mode reaches the kernels as the acceleration lane does
            interpret = env_flag("JACCPOT_NEARFIELD_PALLAS_INTERPRET", False)
            if interpret or pallas_nearfield_fused_supported():
                diag_mode_pot = normalize_large_n_nearfield_diag_mode()
                if diag_mode_pot == "zero":
                    zeros_acc = jnp.zeros_like(live_positions)
                    zeros_pot = jnp.zeros(
                        live_positions.shape[:1],
                        dtype=live_positions.dtype,
                    )
                    return zeros_acc, zeros_pot
                # the leaf ranges select the CSR lane's direct kernel (the
                # production near field; its fourth lane is the potential, the
                # diagonal excluded), as on the acceleration lane below
                return compute_leaf_p2p_accelerations_radix_fast_lane(
                    positions_sorted=live_positions,
                    masses_sorted=live_masses,
                    payload=state.radix_fast_payload,
                    G=g_value,
                    softening=base_softening,
                    **soft_kw,
                    softening_kernel=getattr(fmm, "softening_kernel", None),
                    softening_combine=softening_combine,
                    return_potential=True,
                    use_pallas=True,
                    neighbor_list=state.neighbor_list,
                    leaf_ranges=(
                        None
                        if state.neighbor_list is None
                        else jnp.asarray(state.tree.node_ranges)[
                            jnp.asarray(state.neighbor_list.leaf_indices)
                        ]
                    ),
                )

        # Keep potential compatibility by delegating to canonical generic
        # nearfield when the fused Pallas path is unavailable.
        generic_softening: Union[float, Array] = base_softening
        if softening_sq is not None:
            if isinstance(softening_sq, Real):
                generic_softening = math.sqrt(float(softening_sq))
            elif is_per_particle_softening(softening_sq):
                generic_softening = jnp.sqrt(
                    jnp.maximum(
                        jnp.asarray(softening_sq, dtype=live_positions.dtype), 0.0
                    )
                )
            else:
                raise NotImplementedError(
                    "an array softening_sq reaches the near-field potential on the "
                    "fused Pallas lane only; the generic lane squares a Python "
                    "float softening length"
                )
        has_leaf_groups = int(state.nearfield_leaf_particle_indices.size) > 0
        leaf_particle_indices_override = (
            state.nearfield_leaf_particle_indices if has_leaf_groups else None
        )
        leaf_particle_mask_override = (
            state.nearfield_leaf_particle_mask if has_leaf_groups else None
        )
        return compute_leaf_p2p_accelerations(
            state.tree,
            state.neighbor_list,
            live_positions,
            live_masses,
            G=g_value,
            softening=generic_softening,
            softening_kernel=getattr(fmm, "softening_kernel", None),
            softening_combine=softening_combine,
            max_leaf_size=int(state.max_leaf_size),
            return_potential=True,
            nearfield_mode=str(state.nearfield_mode),
            edge_chunk_size=int(state.nearfield_edge_chunk_size),
            precomputed_target_leaf_ids=state.nearfield_target_leaf_ids,
            precomputed_source_leaf_ids=state.nearfield_source_leaf_ids,
            precomputed_valid_pairs=state.nearfield_valid_pairs,
            precomputed_chunk_sort_indices=state.nearfield_chunk_sort_indices,
            precomputed_chunk_group_ids=state.nearfield_chunk_group_ids,
            precomputed_chunk_unique_indices=state.nearfield_chunk_unique_indices,
            leaf_particle_indices_override=leaf_particle_indices_override,
            leaf_particle_mask_override=leaf_particle_mask_override,
        )

    diag_mode = normalize_large_n_nearfield_diag_mode()

    def _with_scale(acc: Any, scale: Any) -> Any:
        return (acc, scale) if return_force_scale else acc

    if diag_mode == "zero":
        zero = jnp.zeros_like(live_positions)
        return _with_scale(zero, zero[:, 0])

    if state.radix_fast_payload is None:
        raise RuntimeError(
            "radix fast-lane evaluate requires radix_fast_payload to be present"
        )

    near_acc = jnp.zeros_like(live_positions)
    near_scale = jnp.zeros_like(live_positions[:, 0])
    if diag_mode != "overflow_only":
        near_out = compute_leaf_p2p_accelerations_radix_fast_lane(
            positions_sorted=live_positions,
            masses_sorted=live_masses,
            payload=state.radix_fast_payload,
            G=g_value,
            softening=base_softening,
            **soft_kw,
            softening_kernel=getattr(fmm, "softening_kernel", None),
            softening_combine=softening_combine,
            return_potential=False,
            use_pallas=use_pallas,
            differentiable=differentiable,
            neighbor_list=state.neighbor_list,
            leaf_ranges=(
                None
                if state.neighbor_list is None
                else jnp.asarray(state.tree.node_ranges)[
                    jnp.asarray(state.neighbor_list.leaf_indices)
                ]
            ),
            return_force_scale=bool(return_force_scale),
        )
        if return_force_scale:
            near_acc, near_scale = near_out
        else:
            near_acc = near_out
    overflow_payload = getattr(state, "radix_overflow_payload", None)
    if overflow_payload is not None and diag_mode in ("full", "overflow_only"):
        overflow_payload_acc = compute_leaf_p2p_accelerations_radix_payload_pairs_only(
            positions_sorted=live_positions,
            masses_sorted=live_masses,
            payload=overflow_payload,
            G=g_value,
            softening=base_softening,
            **soft_kw,
            softening_kernel=getattr(fmm, "softening_kernel", None),
            softening_combine=softening_combine,
            use_pallas=use_pallas,
        )
        return _with_scale(near_acc + overflow_payload_acc, near_scale)

    if (
        state.nearfield_target_block_offsets is None
        or state.nearfield_target_block_leaf_ids is None
        or state.nearfield_target_block_source_leaf_ids is None
        or state.nearfield_target_block_valid_mask is None
        or int(state.nearfield_target_block_source_leaf_ids.size) == 0
        or diag_mode not in ("full", "overflow_only")
    ):
        return _with_scale(near_acc, near_scale)

    overflow_acc = compute_leaf_p2p_accelerations_target_block_pairs_only(
        live_positions,
        live_masses,
        state.nearfield_leaf_particle_indices,
        state.nearfield_leaf_particle_mask,
        state.nearfield_target_block_offsets,
        state.nearfield_target_block_leaf_ids,
        state.nearfield_target_block_source_leaf_ids,
        state.nearfield_target_block_valid_mask,
        G=g_value,
        softening=base_softening,
        **soft_kw,
        softening_kernel=getattr(fmm, "softening_kernel", None),
        softening_combine=softening_combine,
        target_leaf_batch_size=int(state.nearfield_target_leaf_batch_size),
        target_block_tile_size=int(state.nearfield_target_block_tile_size),
        target_block_tile_scan_unroll=int(
            state.nearfield_target_block_tile_scan_unroll
        ),
        target_block_batch_scan_unroll=int(
            state.nearfield_target_block_batch_scan_unroll
        ),
        target_block_overflow_fast_max_blocks=int(
            state.nearfield_target_block_overflow_fast_max_blocks
        ),
    )
    return _with_scale(near_acc + overflow_acc, near_scale)
