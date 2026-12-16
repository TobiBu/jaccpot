"""Fused leaf-major near-field P2P kernel.

The pure-JAX radix fast lane evaluates cross-leaf particle-particle
contributions by materializing, per source-slot tile, a dense ``W_t x W_s``
distance matrix that XLA writes to HBM.  On GPU this is memory-bound: profiling
shows ~2,500 tiny (~1-2 us) kernels per step at ~7% of FLOP peak.

This module provides a fused alternative.  One Pallas program handles a single
*target leaf* (a vector of ``W_t`` target particles) and streams that leaf's
flattened source particles in a ``fori_loop``, accumulating acceleration and
potential in registers.  The ``W_t x W_s`` products live in registers/SRAM and
never touch HBM.  Output is leaf-major ``(num_leaves, W_t, 4)`` (acceleration in
lanes ``0:3``, potential in lane ``3``) so the caller can reuse the existing
scatter helpers unchanged.

The kernel computes cross-leaf pairs only; the intra-leaf ``i == j`` self term
stays on its separate path in ``near_field.py`` (source slots never contain the
target's own leaf), so no in-kernel diagonal exclusion is needed.  Invalid /
padded sources and target lanes contribute exactly ``0`` via masking, matching
the pure-JAX reference ``_pair_contributions_batched``.
"""

from __future__ import annotations

from functools import partial
from typing import Any, Optional

import jax
import jax.numpy as jnp
from beartype import beartype
from jax import lax
from jaxtyping import Array, Bool, Float, Int, jaxtyped

from jaccpot.pallas._compat import KernelRef
from jaccpot.softening import (
    combine_pair_softening_params,
    masked_pair_factors,
    per_particle_softening_params_from_sq,
    resolve_softening_combine,
    resolve_softening_kernel,
    softening_params_from_sq,
)

try:
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plgpu
except Exception:  # pragma: no cover - import is environment-dependent
    pl = None
    plgpu = None


# Acceleration (3) + potential (1) packed into a width-4 output lane.
_OUT_WIDTH = 4
# Default target-subtile (vector width per program). 32 gives the best A100
# occupancy in benchmarks; the effective value is clamped to a power of two
# not exceeding the leaf width (Triton requires power-of-two array sizes).
_DEFAULT_TARGET_SUBTILE = 32


def _pow2_floor(x: int) -> int:
    """Largest power of two <= x (>= 1).

    Parameters
    ----------
    x : int
        Requested width; values <= 1 clamp to 1.

    Returns
    -------
    int
        ``x`` rounded DOWN to a power of two. Down, not up, because this sizes a
        subtile that must not exceed the leaf width.
    """
    x = int(x)
    if x <= 1:
        return 1
    return 1 << (x.bit_length() - 1)


def _resolve_subtile(target_subtile: int | None, leaf_width: int) -> int:
    """Resolve the target-subtile vector width to a power of two <= leaf_width.

    Parameters
    ----------
    target_subtile : int | None
        Requested subtile width, or None/0 to take ``_DEFAULT_TARGET_SUBTILE``.
    leaf_width : int
        Targets per leaf. The result never exceeds it, so a small leaf is never
        padded up to a larger tile.

    Returns
    -------
    int
        A power of two in ``[1, leaf_width]``. Triton requires power-of-two array
        sizes, which is the whole reason this rounding exists.
    """
    bt = int(target_subtile) if target_subtile else _DEFAULT_TARGET_SUBTILE
    bt = max(1, min(bt, int(leaf_width)))
    return _pow2_floor(bt)


# Positions are padded to width 4 for aligned vector loads.
_POS_WIDTH = 4


# Why a shape disagreement between these operands is a WRONG NUMBER and not an error,
# stated once and quoted into every message below. Measured 2026-09-07 by
# `bench/annotation_pilot.py`: 9 of the 20 silent acceptances in that pass were this,
# all of them in this file.
_WHY_MUTUAL = (
    "The grid is derived from ONE array's shape and every other operand is indexed "
    "with the same block index, so an operand that disagrees is read OUT OF BOUNDS -- "
    "and JAX clamps an out-of-bounds index rather than raising, which turns a shape "
    "mistake into a plausible wrong answer instead of an error."
)


def _require_shape(
    name: str,
    array: Array,
    expected: tuple[int, ...],
    because: str = _WHY_MUTUAL,
) -> None:
    """Refuse an operand whose shape disagrees with the one the grid was derived from.

    Parameters
    ----------
    name : str
        Parameter name, so the message names the argument the caller passed.
    array : Array
        The operand to check.
    expected : tuple[int, ...]
        The shape implied by the arrays the grid dimensions were read from.
    because : str
        Why a disagreement matters, appended to the message. Defaults to
        ``_WHY_MUTUAL``, which is the reason for every caller in this module.

    Raises
    ------
    ValueError
        If ``array``'s shape is not ``expected``.
    """
    got = tuple(int(d) for d in array.shape)
    if got != tuple(expected):
        raise ValueError(
            f"{name} must have shape {tuple(expected)}, got {got}. {because}"
        )


def pallas_nearfield_fused_supported() -> bool:
    """Return whether the active accelerator can run the fused leaf kernel.

    Returns
    -------
    bool
        True only on an Ampere-or-later GPU with Pallas and its Triton backend
        importable. Failures in device discovery return False rather than raising,
        since this is called to choose a lane.
    """

    if pl is None or plgpu is None:
        return False
    if jax.default_backend() != "gpu":
        return False
    try:
        device = jax.devices()[0]
    except Exception:  # pragma: no cover - backend discovery is environment-dependent
        return False

    compute_capability = getattr(device, "compute_capability", None)
    if compute_capability is None:
        return False
    return float(compute_capability) >= 8.0


@partial(jax.jit, static_argnames=("softening_kernel", "softening_combine"))
def nearfield_fused_leaf_jax(
    target_positions: Array,
    target_mask: Array,
    source_positions: Array,
    source_masses: Array,
    source_mask: Array,
    *,
    softening_sq: Array,
    softening_kernel: Optional[str] = None,
    target_softening_sq: Optional[Array] = None,
    source_softening_sq: Optional[Array] = None,
    softening_combine: Optional[str] = None,
    G: Array,
) -> Array:
    """Reference leaf-major fused near-field update in pure JAX.

    The pure-JAX counterpart of :func:`nearfield_fused_leaf_pallas`, and the
    reference that path is checked against; the kernel is an execution
    accelerator only.

    Parameters
    ----------
    target_positions : Array
        ``[num_leaves, W_t, 3]`` leaf-major target positions.
    target_mask : Array
        ``[num_leaves, W_t]`` boolean validity of each target lane.
    source_positions : Array
        ``[num_leaves, K, 3]`` flattened source positions for each target leaf
        (``K = num_source_slots * W_s``).
    source_masses : Array
        ``[num_leaves, K]`` flattened source masses.
    source_mask : Array
        ``[num_leaves, K]`` boolean validity of each flattened source.
    softening_sq : Array
        Scalar *squared* Plummer softening, added to every squared separation.
    softening_kernel : Optional[str]
        The pair kernel (:mod:`jaccpot.softening`); ``None`` gives the default.
    G : Array
        Scalar gravitational constant, applied as a plain multiplier.

    Returns
    -------
    Array
        ``[num_leaves, W_t, 4]`` with acceleration in lanes ``0:3`` and
        potential in lane ``3``.

    Notes
    -----
    Differentiable in the positions, ``source_masses``, ``softening_sq`` and
    ``G``; the masks are boolean and carry no gradient.

    Masked pairs use the double-``where`` idiom: the squared distance is replaced
    by 1 *before* ``rsqrt`` and the result masked to 0 after. Both halves are
    needed -- masking only the output still evaluates ``rsqrt(0) = inf`` on the
    padded lanes, and the reverse pass then propagates ``inf * 0 = NaN``. Do not
    "simplify" this to a single ``where``.

    With ``softening_sq == 0`` a coincident valid pair is still singular; the
    guard covers padding, not physics.
    """

    diff = target_positions[:, :, None, :] - source_positions[:, None, :, :]
    r2 = jnp.sum(diff * diff, axis=-1)
    pair_mask = target_mask[:, :, None] & source_mask[:, None, :]

    if target_softening_sq is not None and source_softening_sq is not None:
        combine_rule = resolve_softening_combine(softening_combine)
        tgt_sp = per_particle_softening_params_from_sq(
            softening_kernel, target_softening_sq, combine=combine_rule, dtype=r2.dtype
        )
        src_sp = per_particle_softening_params_from_sq(
            softening_kernel, source_softening_sq, combine=combine_rule, dtype=r2.dtype
        )
        params = combine_pair_softening_params(
            tgt_sp[:, :, None, 0],
            tgt_sp[:, :, None, 1],
            src_sp[:, None, :, 0],
            src_sp[:, None, :, 1],
            softening_kernel,
            combine_rule,
        )
    else:
        params = softening_params_from_sq(softening_kernel, softening_sq, r2.dtype)
    inv_dist3, inv_r, _ = masked_pair_factors(
        r2, pair_mask, params, softening_kernel, potential=True
    )

    weighted = inv_dist3 * source_masses[:, None, :]
    accels = -G * jnp.sum(weighted[..., None] * diff, axis=2)
    accels = jnp.where(target_mask[..., None], accels, 0.0)

    potentials = -G * jnp.sum(inv_r * source_masses[:, None, :], axis=2)
    potentials = jnp.where(target_mask, potentials, 0.0)

    return jnp.concatenate([accels, potentials[..., None]], axis=-1)


def _nearfield_fused_leaf_kernel(
    target_positions_ref: KernelRef,
    target_mask_ref: KernelRef,
    source_positions_ref: KernelRef,
    source_masses_ref: KernelRef,
    source_mask_ref: KernelRef,
    softening_ref: KernelRef,
    g_ref: KernelRef,
    out_ref: KernelRef,
    *,
    num_sources: int,
    softening_kernel: str = "plummer",
) -> None:
    """Fused near-field update for one target leaf (vector of W_t targets).

    One program instance per (leaf, target subtile); every ref is already narrowed to
    it. Shapes live here rather than in trailing comments so there is one source.

    Parameters
    ----------
    target_positions_ref : KernelRef
        Target coordinates, shape ``(1, W_t, _POS_WIDTH)``. Padded to width 4 for
        aligned vector loads, so lane 3 is unused.
    target_mask_ref : KernelRef
        Which of the ``W_t`` target lanes are real particles, shape ``(1, W_t)``.
    source_positions_ref : KernelRef
        Source coordinates, shape ``(1, K, _POS_WIDTH)``.
    source_masses_ref : KernelRef
        Source masses, shape ``(1, K)``.
    source_mask_ref : KernelRef
        Which source lanes are real, shape ``(1, K)``. Padding is masked out of the
        accumulation rather than skipped, keeping the trip count static.
    softening_ref : KernelRef
        Squared softening length, shape ``(1,)``. Pre-squared by the caller so the
        kernel adds it directly to the squared separation.
    g_ref : KernelRef
        Gravitational constant, shape ``(1,)``.
    out_ref : KernelRef
        **Output**, shape ``(1, W_t, _OUT_WIDTH)``: acceleration in lanes 0:3 and
        potential in lane 3.
    num_sources : int
        Source lane count. Static, since it is the reduction trip count.

    softening_kernel : str
        The pair kernel, static (:mod:`jaccpot.softening`).

    Returns
    -------
    None
        The result is the write to ``out_ref``.
    """

    tvalid = target_mask_ref[0, :]  # (W_t,)
    tx = target_positions_ref[0, :, 0]
    ty = target_positions_ref[0, :, 1]
    tz = target_positions_ref[0, :, 2]
    soft = (softening_ref[0], softening_ref[1])
    g_value = g_ref[0]

    zero = jnp.zeros_like(tx)
    acc0 = (zero, zero, zero, zero)

    def _body(k, acc):
        acc_x, acc_y, acc_z, acc_p = acc
        svalid = source_mask_ref[0, k]  # scalar
        sx = source_positions_ref[0, k, 0]
        sy = source_positions_ref[0, k, 1]
        sz = source_positions_ref[0, k, 2]
        sm = source_masses_ref[0, k]

        dx = tx - sx
        dy = ty - sy
        dz = tz - sz
        r2 = dx * dx + dy * dy + dz * dz
        active = tvalid & svalid  # (W_t,), broadcast scalar svalid
        inv_dist3, inv_r, _ = masked_pair_factors(  # 0 where inactive
            r2, active, soft, softening_kernel, potential=True
        )

        scale = -g_value * inv_dist3 * sm
        acc_x = acc_x + scale * dx
        acc_y = acc_y + scale * dy
        acc_z = acc_z + scale * dz
        acc_p = acc_p - g_value * inv_r * sm
        return (acc_x, acc_y, acc_z, acc_p)

    acc_x, acc_y, acc_z, acc_p = lax.fori_loop(0, num_sources, _body, acc0)

    out_ref[0, :, 0] = jnp.where(tvalid, acc_x, zero)
    out_ref[0, :, 1] = jnp.where(tvalid, acc_y, zero)
    out_ref[0, :, 2] = jnp.where(tvalid, acc_z, zero)
    out_ref[0, :, 3] = jnp.where(tvalid, acc_p, zero)


def _nearfield_fused_leaf_per_particle_kernel(
    target_positions_ref: KernelRef,
    target_mask_ref: KernelRef,
    source_positions_ref: KernelRef,
    source_masses_ref: KernelRef,
    source_mask_ref: KernelRef,
    target_soft_ref: KernelRef,
    source_soft_ref: KernelRef,
    g_ref: KernelRef,
    out_ref: KernelRef,
    *,
    num_sources: int,
    softening_kernel: str = "plummer",
    softening_combine: str = "max",
) -> None:
    tvalid = target_mask_ref[0, :]
    tx = target_positions_ref[0, :, 0]
    ty = target_positions_ref[0, :, 1]
    tz = target_positions_ref[0, :, 2]
    ts0 = target_soft_ref[0, :, 0]
    ts1 = target_soft_ref[0, :, 1]
    g_value = g_ref[0]

    zero = jnp.zeros_like(tx)
    acc0 = (zero, zero, zero, zero)

    def _body(k, acc):
        acc_x, acc_y, acc_z, acc_p = acc
        svalid = source_mask_ref[0, k]
        sx = source_positions_ref[0, k, 0]
        sy = source_positions_ref[0, k, 1]
        sz = source_positions_ref[0, k, 2]
        sm = source_masses_ref[0, k]
        ss0 = source_soft_ref[0, k, 0]
        ss1 = source_soft_ref[0, k, 1]

        dx = tx - sx
        dy = ty - sy
        dz = tz - sz
        r2 = dx * dx + dy * dy + dz * dz
        active = tvalid & svalid
        pair_soft = combine_pair_softening_params(
            ts0, ts1, ss0, ss1, softening_kernel, softening_combine
        )
        inv_dist3, inv_r, _ = masked_pair_factors(
            r2, active, pair_soft, softening_kernel, potential=True
        )
        scale = -g_value * inv_dist3 * sm
        return (
            acc_x + scale * dx,
            acc_y + scale * dy,
            acc_z + scale * dz,
            acc_p - g_value * inv_r * sm,
        )

    acc_x, acc_y, acc_z, acc_p = lax.fori_loop(0, num_sources, _body, acc0)
    out_ref[0, :, 0] = jnp.where(tvalid, acc_x, zero)
    out_ref[0, :, 1] = jnp.where(tvalid, acc_y, zero)
    out_ref[0, :, 2] = jnp.where(tvalid, acc_z, zero)
    out_ref[0, :, 3] = jnp.where(tvalid, acc_p, zero)


# WHY EVERY `*_positions` HERE STAYS BARE WHILE THE ARRAYS BESIDE IT DO NOT.
#
# The bodies below already validate the position arrays, and better than an annotation
# would: `target_positions must have shape (num_leaves, W_t, 3)` names the parameter and
# says what was wanted. A decorator runs BEFORE the body, so shaping them would replace
# those messages with a generic `TypeCheckError` and make the checks dead code -- the trap
# STYLE_GUIDE checklist item 13 exists for, and the one that cost
# `compute_node_force_scale_from_sorted_magnitudes` an annotation in #310.
#
# What those checks do NOT cover is everything else: they test rank and the trailing 3 of
# the positions, and say nothing about the masks, masses, ids and validity arrays that must
# agree with them slot for slot. That is precisely where this module's real defect lived --
# #297, where the DECOUPLED lane's source pool had a different width from the target block
# and the kernel read the surplus out of bounds, silently. The annotations below are those
# parallel arrays.
#
# The axes come from the 2026-09-04 recording, and two of them are kept apart deliberately:
#
#   nearfield_leafpair_pallas       leaf_mask/leaf_masses (4, 8)  source_leaf_ids (4, 3)
#                                   -> `leaves w` and `leaves srcslots`, second axis free
#   ..._pallas_decoupled            source_mask (4, 8) beside target_mask (3, 8)
#                                   -> `srcleaves` is NOT `leaves`; the decoupled lane's
#                                      whole point is a separate source pool, and the
#                                      recording shows the two leading extents differing
#
# The decoupled source side uses `sw`, NOT the target's `w`, and that correction came from a
# test failure rather than from reading the code. #297's own `ValueError` -- "source_positions
# must have the same leaf width as target_positions ... a narrower pool reads out of bounds
# and a wider one silently drops the surplus columns" -- is the better message for a width
# mismatch, and it fires on `source_positions`, which stays bare. Tying `source_masses` and
# `source_mask` to `w` made them fail FIRST on a consistently-narrow pool, preempting it:
# checklist item 13 one step removed, through a sibling rather than the parameter itself.
# `sw` ties them to each other and leaves #297's guard in front. 4.3 already defines `sw` as
# exactly this: the decoupled lane's source-pool width, which is not the target block's `w`.
@jaxtyped(typechecker=beartype)
def nearfield_fused_leaf_pallas(
    target_positions: Array,
    target_mask: Bool[Array, "leaves w"],
    source_positions: Array,
    source_masses: Float[Array, "srcleaves srcslots"],
    source_mask: Bool[Array, "srcleaves srcslots"],
    *,
    softening_sq: Array,
    softening_kernel: Optional[str] = None,
    target_softening_sq: Optional[Array] = None,
    source_softening_sq: Optional[Array] = None,
    softening_combine: Optional[str] = None,
    G: Array,
    num_warps: int | None = None,
    num_stages: int = 1,
    target_subtile: int | None = None,
    interpret: bool = False,
) -> Array:
    """Fused leaf-major near-field update with Pallas.

    See :func:`nearfield_fused_leaf_jax` for the argument/return contract.

    ``target_subtile`` splits each leaf's ``W_t`` targets into subtiles handled
    by separate programs, raising the grid size from ``num_leaves`` to
    ``num_leaves * ceil(W_t / target_subtile)``. This is the primary occupancy
    knob: with large leaves (e.g. ``W_t=256``) a per-leaf grid launches too few
    programs to fill the SMs. Sources are shared across a leaf's subtiles (same
    source block), so L2 reuse is preserved.

    Parameters
    ----------
    target_positions : Array
        Target coordinates per leaf, shape ``(num_leaves, W_t, 3)``.
    target_mask : Bool[Array, 'leaves w']
        Which target slots hold real particles, shape ``(num_leaves, W_t)``.
    source_positions : Array
        Source coordinates per leaf-slot, shape ``(num_leaves, K, 3)``.
    source_masses : Float[Array, 'srcleaves srcslots']
        Source masses, shape ``(num_leaves, K)``.
    source_mask : Bool[Array, 'srcleaves srcslots']
        Which source slots are real, shape ``(num_leaves, K)``.
    softening_sq : Array
        Scalar squared softening length -- squared by the caller, not here.
    softening_kernel : Optional[str]
        The pair kernel (:mod:`jaccpot.softening`); ``None`` gives the default.
    G : Array
        Scalar gravitational constant.
    num_warps : int | None
        Triton launch parameter; None lets the backend choose.
    num_stages : int
        Triton pipelining depth.
    target_subtile : int | None
        Targets per program. The primary occupancy knob -- see
        :func:`nearfield_fused_leaf_pallas`.
    interpret : bool
        Run under Pallas interpret mode (CPU semantics, no lowering).

    Returns
    -------
    Array
        Shape ``(num_leaves, W_t, _OUT_WIDTH)``: acceleration in lanes 0:3, potential
        in lane 3.

    Raises
    ------
    RuntimeError
        If Pallas or its Triton backend could not be imported.
    ValueError
        If the input shapes are mutually inconsistent.
    """

    if pl is None or plgpu is None:
        raise RuntimeError("jax.experimental.pallas is not available")

    target_positions = jnp.asarray(target_positions)
    dtype = target_positions.dtype
    source_positions = jnp.asarray(source_positions, dtype=dtype)
    target_mask = jnp.asarray(target_mask, dtype=bool)
    source_mask = jnp.asarray(source_mask, dtype=bool)
    source_masses = jnp.asarray(source_masses, dtype=dtype)
    softening_kernel = resolve_softening_kernel(softening_kernel)
    softening_sq_arr = (
        jnp.zeros((2,), dtype=dtype)
        if (target_softening_sq is not None and source_softening_sq is not None)
        else softening_params_from_sq(softening_kernel, softening_sq, dtype)
    )
    g_arr = jnp.asarray([G], dtype=dtype)

    if target_positions.ndim != 3 or target_positions.shape[-1] != 3:
        raise ValueError("target_positions must have shape (num_leaves, W_t, 3)")
    if source_positions.ndim != 3 or source_positions.shape[-1] != 3:
        raise ValueError("source_positions must have shape (num_leaves, K, 3)")

    num_leaves = int(target_positions.shape[0])
    tile_t = int(target_positions.shape[1])
    num_sources = int(source_positions.shape[1])

    # The ndim/trailing checks above are not enough: they never look at the LEADING
    # extent, so `target_mask` and the source tables could disagree with the grid and
    # be clamped into it. The annotations do not close this either -- `target_mask`
    # carries `leaves w` with a BARE `target_positions` beside it, so those axis names
    # are bound by one parameter and have nothing to disagree with.
    _require_shape("target_mask", target_mask, (num_leaves, tile_t))
    _require_shape("source_positions", source_positions, (num_leaves, num_sources, 3))
    _require_shape("source_masses", source_masses, (num_leaves, num_sources))
    _require_shape("source_mask", source_mask, (num_leaves, num_sources))

    if num_leaves == 0 or tile_t == 0 or num_sources == 0:
        return jnp.zeros((num_leaves, tile_t, _OUT_WIDTH), dtype=dtype)

    # Target-subtile size (targets handled per program). Pad W_t up to a
    # multiple of the subtile so the grid tiles evenly.
    bt = _resolve_subtile(target_subtile, tile_t)
    tile_t_pad = ((tile_t + bt - 1) // bt) * bt
    n_sub = tile_t_pad // bt
    pad_t = tile_t_pad - tile_t

    target_positions_padded = jnp.pad(
        target_positions, ((0, 0), (0, pad_t), (0, _POS_WIDTH - 3))
    )
    target_mask_padded = jnp.pad(target_mask, ((0, 0), (0, pad_t)))
    source_positions_padded = jnp.pad(
        source_positions, ((0, 0), (0, 0), (0, _POS_WIDTH - 3))
    )

    if num_warps is None:
        # One warp (32 threads) per 32 target lanes in a subtile; keep >= 1.
        num_warps = max(1, bt // 32)

    if target_softening_sq is not None and source_softening_sq is not None:
        combine_rule = resolve_softening_combine(softening_combine)
        tgt_sp = per_particle_softening_params_from_sq(
            softening_kernel, target_softening_sq, combine=combine_rule, dtype=dtype
        )
        src_sp = per_particle_softening_params_from_sq(
            softening_kernel, source_softening_sq, combine=combine_rule, dtype=dtype
        )
        if pad_t:
            tgt_sp = jnp.pad(tgt_sp, ((0, 0), (0, pad_t), (0, 0)))

        def _kernel_pp(*refs):
            return _nearfield_fused_leaf_per_particle_kernel(
                *refs,
                num_sources=num_sources,
                softening_kernel=softening_kernel,
                softening_combine=combine_rule,
            )

        kernel_pp = pl.pallas_call(
            _kernel_pp,
            out_shape=jax.ShapeDtypeStruct((num_leaves, tile_t_pad, _OUT_WIDTH), dtype),
            in_specs=[
                pl.BlockSpec((1, bt, _POS_WIDTH), lambda leaf, sub: (leaf, sub, 0)),
                pl.BlockSpec((1, bt), lambda leaf, sub: (leaf, sub)),
                pl.BlockSpec(
                    (1, num_sources, _POS_WIDTH), lambda leaf, sub: (leaf, 0, 0)
                ),
                pl.BlockSpec((1, num_sources), lambda leaf, sub: (leaf, 0)),
                pl.BlockSpec((1, num_sources), lambda leaf, sub: (leaf, 0)),
                pl.BlockSpec((1, bt, 2), lambda leaf, sub: (leaf, sub, 0)),
                pl.BlockSpec((1, num_sources, 2), lambda leaf, sub: (leaf, 0, 0)),
                pl.BlockSpec((1,), lambda leaf, sub: (0,)),
            ],
            out_specs=pl.BlockSpec(
                (1, bt, _OUT_WIDTH), lambda leaf, sub: (leaf, sub, 0)
            ),
            grid=(num_leaves, n_sub),
            compiler_params=plgpu.CompilerParams(
                num_warps=int(num_warps), num_stages=int(num_stages)
            ),
            interpret=bool(interpret),
            name=f"nearfield_fused_leaf_pps_t{bt}_k{num_sources}_{softening_kernel}_{combine_rule}",
        )
        out = kernel_pp(
            target_positions_padded,
            target_mask_padded,
            source_positions_padded,
            source_masses,
            source_mask,
            tgt_sp,
            src_sp,
            g_arr,
        )
        if pad_t:
            out = out[:, :tile_t, :]
        return out

    def _kernel(*refs):
        return _nearfield_fused_leaf_kernel(
            *refs, num_sources=num_sources, softening_kernel=softening_kernel
        )

    kernel = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((num_leaves, tile_t_pad, _OUT_WIDTH), dtype),
        in_specs=[
            pl.BlockSpec((1, bt, _POS_WIDTH), lambda leaf, sub: (leaf, sub, 0)),
            pl.BlockSpec((1, bt), lambda leaf, sub: (leaf, sub)),
            pl.BlockSpec((1, num_sources, _POS_WIDTH), lambda leaf, sub: (leaf, 0, 0)),
            pl.BlockSpec((1, num_sources), lambda leaf, sub: (leaf, 0)),
            pl.BlockSpec((1, num_sources), lambda leaf, sub: (leaf, 0)),
            pl.BlockSpec((2,), lambda leaf, sub: (0,)),
            pl.BlockSpec((1,), lambda leaf, sub: (0,)),
        ],
        out_specs=pl.BlockSpec((1, bt, _OUT_WIDTH), lambda leaf, sub: (leaf, sub, 0)),
        grid=(num_leaves, n_sub),
        compiler_params=plgpu.CompilerParams(
            num_warps=int(num_warps), num_stages=int(num_stages)
        ),
        interpret=bool(interpret),
        name=f"nearfield_fused_leaf_t{bt}_k{num_sources}",
    )
    out = kernel(
        target_positions_padded,
        target_mask_padded,
        source_positions_padded,
        source_masses,
        source_mask,
        softening_sq_arr,
        g_arr,
    )
    if pad_t:
        out = out[:, :tile_t, :]
    return out


def nearfield_fused_leaf(
    target_positions: Array,
    target_mask: Array,
    source_positions: Array,
    source_masses: Array,
    source_mask: Array,
    *,
    softening_sq: Array,
    softening_kernel: Optional[str] = None,
    G: Array,
    prefer_pallas: bool = True,
    interpret: bool = False,
    num_warps: int | None = None,
    num_stages: int = 1,
    target_subtile: int | None = None,
) -> Array:
    """Fused leaf-major near-field update using the best available backend.

    Parameters
    ----------
    target_positions : Array
        Target coordinates per leaf, shape ``(num_leaves, W_t, 3)``.
    target_mask : Array
        Which target slots hold real particles, shape ``(num_leaves, W_t)``.
    source_positions : Array
        Source coordinates per leaf-slot, shape ``(num_leaves, K, 3)``.
    source_masses : Array
        Source masses, shape ``(num_leaves, K)``.
    source_mask : Array
        Which source slots are real, shape ``(num_leaves, K)``.
    softening_sq : Array
        Scalar squared softening length -- squared by the caller, not here.
    softening_kernel : Optional[str]
        The pair kernel (:mod:`jaccpot.softening`); ``None`` gives the default.
    G : Array
        Scalar gravitational constant.
    prefer_pallas : bool
        Whether to take the Pallas lane when the hardware supports it. False pins the
        pure-JAX reference, which is how a caller compares the two.
    interpret : bool
        Run under Pallas interpret mode (CPU semantics, no lowering).
    num_warps : int | None
        Triton launch parameter; None lets the backend choose.
    num_stages : int
        Triton pipelining depth.
    target_subtile : int | None
        Targets per program. The primary occupancy knob -- see
        :func:`nearfield_fused_leaf_pallas`.

    Returns
    -------
    Array
        Shape ``(num_leaves, W_t, _OUT_WIDTH)``: acceleration in lanes 0:3, potential
        in lane 3.
    """

    use_pallas = interpret or (prefer_pallas and pallas_nearfield_fused_supported())
    if use_pallas and pl is not None:
        return nearfield_fused_leaf_pallas(
            target_positions,
            target_mask,
            source_positions,
            source_masses,
            source_mask,
            softening_sq=softening_sq,
            softening_kernel=softening_kernel,
            G=G,
            num_warps=num_warps,
            num_stages=num_stages,
            target_subtile=target_subtile,
            interpret=interpret,
        )
    return nearfield_fused_leaf_jax(
        target_positions,
        target_mask,
        source_positions,
        source_masses,
        source_mask,
        softening_sq=softening_sq,
        softening_kernel=softening_kernel,
        G=G,
    )


def nearfield_fused_leaf_backend(*, prefer_pallas: bool = True) -> str:
    """Describe which backend :func:`nearfield_fused_leaf` will use.

    Parameters
    ----------
    prefer_pallas : bool
        Whether to take Pallas when the hardware allows it; False pins the pure-JAX
        reference.

    Returns
    -------
    str
        ``"pallas"`` or ``"jax"``. Reports the decision without performing it, so a
        caller can assert on which lane ran.
    """

    if prefer_pallas and pallas_nearfield_fused_supported():
        return "pallas"
    return "jax"


# ---------------------------------------------------------------------------
# Leaf-pair kernel: consumes the compact source-*leaf-id* layout (the
# production fused near-field path). Instead of materializing a dense
# (num_leaves, num_source_slots, W_s) source-particle tensor -- which is ~99%
# padding and OOMs at large leaf sizes -- this kernel keeps sources as leaf ids
# and gathers each source leaf's W particles from ``leaf_positions`` (~N*3*4
# bytes total) inside the kernel, skipping invalid source slots via lax.cond.
# ---------------------------------------------------------------------------


@partial(
    jax.jit,
    static_argnames=(
        "softening_kernel",
        "include_self",
        "softening_combine",
    ),
)
@jaxtyped(typechecker=beartype)
def nearfield_leafpair_jax(
    leaf_positions: Array,
    leaf_masses: Float[Array, "leaves w"],
    leaf_mask: Bool[Array, "leaves w"],
    source_leaf_ids: Int[Array, "leaves srcslots"],
    source_valid: Bool[Array, "leaves srcslots"],
    *,
    softening_sq: Array,
    softening_kernel: Optional[str] = None,
    G: Array,
    include_self: bool = False,
    softening_combine: Optional[str] = None,
) -> Array:
    """Reference leaf-pair near-field update in pure JAX (dense; test-scale only).

    The pure-JAX counterpart of :func:`nearfield_leafpair_pallas`, and the
    reference that path is checked against. It materialises the full
    ``[L, W_t, S, W_s]`` pair block, which is exactly the padding blow-up the
    Pallas kernel exists to avoid, so it is usable at test scale only.

    Parameters
    ----------
    leaf_positions : Array
        ``[num_leaves, W, 3]`` leaf-major particle positions. Targets and sources
        are drawn from this same table.
    leaf_masses : Float[Array, 'leaves w']
        ``[num_leaves, W]`` per-particle masses, aligned with ``leaf_positions``.
    leaf_mask : Bool[Array, 'leaves w']
        ``[num_leaves, W]`` per-particle validity.
    source_leaf_ids : Int[Array, 'leaves srcslots']
        ``[num_leaves, S]`` neighbour source-leaf ids for each target leaf.
        Entries where ``source_valid`` is false are never read, so they may hold
        anything -- they are clamped to 0 before the gather.
    source_valid : Bool[Array, 'leaves srcslots']
        ``[num_leaves, S]`` validity of each source slot.
    softening_sq : Array
        Scalar *squared* Plummer softening, added to every squared separation.
    softening_kernel : Optional[str]
        The pair kernel (:mod:`jaccpot.softening`); ``None`` gives the default.
    G : Array
        Scalar gravitational constant, applied as a plain multiplier.
    include_self : bool
        Also add each leaf's intra-leaf term with the diagonal removed (the
        dense form of ``_self_contributions``), matching
        :func:`nearfield_leafpair_pallas` with ``include_self=True``. Default
        False keeps the historical cross-leaf-only reference.

    Raises
    ------
    ValueError
        If ``leaf_positions`` is not ``[num_leaves, W, 3]``, or if any other operand
        disagrees with it on ``num_leaves`` or ``W``.

    Returns
    -------
    Array
        ``[num_leaves, W, 4]`` leaf-major acceleration in lanes ``0:3`` and
        potential in lane ``3``.

    Notes
    -----
    Differentiable in ``leaf_positions``, ``leaf_masses``, ``softening_sq`` and
    ``G``; the masks and id arrays are integer/boolean and carry no gradient.

    Same double-``where`` requirement as :func:`nearfield_fused_leaf_jax`: the
    squared distance is replaced by 1 before ``rsqrt`` and masked to 0 after,
    because masking only the output leaves ``rsqrt(0) = inf`` on padded lanes and
    the reverse pass turns that into ``NaN``.

    **A leaf must not appear in its own ``source_leaf_ids``.** Nothing here masks
    ``i == j``: a self-pair has ``diff == 0``, which leaves the acceleration
    unchanged but adds a spurious ``-G * m_i * rsqrt(softening_sq)`` to that
    particle's potential, and at ``softening_sq == 0`` makes the acceleration
    ``inf * 0 == NaN``. The unit tests honour this by construction
    (``tests/unit/operators/test_pallas_nearfield_fused.py`` draws sources from
    ``x != i``); it is a precondition, not a check.
    """
    # The reference lane had no shape check at all, and it needs one for a reason the
    # Pallas twins do not share: a `leaf_positions` of trailing width 2 makes `accels`
    # two-wide, and the final `concatenate` with the potential then returns a 3-wide
    # result where 4 is the contract -- an acceleration missing a component, at the
    # right rank. Measured on `main`: (3, 2, 2, 3) in gave (3, 2, 3) out, silently.
    if leaf_positions.ndim != 3 or leaf_positions.shape[-1] != 3:
        raise ValueError(
            "leaf_positions must have shape (num_leaves, W, 3), got "
            f"{tuple(int(d) for d in leaf_positions.shape)}. A trailing width other "
            "than 3 propagates into the accelerations and is then concatenated with "
            "the potential, so the result keeps its rank and loses a component."
        )
    num_leaves = int(leaf_positions.shape[0])
    leaf_width = int(leaf_positions.shape[1])
    num_source_slots = int(source_leaf_ids.shape[1])
    _require_shape("leaf_masses", leaf_masses, (num_leaves, leaf_width))
    _require_shape("leaf_mask", leaf_mask, (num_leaves, leaf_width))
    _require_shape("source_leaf_ids", source_leaf_ids, (num_leaves, num_source_slots))
    _require_shape("source_valid", source_valid, (num_leaves, num_source_slots))

    safe_sids = jnp.where(source_valid, source_leaf_ids, 0)
    src_pos = leaf_positions[safe_sids]  # (L, S, W, 3)
    src_mass = leaf_masses[safe_sids]  # (L, S, W)
    src_valid = leaf_mask[safe_sids] & source_valid[:, :, None]  # (L, S, W)

    # target (L, W_t, 1, 1, 3) vs source (L, 1, S, W_s, 3)
    diff = leaf_positions[:, :, None, None, :] - src_pos[:, None, :, :, :]
    r2 = jnp.sum(diff * diff, axis=-1)  # (L, W_t, S, W_s)
    pair_mask = leaf_mask[:, :, None, None] & src_valid[:, None, :, :]
    per_particle = int(jnp.ndim(softening_sq)) == 2
    if per_particle:
        combine_rule = resolve_softening_combine(softening_combine)
        leaf_sp = per_particle_softening_params_from_sq(
            softening_kernel, softening_sq, combine=combine_rule, dtype=r2.dtype
        )
        src_sp = leaf_sp[safe_sids]  # (L, S, W, 2)
        params = combine_pair_softening_params(
            leaf_sp[:, :, None, None, 0],
            leaf_sp[:, :, None, None, 1],
            src_sp[:, None, :, :, 0],
            src_sp[:, None, :, :, 1],
            softening_kernel,
            combine_rule,
        )
    else:
        combine_rule = "max"
        leaf_sp = None
        params = softening_params_from_sq(softening_kernel, softening_sq, r2.dtype)
    inv_dist3, inv_r, _ = masked_pair_factors(
        r2, pair_mask, params, softening_kernel, potential=True
    )
    weighted = inv_dist3 * src_mass[:, None, :, :]
    accels = -G * jnp.sum(weighted[..., None] * diff, axis=(2, 3))  # (L, W_t, 3)
    potentials = -G * jnp.sum(inv_r * src_mass[:, None, :, :], axis=(2, 3))
    if include_self:
        width = int(leaf_positions.shape[1])
        identity = jnp.eye(width, dtype=bool)
        diff_s = leaf_positions[:, :, None, :] - leaf_positions[:, None, :, :]
        r2_s = jnp.sum(diff_s * diff_s, axis=-1)  # (L, W, W)
        mask_s = leaf_mask[:, :, None] & leaf_mask[:, None, :] & (~identity)
        if per_particle:
            assert leaf_sp is not None
            params_s = combine_pair_softening_params(
                leaf_sp[:, :, None, 0],
                leaf_sp[:, :, None, 1],
                leaf_sp[:, None, :, 0],
                leaf_sp[:, None, :, 1],
                softening_kernel,
                combine_rule,
            )
        else:
            params_s = params
        inv3_s, inv_r_s, _ = masked_pair_factors(
            r2_s, mask_s, params_s, softening_kernel, potential=True
        )
        weighted_s = inv3_s * leaf_masses[:, None, :]
        accels = accels - G * jnp.sum(weighted_s[..., None] * diff_s, axis=2)
        potentials = potentials - G * jnp.sum(inv_r_s * leaf_masses[:, None, :], axis=2)
    accels = jnp.where(leaf_mask[..., None], accels, 0.0)
    potentials = jnp.where(leaf_mask, potentials, 0.0)
    return jnp.concatenate([accels, potentials[..., None]], axis=-1)


_ACCUM_MODES = ("input", "wide")


def _resolve_accum_dtype(accum: str, dtype: Any) -> Any:
    """Map an accumulator mode to the dtype the kernel should accumulate in.

    Parameters
    ----------
    accum : str
        One of :data:`_ACCUM_MODES`. ``"input"`` takes the original code path
        verbatim rather than a specialisation of the widened one, so the default
        stays byte-identical.
    dtype : Any
        The kernel's input and output dtype.

    Returns
    -------
    Any
        ``None`` to accumulate in ``dtype``, or a wider dtype to accumulate in.

    Raises
    ------
    ValueError
        If ``accum`` is not a known mode.
    """

    if accum not in _ACCUM_MODES:
        raise ValueError(f"accum must be one of {_ACCUM_MODES}, got {accum!r}")
    if accum == "input" or jnp.dtype(dtype) == jnp.dtype(jnp.float64):
        return None
    return jnp.float64


def _nearfield_leafpair_kernel(
    target_positions_ref: KernelRef,
    target_mask_ref: KernelRef,
    src_table_pos_ref: KernelRef,
    src_table_mass_ref: KernelRef,
    src_table_mask_ref: KernelRef,
    source_leaf_ids_ref: KernelRef,
    source_valid_ref: KernelRef,
    softening_ref: KernelRef,
    g_ref: KernelRef,
    out_ref: KernelRef,
    *,
    num_source_slots: int,
    leaf_width: int,
    accum_dtype: Any = None,
    out_dtype: Any = None,
    include_self: bool = False,
    self_on_first_chunk_only: bool = False,
    softening_kernel: str = "plummer",
    per_particle_softening: bool = False,
    softening_combine: str = "max",
) -> None:
    """Leaf-pair near-field update for one target subtile (vector of Bt targets).

    ``out_dtype`` (chunked grid only) writes the accumulator without the final
    downcast when it equals ``accum_dtype``, so per-chunk partials keep the wide
    precision until the caller's reduce.

    The production lane. Sources arrive as leaf *ids* and are gathered inside the
    kernel from the full particle tables, which is what avoids materialising the dense
    ``(num_leaves, num_source_slots, W_s)`` tensor that is ~99% padding and OOMs at
    large leaf sizes -- see the section comment above.

    Parameters
    ----------
    target_positions_ref : KernelRef
        Target coordinates for this subtile, shape ``(1, Bt, _POS_WIDTH)``.
    target_mask_ref : KernelRef
        Which target lanes are real, shape ``(1, Bt)``.
    src_table_pos_ref : KernelRef
        FULL particle position table, shape ``(L, W, _POS_WIDTH)`` -- not narrowed to
        this program, because the gather indexes it by leaf id.
    src_table_mass_ref : KernelRef
        Full particle mass table, shape ``(L, W)``.
    src_table_mask_ref : KernelRef
        Full particle validity table, shape ``(L, W)``.
    source_leaf_ids_ref : KernelRef
        Source leaf ids for this target, shape ``(1, S)``.
    source_valid_ref : KernelRef
        Which of the ``S`` slots hold a real source leaf, shape ``(1, S)``. Invalid
        slots are skipped with ``lax.cond``, so a heavily padded slot tensor costs
        only a per-slot predicate.
    softening_ref : KernelRef
        Squared softening length, shape ``(1,)``.
    g_ref : KernelRef
        Gravitational constant, shape ``(1,)``.
    out_ref : KernelRef
        **Output**, shape ``(1, Bt, _OUT_WIDTH)``: acceleration lanes 0:3, potential
        lane 3.
    num_source_slots : int
        ``S``. Static.
    leaf_width : int
        ``W``, particles per leaf in the gather tables. Static.
    accum_dtype : Any
        Optional wider dtype for the per-target accumulator. ``None`` (default) keeps
        the historical path exactly: accumulate in the target dtype, one running
        float32 register per lane over a strictly linear loop of
        ``num_source_slots * leaf_width`` adds.

        Why widening this and nothing else is the whole fix. At 10^7 on five devices a
        target sums ~1.4e6 sources, and the net acceleration is a small residual of a
        much larger sum of terms, so the LINEAR ACCUMULATION -- not the per-term
        arithmetic -- carries the error: the accumulation term scales as
        ``sqrt(N)*eps*C`` and the per-term term as ``eps*C/sqrt(N)``, which at the
        measured cancellation factor is 2.5e-3 against 7e-9. Measured directly by
        running the whole near field in float64 (``JACCPOT_NEARFIELD_ACCUM=wide_input``):
        rel_l2 4.811e-03 -> 1.097e-05, a 438x recovery landing within 3 % of the full
        float64 floor. So only the three adds per pair need to widen; every multiply
        and the ``rsqrt`` stay in the input dtype.

        Two-level accumulation is used when this is set: the inner lane loop keeps a
        float32 partial per SOURCE LEAF and only the outer per-leaf add is wide, which
        cuts the wide adds by ``leaf_width`` (512x at the production leaf) while still
        removing the dominant ``sqrt(N)`` term.

    out_dtype : Any
        Dtype of ``out_ref``. ``None`` means the input dtype (one final downcast
        of the wide accumulator). The chunked grid passes ``accum_dtype`` so each
        chunk's partial keeps the wide precision until the caller's reduce.
    include_self : bool
        Also sum the program's OWN leaf (``pl.program_id(0)``) against this
        target subtile, diagonal removed -- the intra-leaf term that
        ``jaccpot.nearfield._kernels._self_contributions`` otherwise computes as
        a ``lax.scan`` over leaves. Folding it here costs one more unconditional
        leaf pass per program and removes that scan's per-leaf launches, which
        is what makes small leaves affordable (plan "small leaves", Phase 1).
        The diagonal is masked BEFORE ``rsqrt``: at ``softening_sq == 0`` the
        self pair is ``rsqrt(0) * 0 = NaN``, and even softened it would add a
        spurious ``-G m_i / eps`` to the potential lane. The cross-leaf slots
        are untouched, so with this off the kernel is byte-identical to before.
        Static.
    self_on_first_chunk_only : bool
        On the chunked grid (a third grid axis over source chunks) run the self
        pass on chunk 0 only; otherwise it would be counted ``n_chunks`` times.
        Static; the single-pass grid leaves it False.

    softening_kernel : str
        The pair kernel, static (:mod:`jaccpot.softening`).

    Returns
    -------
    None
        The result is the write to ``out_ref``.
    """

    tvalid = target_mask_ref[0, :]
    tx = target_positions_ref[0, :, 0]
    ty = target_positions_ref[0, :, 1]
    tz = target_positions_ref[0, :, 2]
    if per_particle_softening:
        bt_local = int(tx.shape[0])
        tlanes = pl.ds(pl.program_id(1) * bt_local, bt_local)
        ts0 = softening_ref[pl.program_id(0), tlanes, 0]
        ts1 = softening_ref[pl.program_id(0), tlanes, 1]
        soft = None
    else:
        ts0 = None
        ts1 = None
        soft = (softening_ref[0], softening_ref[1])
    g_value = g_ref[0]

    zero = jnp.zeros_like(tx)
    wide = accum_dtype is not None
    acc0 = (
        tuple(jnp.zeros(tx.shape, accum_dtype) for _ in range(4))
        if wide
        else (zero, zero, zero, zero)
    )

    def _leaf_pass(sid, acc, exclude_lane=None):
        def _lane_body(j, acc):
            acc_x, acc_y, acc_z, acc_p = acc
            sx = src_table_pos_ref[sid, j, 0]
            sy = src_table_pos_ref[sid, j, 1]
            sz = src_table_pos_ref[sid, j, 2]
            sm = src_table_mass_ref[sid, j]
            lane_valid = src_table_mask_ref[sid, j]
            dx = tx - sx
            dy = ty - sy
            dz = tz - sz
            r2 = dx * dx + dy * dy + dz * dz
            active = tvalid & lane_valid
            if exclude_lane is not None:
                active = active & (exclude_lane != j)
            if per_particle_softening:
                ss0 = softening_ref[sid, j, 0]
                ss1 = softening_ref[sid, j, 1]
                pair_soft = combine_pair_softening_params(
                    ts0, ts1, ss0, ss1, softening_kernel, softening_combine
                )
            else:
                pair_soft = soft
            inv_dist3, inv_r, _ = masked_pair_factors(
                r2, active, pair_soft, softening_kernel, potential=True
            )
            scale = -g_value * inv_dist3 * sm
            acc_x = acc_x + scale * dx
            acc_y = acc_y + scale * dy
            acc_z = acc_z + scale * dz
            acc_p = acc_p - g_value * inv_r * sm
            return (acc_x, acc_y, acc_z, acc_p)

        if not wide:
            return lax.fori_loop(0, leaf_width, _lane_body, acc)
        # Two-level: this leaf's contribution accumulates in the narrow input
        # dtype (leaf_width terms, so its own round-off is negligible), and only
        # the per-leaf total is added into the wide running accumulator.
        part = lax.fori_loop(0, leaf_width, _lane_body, (zero, zero, zero, zero))
        return tuple(a + q.astype(accum_dtype) for a, q in zip(acc, part))

    def _slot_body(s, acc):
        sid = source_leaf_ids_ref[0, s]
        slot_valid = source_valid_ref[0, s]
        return lax.cond(
            slot_valid, lambda acc: _leaf_pass(sid, acc), lambda acc: acc, acc
        )

    acc = lax.fori_loop(0, num_source_slots, _slot_body, acc0)

    if include_self:
        # The self-leaf block, one extra unconditional pass rather than an extra
        # source slot: the payload builders and their capacity checks stay
        # untouched, and a leaf is never in its own source row (a precondition
        # of the twin, asserted by the audit probe), so nothing is double
        # counted. The target lane's slot index within the leaf is what the
        # diagonal mask compares against the source lane ``j``.
        bt = int(tx.shape[0])
        lane_idx = pl.program_id(1) * bt + lax.broadcasted_iota(jnp.int32, (bt,), 0)
        own_leaf = pl.program_id(0)

        def _self_pass(acc):
            return _leaf_pass(own_leaf, acc, exclude_lane=lane_idx)

        if self_on_first_chunk_only:
            acc = lax.cond(pl.program_id(2) == 0, _self_pass, lambda acc: acc, acc)
        else:
            acc = _self_pass(acc)

    acc_x, acc_y, acc_z, acc_p = acc
    target_out_dtype = zero.dtype if out_dtype is None else out_dtype
    if wide and target_out_dtype != accum_dtype:
        # One downcast, on the FINAL value rather than on the sum being accumulated:
        # it costs one eps of the result (~6e-8), which is 170x below the 1.1e-05
        # target, and it keeps every dtype outside this kernel unchanged.
        acc_x = acc_x.astype(zero.dtype)
        acc_y = acc_y.astype(zero.dtype)
        acc_z = acc_z.astype(zero.dtype)
        acc_p = acc_p.astype(zero.dtype)
    zero_out = jnp.zeros_like(acc_x)

    out_ref[0, :, 0] = jnp.where(tvalid, acc_x, zero_out)
    out_ref[0, :, 1] = jnp.where(tvalid, acc_y, zero_out)
    out_ref[0, :, 2] = jnp.where(tvalid, acc_z, zero_out)
    out_ref[0, :, 3] = jnp.where(tvalid, acc_p, zero_out)


@jaxtyped(typechecker=beartype)
def nearfield_leafpair_pallas(
    leaf_positions: Array,
    leaf_masses: Float[Array, "leaves w"],
    leaf_mask: Bool[Array, "leaves w"],
    source_leaf_ids: Int[Array, "leaves srcslots"],
    source_valid: Bool[Array, "leaves srcslots"],
    *,
    softening_sq: Array,
    softening_kernel: Optional[str] = None,
    G: Array,
    num_warps: int | None = None,
    num_stages: int = 1,
    target_subtile: int | None = None,
    interpret: bool = False,
    accum: str = "input",
    source_chunk: int | None = None,
    include_self: bool = False,
    softening_combine: Optional[str] = None,
) -> Array:
    """Leaf-pair near-field update with Pallas.

    ``source_chunk`` splits each target's ``S`` source slots across
    ``ceil(S / source_chunk)`` programs that each write a partial sum, reduced
    afterwards.  Why (measured 2026-09-06, N=200k Plummer, leaf 256, A100): the
    grid is one single-warp program per (leaf, subtile) looping over that
    leaf's whole neighbour row, and in a centrally concentrated distribution
    the longest row is ``num_leaves - 1`` (a halo leaf so extended that the
    mutual MAC makes it near to every leaf).  That one warp serially sums all N
    sources at ~100 ns per lane-step -- 19 ms at 200k, 38 ms at 400k, theta- and
    order-independent -- and the kernel's wall time is bounded below by it:
    truncating rows 781 -> 150 slots removed 18 ms while dropping 21 % of the
    entries.  With chunk 64 the longest program is 64 x W lane-steps and the
    ~100k programs balance.  ``None`` (or ``>= S``) keeps the historical single
    pass, bit-for-bit.

    See :func:`nearfield_leafpair_jax` for the argument/return contract. Source
    leaves are gathered by id from ``leaf_positions`` inside the kernel; invalid
    source slots are skipped with ``lax.cond`` so heavily-padded slot tensors
    cost only a cheap per-slot predicate check.

    Parameters
    ----------
    leaf_positions : Array
        Particle coordinates per leaf, shape ``(num_leaves, W, 3)``. Serves as BOTH
        the target rows and the source gather table -- see
        :func:`nearfield_leafpair_pallas_decoupled` to separate them.
    leaf_masses : Float[Array, 'leaves w']
        Particle masses, shape ``(num_leaves, W)``.
    leaf_mask : Bool[Array, 'leaves w']
        Which particle slots are real, shape ``(num_leaves, W)``.
    source_leaf_ids : Int[Array, 'leaves srcslots']
        Source leaf id per target leaf and slot, shape ``(num_leaves, S)``.
    source_valid : Bool[Array, 'leaves srcslots']
        Which slots hold a real source leaf, shape ``(num_leaves, S)``.
    softening_sq : Array
        Scalar squared softening length.
    softening_kernel : Optional[str]
        The pair kernel (:mod:`jaccpot.softening`); ``None`` gives the default.
    G : Array
        Scalar gravitational constant.
    num_warps : int | None
        Triton launch parameter; None lets the backend choose.
    num_stages : int
        Triton pipelining depth.
    target_subtile : int | None
        Targets per program. The primary occupancy knob -- see
        :func:`nearfield_fused_leaf_pallas`.
    interpret : bool
        Run under Pallas interpret mode (CPU semantics, no lowering).
    accum : str
        Per-target accumulator width. ``"input"`` (default) is byte-identical to
        the historical path -- the kernel takes the original code path verbatim,
        not a specialisation of the widened one. ``"wide"`` accumulates in float64
        with a float32 partial per source leaf, while every multiply and the
        ``rsqrt`` stay in the input dtype. See
        :func:`_nearfield_leafpair_kernel` for why widening only the accumulator is
        the whole fix: measured 439x in force accuracy for 1.8 % in time on the
        distributed lane at 10^7 particles.

    source_chunk : int | None
        Source slots per program on the chunked grid (see above). ``None`` or a
        value of at least ``S`` keeps the single-pass grid.
    include_self : bool
        Also add each leaf's intra-leaf (self) term, diagonal removed, inside the
        kernel -- see :func:`_nearfield_leafpair_kernel`. The result then equals
        this kernel with it off plus
        ``jaccpot.nearfield._kernels._self_contributions`` to float32 summation
        order. Requires that no leaf appears in its own ``source_leaf_ids`` row
        (the same precondition the twin documents), or the self term is counted
        twice. Default False: byte-identical to the historical kernel; the
        kernel name gains ``_self`` when set so the two never alias in the
        compilation cache.

    Returns
    -------
    Array
        Shape ``(num_leaves, W, _OUT_WIDTH)``: acceleration lanes 0:3, potential
        lane 3.

    Raises
    ------
    RuntimeError
        If Pallas or its Triton backend could not be imported.
    ValueError
        If the input shapes are mutually inconsistent.
    """

    if pl is None or plgpu is None:
        raise RuntimeError("jax.experimental.pallas is not available")

    leaf_positions = jnp.asarray(leaf_positions)
    dtype = leaf_positions.dtype
    leaf_masses = jnp.asarray(leaf_masses, dtype=dtype)
    leaf_mask = jnp.asarray(leaf_mask, dtype=bool)
    source_leaf_ids = jnp.asarray(source_leaf_ids)
    source_valid = jnp.asarray(source_valid, dtype=bool)
    softening_kernel = resolve_softening_kernel(softening_kernel)
    combine_rule = resolve_softening_combine(softening_combine)
    per_particle = int(jnp.ndim(softening_sq)) == 2
    if not per_particle:
        softening_sq_arr = softening_params_from_sq(
            softening_kernel, softening_sq, dtype
        )
    else:
        softening_sq_arr = per_particle_softening_params_from_sq(
            softening_kernel, softening_sq, combine=combine_rule, dtype=dtype
        )
    g_arr = jnp.asarray([G], dtype=dtype)
    include_self = bool(include_self)
    self_tag = "_self" if include_self else ""

    if leaf_positions.ndim != 3 or leaf_positions.shape[-1] != 3:
        raise ValueError("leaf_positions must have shape (num_leaves, W, 3)")

    num_leaves = int(leaf_positions.shape[0])
    leaf_width = int(leaf_positions.shape[1])
    num_source_slots = int(source_leaf_ids.shape[1])

    # `leaf_positions` is the table the grid comes from AND the gather target, so a
    # disagreement here is read twice over. See `_WHY_MUTUAL`.
    _require_shape("leaf_masses", leaf_masses, (num_leaves, leaf_width))
    _require_shape("leaf_mask", leaf_mask, (num_leaves, leaf_width))
    _require_shape("source_leaf_ids", source_leaf_ids, (num_leaves, num_source_slots))
    _require_shape("source_valid", source_valid, (num_leaves, num_source_slots))

    if num_leaves == 0 or leaf_width == 0 or num_source_slots == 0:
        return jnp.zeros((num_leaves, leaf_width, _OUT_WIDTH), dtype=dtype)

    leaf_positions_padded = jnp.pad(
        leaf_positions, ((0, 0), (0, 0), (0, _POS_WIDTH - 3))
    )

    bt = _resolve_subtile(target_subtile, leaf_width)
    width_pad = ((leaf_width + bt - 1) // bt) * bt
    n_sub = width_pad // bt
    pad_t = width_pad - leaf_width

    target_positions_padded = (
        jnp.pad(leaf_positions_padded, ((0, 0), (0, pad_t), (0, 0)))
        if pad_t
        else leaf_positions_padded
    )
    target_mask_padded = jnp.pad(leaf_mask, ((0, 0), (0, pad_t)))
    if per_particle and pad_t:
        softening_sq_arr = jnp.pad(softening_sq_arr, ((0, 0), (0, pad_t), (0, 0)))
    pps_tag = f"_pps_{combine_rule}" if per_particle else ""

    if num_warps is None:
        num_warps = max(1, bt // 32)

    accum_dtype = _resolve_accum_dtype(accum, dtype)

    chunk = None
    if source_chunk is not None and 0 < int(source_chunk) < num_source_slots:
        chunk = int(source_chunk)
    if chunk is None:

        def _kernel(*refs):
            return _nearfield_leafpair_kernel(
                *refs,
                num_source_slots=num_source_slots,
                leaf_width=leaf_width,
                accum_dtype=accum_dtype,
                include_self=include_self,
                softening_kernel=softening_kernel,
                per_particle_softening=per_particle,
                softening_combine=combine_rule,
            )

        soft_spec = (
            pl.BlockSpec((num_leaves, width_pad, 2), lambda leaf, sub: (0, 0, 0))
            if per_particle
            else pl.BlockSpec((2,), lambda leaf, sub: (0,))
        )
        kernel = pl.pallas_call(
            _kernel,
            out_shape=jax.ShapeDtypeStruct((num_leaves, width_pad, _OUT_WIDTH), dtype),
            in_specs=[
                pl.BlockSpec((1, bt, _POS_WIDTH), lambda leaf, sub: (leaf, sub, 0)),
                pl.BlockSpec((1, bt), lambda leaf, sub: (leaf, sub)),
                # Full gather tables (indexed by data-dependent source leaf id).
                pl.BlockSpec(
                    (num_leaves, leaf_width, _POS_WIDTH), lambda leaf, sub: (0, 0, 0)
                ),
                pl.BlockSpec((num_leaves, leaf_width), lambda leaf, sub: (0, 0)),
                pl.BlockSpec((num_leaves, leaf_width), lambda leaf, sub: (0, 0)),
                pl.BlockSpec((1, num_source_slots), lambda leaf, sub: (leaf, 0)),
                pl.BlockSpec((1, num_source_slots), lambda leaf, sub: (leaf, 0)),
                soft_spec,
                pl.BlockSpec((1,), lambda leaf, sub: (0,)),
            ],
            out_specs=pl.BlockSpec(
                (1, bt, _OUT_WIDTH), lambda leaf, sub: (leaf, sub, 0)
            ),
            grid=(num_leaves, n_sub),
            compiler_params=plgpu.CompilerParams(
                num_warps=int(num_warps), num_stages=int(num_stages)
            ),
            interpret=bool(interpret),
            name=(
                f"nearfield_leafpair_t{bt}_s{num_source_slots}_w{leaf_width}"
                f"_a{accum}{self_tag}{pps_tag}"
            ),
        )
        out = kernel(
            target_positions_padded,
            target_mask_padded,
            leaf_positions_padded,
            leaf_masses,
            leaf_mask,
            source_leaf_ids,
            source_valid,
            softening_sq_arr,
            g_arr,
        )
        if pad_t:
            out = out[:, :leaf_width, :]
        return out

    n_chunks = (num_source_slots + chunk - 1) // chunk
    slots_pad = n_chunks * chunk - num_source_slots
    if slots_pad:
        source_leaf_ids = jnp.pad(source_leaf_ids, ((0, 0), (0, slots_pad)))
        source_valid = jnp.pad(source_valid, ((0, 0), (0, slots_pad)))
    partial_dtype = accum_dtype if accum_dtype is not None else dtype

    def _kernel_chunk(*refs):
        return _nearfield_leafpair_kernel(
            *refs,
            num_source_slots=chunk,
            leaf_width=leaf_width,
            accum_dtype=accum_dtype,
            out_dtype=partial_dtype,
            include_self=include_self,
            # counted once, on chunk 0, not n_chunks times
            self_on_first_chunk_only=True,
            softening_kernel=softening_kernel,
            per_particle_softening=per_particle,
            softening_combine=combine_rule,
        )

    soft_spec_c = (
        pl.BlockSpec((num_leaves, width_pad, 2), lambda leaf, sub, c: (0, 0, 0))
        if per_particle
        else pl.BlockSpec((2,), lambda leaf, sub, c: (0,))
    )
    kernel = pl.pallas_call(
        _kernel_chunk,
        out_shape=jax.ShapeDtypeStruct(
            (num_leaves, n_chunks, width_pad, _OUT_WIDTH), partial_dtype
        ),
        in_specs=[
            pl.BlockSpec((1, bt, _POS_WIDTH), lambda leaf, sub, c: (leaf, sub, 0)),
            pl.BlockSpec((1, bt), lambda leaf, sub, c: (leaf, sub)),
            pl.BlockSpec(
                (num_leaves, leaf_width, _POS_WIDTH), lambda leaf, sub, c: (0, 0, 0)
            ),
            pl.BlockSpec((num_leaves, leaf_width), lambda leaf, sub, c: (0, 0)),
            pl.BlockSpec((num_leaves, leaf_width), lambda leaf, sub, c: (0, 0)),
            pl.BlockSpec((1, chunk), lambda leaf, sub, c: (leaf, c)),
            pl.BlockSpec((1, chunk), lambda leaf, sub, c: (leaf, c)),
            soft_spec_c,
            pl.BlockSpec((1,), lambda leaf, sub, c: (0,)),
        ],
        out_specs=pl.BlockSpec(
            (1, None, bt, _OUT_WIDTH), lambda leaf, sub, c: (leaf, c, sub, 0)
        ),
        grid=(num_leaves, n_sub, n_chunks),
        compiler_params=plgpu.CompilerParams(
            num_warps=int(num_warps), num_stages=int(num_stages)
        ),
        interpret=bool(interpret),
        name=(
            f"nearfield_leafpair_t{bt}_s{num_source_slots}_c{chunk}"
            f"_w{leaf_width}_a{accum}{self_tag}{pps_tag}"
        ),
    )
    partials = kernel(
        target_positions_padded,
        target_mask_padded,
        leaf_positions_padded,
        leaf_masses,
        leaf_mask,
        source_leaf_ids,
        source_valid,
        softening_sq_arr,
        g_arr,
    )
    out = jnp.sum(partials, axis=1).astype(dtype)
    if pad_t:
        out = out[:, :leaf_width, :]
    return out


@jaxtyped(typechecker=beartype)
def nearfield_leafpair_pallas_decoupled(
    target_positions: Array,
    target_mask: Bool[Array, "leaves w"],
    source_positions: Array,
    source_masses: Float[Array, "srcleaves sw"],
    source_mask: Bool[Array, "srcleaves sw"],
    source_leaf_ids: Int[Array, "leaves srcslots"],
    source_valid: Bool[Array, "leaves srcslots"],
    *,
    softening_sq: Array,
    softening_kernel: Optional[str] = None,
    G: Array,
    num_warps: int | None = None,
    num_stages: int = 1,
    target_subtile: int | None = None,
    interpret: bool = False,
    accum: str = "input",
) -> Array:
    """Leaf-pair near-field with the target set decoupled from the source gather pool.

    Identical kernel/math to :func:`nearfield_leafpair_pallas`, but the target rows
    (``target_positions``/``target_mask``, shape ``[num_targets, W, 3]`` / ``[num_targets, W]``)
    and the source gather tables (``source_positions``/``source_masses``/``source_mask``, shape
    ``[num_sources, W, *]``) are SEPARATE arrays. ``source_leaf_ids``/``source_valid`` are
    ``[num_targets, S]`` and reference source rows by global id in ``[0, num_sources)``. This
    lets a caller compute a BLOCK of target leaves while keeping the full source pool resident
    (the near-field leaf-block chunking used by the distributed driver). Passing the same array
    as both target and source reproduces :func:`nearfield_leafpair_pallas` bit-for-bit.

    Parameters
    ----------
    target_positions : Array
        Target coordinates, shape ``(num_targets, W, 3)``.
    target_mask : Bool[Array, 'leaves w']
        Which target slots are real, shape ``(num_targets, W)``.
    source_positions : Array
        Source gather table, shape ``(num_sources, W, 3)``.
    source_masses : Float[Array, 'srcleaves sw']
        Source masses, shape ``(num_sources, W)``.
    source_mask : Bool[Array, 'srcleaves sw']
        Which source slots are real, shape ``(num_sources, W)``.
    source_leaf_ids : Int[Array, 'leaves srcslots']
        Source row ids in ``[0, num_sources)``, shape ``(num_targets, S)``.
    source_valid : Bool[Array, 'leaves srcslots']
        Which slots are real, shape ``(num_targets, S)``.
    softening_sq : Array
        Scalar squared softening length.
    softening_kernel : Optional[str]
        The pair kernel (:mod:`jaccpot.softening`); ``None`` gives the default.
    G : Array
        Scalar gravitational constant.
    num_warps : int | None
        Triton launch parameter; None lets the backend choose.
    num_stages : int
        Triton pipelining depth.
    target_subtile : int | None
        Targets per program. The primary occupancy knob -- see
        :func:`nearfield_fused_leaf_pallas`.
    interpret : bool
        Run under Pallas interpret mode (CPU semantics, no lowering).
    accum : str
        Per-target accumulator width. ``"input"`` (default) is byte-identical to
        the historical path -- the kernel takes the original code path verbatim,
        not a specialisation of the widened one. ``"wide"`` accumulates in float64
        with a float32 partial per source leaf, while every multiply and the
        ``rsqrt`` stay in the input dtype. See
        :func:`_nearfield_leafpair_kernel` for why widening only the accumulator is
        the whole fix: measured 439x in force accuracy for 1.8 % in time on the
        distributed lane at 10^7 particles.

    Returns
    -------
    Array
        Shape ``(num_targets, W, _OUT_WIDTH)``: acceleration lanes 0:3, potential
        lane 3.

    Raises
    ------
    RuntimeError
        If Pallas or its Triton backend could not be imported.
    ValueError
        If the input shapes are mutually inconsistent.
    """

    if pl is None or plgpu is None:
        raise RuntimeError("jax.experimental.pallas is not available")

    target_positions = jnp.asarray(target_positions)
    dtype = target_positions.dtype
    target_mask = jnp.asarray(target_mask, dtype=bool)
    source_positions = jnp.asarray(source_positions, dtype=dtype)
    source_masses = jnp.asarray(source_masses, dtype=dtype)
    source_mask = jnp.asarray(source_mask, dtype=bool)
    source_leaf_ids = jnp.asarray(source_leaf_ids)
    source_valid = jnp.asarray(source_valid, dtype=bool)
    softening_kernel = resolve_softening_kernel(softening_kernel)
    softening_sq_arr = softening_params_from_sq(softening_kernel, softening_sq, dtype)
    g_arr = jnp.asarray([G], dtype=dtype)

    if target_positions.ndim != 3 or target_positions.shape[-1] != 3:
        raise ValueError("target_positions must have shape (num_targets, W, 3)")
    if source_positions.ndim != 3 or source_positions.shape[-1] != 3:
        raise ValueError("source_positions must have shape (num_sources, W, 3)")

    num_targets = int(target_positions.shape[0])
    leaf_width = int(target_positions.shape[1])
    num_sources = int(source_positions.shape[0])
    num_source_slots = int(source_leaf_ids.shape[1])

    # The TARGET side, checked here. `num_targets` and `num_sources` are deliberately
    # independent in this variant -- that separation is the decoupled form's whole
    # point -- so each operand is checked against the one it belongs to rather than
    # against a single leaf count. The source side is checked BELOW, after the
    # width guard, so that #297's specific message keeps priority over this generic
    # one; `test_the_decoupled_source_pool_is_its_own_leading_axis` asserts that
    # ordering and caught it when these four sat here.
    _require_shape("target_mask", target_mask, (num_targets, leaf_width))
    _require_shape("source_leaf_ids", source_leaf_ids, (num_targets, num_source_slots))
    _require_shape("source_valid", source_valid, (num_targets, num_source_slots))

    # THE SOURCE POOL MUST BE EXACTLY AS WIDE AS THE TARGET BLOCK, and until this check
    # existed neither violation said anything. The source gather tables' `BlockSpec`
    # below is built from `leaf_width` -- the TARGET width -- so the kernel reads exactly
    # that many columns from the source tables however many they have. Measured, interpret
    # mode, float64:
    #
    #   source narrower   an out-of-bounds read; `|acc| = nan` at target 8 / source 4 and
    #                     at target 16 / source 3
    #   source wider      the surplus columns are NEVER READ, so real and valid source
    #                     particles are dropped: target 4 against a source pool padded to
    #                     8 with unmasked extra particles returns a force identical to
    #                     ignoring them, rel-L2 0.0e+00
    #
    # The second is the worse one by this package's own ordering -- a plausible wrong
    # number beats a NaN for damage -- and it was first recorded the wrong way round, as
    # "a wider source pool is correctly ignored". That measurement had the surplus MASKED
    # OFF, where it contributes nothing either way; unmasked, it is silently dropped.
    #
    # Equal widths is what the docstring already specifies (both tables are `W`) and what
    # production passes: `distributed/fmm.py` slices its target block out of the source
    # pool, and the F25 equivalence case passes the same array twice. So this rejects
    # rather than pads: padding would invent a supported configuration, and section 9
    # prefers refusing a request to quietly substituting one we can serve.
    if int(source_positions.shape[1]) != leaf_width:
        raise ValueError(
            "source_positions must have the same leaf width as target_positions; got "
            f"source width {int(source_positions.shape[1])} against target width "
            f"{leaf_width}. The kernel reads exactly the target width from the source "
            "gather tables, so a narrower pool reads out of bounds and a wider one "
            "silently drops the surplus columns."
        )

    # Now the source tables, against the POOL and not the target block: the width is
    # settled by the check above, the leaf count is the pool's own.
    _require_shape("source_masses", source_masses, (num_sources, leaf_width))
    _require_shape("source_mask", source_mask, (num_sources, leaf_width))

    if num_targets == 0 or leaf_width == 0 or num_source_slots == 0 or num_sources == 0:
        return jnp.zeros((num_targets, leaf_width, _OUT_WIDTH), dtype=dtype)

    tgt_pos_padded = jnp.pad(target_positions, ((0, 0), (0, 0), (0, _POS_WIDTH - 3)))
    src_pos_padded = jnp.pad(source_positions, ((0, 0), (0, 0), (0, _POS_WIDTH - 3)))

    bt = _resolve_subtile(target_subtile, leaf_width)
    width_pad = ((leaf_width + bt - 1) // bt) * bt
    n_sub = width_pad // bt
    pad_t = width_pad - leaf_width

    tgt_pos_padded = (
        jnp.pad(tgt_pos_padded, ((0, 0), (0, pad_t), (0, 0)))
        if pad_t
        else tgt_pos_padded
    )
    tgt_mask_padded = jnp.pad(target_mask, ((0, 0), (0, pad_t)))

    if num_warps is None:
        num_warps = max(1, bt // 32)

    accum_dtype = _resolve_accum_dtype(accum, dtype)

    def _kernel(*refs: KernelRef) -> None:
        return _nearfield_leafpair_kernel(
            *refs,
            num_source_slots=num_source_slots,
            leaf_width=leaf_width,
            accum_dtype=accum_dtype,
            softening_kernel=softening_kernel,
        )

    kernel = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((num_targets, width_pad, _OUT_WIDTH), dtype),
        in_specs=[
            pl.BlockSpec((1, bt, _POS_WIDTH), lambda leaf, sub: (leaf, sub, 0)),
            pl.BlockSpec((1, bt), lambda leaf, sub: (leaf, sub)),
            # Full source gather tables (indexed by data-dependent global source leaf id).
            pl.BlockSpec(
                (num_sources, leaf_width, _POS_WIDTH), lambda leaf, sub: (0, 0, 0)
            ),
            pl.BlockSpec((num_sources, leaf_width), lambda leaf, sub: (0, 0)),
            pl.BlockSpec((num_sources, leaf_width), lambda leaf, sub: (0, 0)),
            pl.BlockSpec((1, num_source_slots), lambda leaf, sub: (leaf, 0)),
            pl.BlockSpec((1, num_source_slots), lambda leaf, sub: (leaf, 0)),
            pl.BlockSpec((2,), lambda leaf, sub: (0,)),
            pl.BlockSpec((1,), lambda leaf, sub: (0,)),
        ],
        out_specs=pl.BlockSpec((1, bt, _OUT_WIDTH), lambda leaf, sub: (leaf, sub, 0)),
        grid=(num_targets, n_sub),
        compiler_params=plgpu.CompilerParams(
            num_warps=int(num_warps), num_stages=int(num_stages)
        ),
        interpret=bool(interpret),
        name=f"nearfield_leafpair_dec_t{bt}_s{num_source_slots}_w{leaf_width}_a{accum}",
    )
    out = kernel(
        tgt_pos_padded,
        tgt_mask_padded,
        src_pos_padded,
        source_masses,
        source_mask,
        source_leaf_ids,
        source_valid,
        softening_sq_arr,
        g_arr,
    )
    if pad_t:
        out = out[:, :leaf_width, :]
    return out


# ---------------------------------------------------------------------------
# Differentiable wrappers: fused Pallas near-field forward + autodiff-of-twin
# reverse. Mirrors the M2L custom_vjp pattern and PR #50's
# ``jaccpot.nearfield.near_field._pair_accel_cvjp``: ``pallas_call`` has no
# autodiff rule, so each wrapper runs the Pallas kernel forward and takes the
# reverse from autodiff of the in-file pure-JAX twin (the kernel's verified
# reference; the near-field twins gather/reduce in plain JAX, so autodiff handles
# the positions/masses cotangents exactly, incl. the leaf-id gather's scatter-add).
# Non-differentiated mask/id arrays are passed as 0/1 (and id) FLOATS -- bools are
# reconstructed via ``> 0.5`` and ids via ``round().astype(int32)`` inside -- so
# their returned cotangents are ordinary float zeros (no ``float0``), and nothing
# is closed over as a tracer. Hashable Pallas statics (num_warps, num_stages,
# target_subtile, interpret) go in positional ``nondiff_argnums``.
#
# SCOPE -- read before wiring either wrapper into a runtime path. These two are
# **unit-level VJP oracles**, not the production differentiable near field. The
# rule the grad path actually runs is
# ``jaccpot.nearfield._fast_lane._radix_fast_lane_prepacked_accel_cvjp``: same
# Pallas forward, but an ANALYTIC O(N) leaf-pair reverse. The reverse below is
# ``jax.vjp`` of ``nearfield_leafpair_jax``, whose dense ``(leaves, W_t, K, 3)``
# difference tensor is ~50 TB at the fiducial large-N config -- correct, and
# exactly what makes it a good oracle at test scale, but unusable in production.
# Keep both: the oracle is what pins the kernel's own gradient
# (tests/unit/test_custom_vjp_parity.py). Do not add a second grad-path caller.


@partial(jax.custom_vjp, nondiff_argnums=(7, 8, 9, 10, 11))
def nearfield_fused_leaf_pallas_cvjp(
    target_positions: Array,
    target_mask_f: Array,
    source_positions: Array,
    source_masses: Array,
    source_mask_f: Array,
    softening_sq: Array,
    G: Array,
    num_warps: int | None,
    num_stages: int,
    target_subtile: int | None,
    interpret: bool,
    softening_kernel: Optional[str] = None,
) -> Array:
    """Differentiable fused leaf-major near-field (pairs lane); see module comment.

    Parameters
    ----------
    target_positions : Array
        Target coordinates, shape ``(num_leaves, W_t, 3)``.
    target_mask_f : Array
        Target validity as a FLOAT, thresholded at 0.5 inside. Float because
        ``custom_vjp`` inputs must be differentiable types; the mask itself carries no
        gradient.
    source_positions : Array
        Source coordinates, shape ``(num_leaves, K, 3)``.
    source_masses : Array
        Source masses, shape ``(num_leaves, K)``.
    source_mask_f : Array
        Source validity as a float, thresholded at 0.5 inside.
    softening_sq : Array
        Scalar squared softening length.
    G : Array
        Scalar gravitational constant.
    num_warps : int | None
        Triton launch parameter. ``nondiff_argnums``.
    num_stages : int
        Triton pipelining depth. ``nondiff_argnums``.
    target_subtile : int | None
        Targets per program. ``nondiff_argnums``.
    interpret : bool
        Interpret mode. ``nondiff_argnums``.
    softening_kernel : Optional[str]
        The pair kernel (:mod:`jaccpot.softening`). ``nondiff_argnums``.

    Returns
    -------
    Array
        Shape ``(num_leaves, W_t, _OUT_WIDTH)``: acceleration in lanes 0:3, potential
        in lane 3.
    """
    return nearfield_fused_leaf_pallas(
        target_positions,
        target_mask_f > 0.5,
        source_positions,
        source_masses,
        source_mask_f > 0.5,
        softening_sq=softening_sq,
        softening_kernel=softening_kernel,
        G=G,
        num_warps=num_warps,
        num_stages=num_stages,
        target_subtile=target_subtile,
        interpret=interpret,
    )


def _nearfield_fused_leaf_cvjp_fwd(
    target_positions,
    target_mask_f,
    source_positions,
    source_masses,
    source_mask_f,
    softening_sq,
    G,
    num_warps,
    num_stages,
    target_subtile,
    interpret,
    softening_kernel=None,
):
    out = nearfield_fused_leaf_pallas(
        target_positions,
        target_mask_f > 0.5,
        source_positions,
        source_masses,
        source_mask_f > 0.5,
        softening_sq=softening_sq,
        softening_kernel=softening_kernel,
        G=G,
        num_warps=num_warps,
        num_stages=num_stages,
        target_subtile=target_subtile,
        interpret=interpret,
    )
    residual = (
        target_positions,
        target_mask_f,
        source_positions,
        source_masses,
        source_mask_f,
        jnp.asarray(softening_sq),
        jnp.asarray(G),
    )
    return out, residual


def _nearfield_fused_leaf_cvjp_bwd(
    num_warps,
    num_stages,
    target_subtile,
    interpret,
    softening_kernel,
    residual,
    cotangent,
):
    (
        target_positions,
        target_mask_f,
        source_positions,
        source_masses,
        source_mask_f,
        softening_sq,
        G,
    ) = residual
    target_mask = target_mask_f > 0.5
    source_mask = source_mask_f > 0.5

    # softening_sq and G are differentiated through the twin too: the force is
    # smooth in both, and returning zeros for them (as this rule did until
    # 2026-09-04) silently dropped the near field's share of d/d(softening) and
    # d/dG. Only the masks are discrete.
    def _twin(tp, sp, sm, soft, g):
        return nearfield_fused_leaf_jax(
            tp,
            target_mask,
            sp,
            sm,
            source_mask,
            softening_sq=soft,
            softening_kernel=softening_kernel,
            G=g,
        )

    _, vjp_fn = jax.vjp(
        _twin, target_positions, source_positions, source_masses, softening_sq, G
    )
    tp_bar, sp_bar, sm_bar, soft_bar, g_bar = vjp_fn(cotangent)
    return (
        tp_bar,
        jnp.zeros_like(target_mask_f),
        sp_bar,
        sm_bar,
        jnp.zeros_like(source_mask_f),
        soft_bar,
        g_bar,
    )


nearfield_fused_leaf_pallas_cvjp.defvjp(
    _nearfield_fused_leaf_cvjp_fwd, _nearfield_fused_leaf_cvjp_bwd
)


@partial(jax.custom_vjp, nondiff_argnums=(7, 8, 9, 10, 11))
def nearfield_leafpair_pallas_cvjp(
    leaf_positions: Array,
    leaf_masses: Array,
    leaf_mask_f: Array,
    source_leaf_ids_f: Array,
    source_valid_f: Array,
    softening_sq: Array,
    G: Array,
    num_warps: int | None,
    num_stages: int,
    target_subtile: int | None,
    interpret: bool,
    softening_kernel: Optional[str] = None,
) -> Array:
    """Differentiable leaf-pair (prepacked production lane) near-field.

    ``source_leaf_ids_f`` carries the gather ids as floats (exact for the small
    non-negative leaf ids); reconstructed via ``round().astype(int32)`` inside.

    Parameters
    ----------
    leaf_positions : Array
        Particle coordinates per leaf, shape ``(num_leaves, W, 3)``.
    leaf_masses : Array
        Particle masses, shape ``(num_leaves, W)``.
    leaf_mask_f : Array
        Particle validity as a float, thresholded inside. Float for the same reason as
        the ids: ``custom_vjp`` inputs must be differentiable types.
    source_leaf_ids_f : Array
        Source leaf ids as floats, shape ``(num_leaves, S)``. Exact for the small
        non-negative ids in play, so the round-trip is lossless.
    source_valid_f : Array
        Slot validity as a float, shape ``(num_leaves, S)``.
    softening_sq : Array
        Scalar squared softening length.
    G : Array
        Scalar gravitational constant.
    num_warps : int | None
        Triton launch parameter. ``nondiff_argnums``.
    num_stages : int
        Triton pipelining depth. ``nondiff_argnums``.
    target_subtile : int | None
        Targets per program. ``nondiff_argnums``.
    interpret : bool
        Interpret mode. ``nondiff_argnums``.
    softening_kernel : Optional[str]
        The pair kernel (:mod:`jaccpot.softening`). ``nondiff_argnums``.

    Returns
    -------
    Array
        Shape ``(num_leaves, W, _OUT_WIDTH)``: acceleration lanes 0:3, potential
        lane 3.
    """
    return nearfield_leafpair_pallas(
        leaf_positions,
        leaf_masses,
        leaf_mask_f > 0.5,
        jnp.round(source_leaf_ids_f).astype(jnp.int32),
        source_valid_f > 0.5,
        softening_sq=softening_sq,
        softening_kernel=softening_kernel,
        G=G,
        num_warps=num_warps,
        num_stages=num_stages,
        target_subtile=target_subtile,
        interpret=interpret,
    )


def _nearfield_leafpair_cvjp_fwd(
    leaf_positions,
    leaf_masses,
    leaf_mask_f,
    source_leaf_ids_f,
    source_valid_f,
    softening_sq,
    G,
    num_warps,
    num_stages,
    target_subtile,
    interpret,
    softening_kernel=None,
):
    out = nearfield_leafpair_pallas(
        leaf_positions,
        leaf_masses,
        leaf_mask_f > 0.5,
        jnp.round(source_leaf_ids_f).astype(jnp.int32),
        source_valid_f > 0.5,
        softening_sq=softening_sq,
        softening_kernel=softening_kernel,
        G=G,
        num_warps=num_warps,
        num_stages=num_stages,
        target_subtile=target_subtile,
        interpret=interpret,
    )
    residual = (
        leaf_positions,
        leaf_masses,
        leaf_mask_f,
        source_leaf_ids_f,
        source_valid_f,
        jnp.asarray(softening_sq),
        jnp.asarray(G),
    )
    return out, residual


def _nearfield_leafpair_cvjp_bwd(
    num_warps,
    num_stages,
    target_subtile,
    interpret,
    softening_kernel,
    residual,
    cotangent,
):
    (
        leaf_positions,
        leaf_masses,
        leaf_mask_f,
        source_leaf_ids_f,
        source_valid_f,
        softening_sq,
        G,
    ) = residual
    leaf_mask = leaf_mask_f > 0.5
    source_leaf_ids = jnp.round(source_leaf_ids_f).astype(jnp.int32)
    source_valid = source_valid_f > 0.5

    # softening_sq and G differentiated through the twin as well (see the
    # pairs-lane rule above for why zeros here were a defect).
    def _twin(lp, lm, soft, g):
        return nearfield_leafpair_jax(
            lp,
            lm,
            leaf_mask,
            source_leaf_ids,
            source_valid,
            softening_sq=soft,
            softening_kernel=softening_kernel,
            G=g,
        )

    _, vjp_fn = jax.vjp(_twin, leaf_positions, leaf_masses, softening_sq, G)
    lp_bar, lm_bar, soft_bar, g_bar = vjp_fn(cotangent)
    return (
        lp_bar,
        lm_bar,
        jnp.zeros_like(leaf_mask_f),
        jnp.zeros_like(source_leaf_ids_f),
        jnp.zeros_like(source_valid_f),
        soft_bar,
        g_bar,
    )


nearfield_leafpair_pallas_cvjp.defvjp(
    _nearfield_leafpair_cvjp_fwd, _nearfield_leafpair_cvjp_bwd
)


__all__ = [
    "nearfield_fused_leaf",
    "nearfield_fused_leaf_backend",
    "nearfield_fused_leaf_jax",
    "nearfield_fused_leaf_pallas",
    "nearfield_fused_leaf_pallas_cvjp",
    "nearfield_leafpair_jax",
    "nearfield_leafpair_pallas",
    "nearfield_leafpair_pallas_cvjp",
    "nearfield_leafpair_pallas_decoupled",
    "pallas_nearfield_fused_supported",
]
