"""Leaf-pair near field driven by the neighbour CSR: one Pallas program per row chunk.

The production leaf-pair kernel (:func:`jaccpot.pallas.nearfield_fused_leaf.
nearfield_leafpair_pallas`) runs over a per-leaf RECTANGLE of source slots,
``(num_leaves, S)`` with ``S`` the neighbour cap, on a grid of
``(num_leaves, subtiles, ceil(S / chunk))`` programs. Measured 2026-09-11 on
the leaf-64 fused step at N = 2x10^5 (plan ``sub-10ms-fmm-200k``, Phase 4.1):
``S = 4096`` slots per leaf hold 1.84M real entries out of 12.8M, so 86 % of the
400k programs loop over 64 invalid slots and do nothing, and the rectangle
itself (ids + mask, 64 MB) is rebuilt from the CSR every step.

This module keeps the kernel's inner loop -- one source leaf gathered by id,
op for op the same lane body, so forces agree to float32 summation order --
and changes only WHAT a program owns: a chunk of at most ``chunk`` consecutive
entries of ONE target leaf's CSR row, from a chunk table built once per step
in a few small XLA ops (:func:`build_leafpair_chunk_table`). Every program
does real work, the grid is ``(num_chunks, subtiles)`` with ``num_chunks``
the static capacity ``ceil(edge_capacity / chunk) + num_leaves`` (never
overflows: each leaf rounds up at most once), and the per-chunk partials are
reduced by a sorted segment sum onto the leaves. The intra-leaf self term
rides on each leaf's first chunk (``include_self``), as the rectangle kernel
does on chunk 0.

The two-level accumulator of the rectangle kernel is kept (``accum="wide"``:
a float32 partial per source leaf, float64 across leaves, one downcast at
the end -- memory ``nearfield-accumulator-fix``); the per-chunk partials are
emitted in the wide dtype so nothing is lost before the reduce.

Triton lowering notes (the same traps as ``treecode_walk_pallas.py``): every
dynamically indexed buffer is a whole-array ref; the target tile is a
``pl.ds`` vector load at a data-dependent leaf; the source loop is a
``fori_loop`` with a TRACED trip count (as the CSR M2L lane kernel's), which is
what removes the per-slot ``lax.cond`` of the rectangle kernel.

:func:`nearfield_leafpair_csr_sorted_direct_pallas` is the fused lane's default
layout: it reads the Morton-sorted particles as leaf ranges and stores straight
into particle order. The table kernel above stays for the gradient lane (its
custom VJP), for callers without leaf ranges and for ``accum="wide"``. The
multi-GPU cross term reads the direct kernel too (since S11 session 2): the local
sorted particles then the imported ones as one table, the local leaves as the
only targets (``num_target_leaves``), no self term (``include_self=False``). The ``sorted`` layout between the two (the direct kernel's
ranges with the table kernel's per-chunk partials) was removed in the 2026-10
cleanup (X5).
"""

from __future__ import annotations

import functools
from typing import Any, NamedTuple, Optional, Union

import jax
import jax.numpy as jnp
from beartype import beartype
from jax import lax
from jaxtyping import Array, Bool, Float, Int, jaxtyped

from jaccpot._env import env_flag, env_int, env_text
from jaccpot._searchsorted import searchsorted_method
from jaccpot.pallas._compat import KernelRef
from jaccpot.pallas.nearfield_fused_leaf import (
    _OUT_WIDTH,
    _POS_WIDTH,
    _require_shape,
    _resolve_accum_dtype,
    _resolve_subtile,
)
from jaccpot.softening import (
    combine_pair_softening_params,
    masked_pair_factors,
    pair_softening_sq_derivative,
    pair_softening_sq_weights,
    per_particle_softening_params_from_sq,
    resolve_softening_combine,
    resolve_softening_kernel,
    softening_params_from_sq,
    support_factor,
)

try:
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plgpu
except Exception:  # pragma: no cover - import is environment-dependent
    pl = None
    plgpu = None

__all__ = [
    "LeafPairChunkTable",
    "build_leafpair_chunk_table",
    "leafpair_chunk_capacity",
    "nearfield_leafpair_csr_pallas",
    "nearfield_leafpair_csr_pallas_cvjp",
    "nearfield_leafpair_csr_reverse_pallas",
    "leafpair_extra_chunk_capacity",
    "nearfield_leafpair_csr_sorted_direct_pallas",
    "nearfield_leafpair_csr_jax",
]


class LeafPairChunkTable(NamedTuple):
    """Row chunks of a leaf neighbour CSR, one program each.

    Every field has the static length :func:`leafpair_chunk_capacity`; entries
    past the live prefix have ``leaf == -1`` and ``count == 0``.

    Attributes
    ----------
    leaf : Array
        Target leaf of the chunk (``-1`` = padding).
    start : Array
        Index into the flat neighbour array of the chunk's first entry.
    count : Array
        Number of live entries in the chunk, ``0 <= count <= chunk``.
    is_first : Array
        ``1`` on the first chunk of each leaf (the one that carries the
        intra-leaf self term when ``include_self``), else ``0``.
    """

    leaf: Array
    start: Array
    count: Array
    is_first: Array


def _triton_f32_reciprocal(x: Array) -> Array:
    """``rcp.approx.ftz.f32``: the reciprocal inside Triton's float32 division.

    Triton lowers a float32 ``a / b`` to PTX ``div.full.f32``, and ptxas expands that
    to two range tests on ``|b|`` (above 2^126, below 2^-126), a rescaling of both
    operands for each, ``MUFU.RCP`` and one multiply. For ``b`` inside
    ``[2^-126, 2^126]`` no rescaling applies and the quotient is
    ``a * rcp.approx.ftz.f32(b)``, so ``a * _triton_f32_reciprocal(b)`` has the
    division's bits there at 2 instructions instead of 8. Pinned on the GPU by
    ``tests/unit/operators/test_nearfield_force_scale_lane.py``. Triton float32 only:
    interpret mode and float64 divide.

    Parameters
    ----------
    x : Array
        float32 divisors.

    Returns
    -------
    Array
        ``1 / x`` as the division's ``MUFU.RCP`` computes it.
    """
    (out,) = plgpu.elementwise_inline_asm(
        "rcp.approx.ftz.f32 $0, $1;",
        args=[x],
        constraints="=r,r",
        pack=1,
        result_shape_dtypes=[jax.ShapeDtypeStruct(x.shape, x.dtype)],
    )
    return out


def _force_scale_term(
    r_sq: Array,
    soft: Array,
    active: Array,
    mass: Array,
    softening_kernel: str,
    *,
    fast_reciprocal: bool = False,
) -> Array:
    """One pair's share of eq (16b)'s force scale, ``m / (r^2 + eps^2)`` (times G).

    The cancellation-free ``f_b = sum_a G m_a / (|x_a - x_b|^2 + eps^2)`` that
    Dehnen's criterion puts on its right-hand side, in exactly the form of the
    eager estimator (:func:`~jaccpot.runtime._adaptive_policy.estimate_particle_force_scale`):
    ``eps`` is the Plummer-equivalent softening whatever the pair kernel. The
    kernels' ``soft`` operand is ``eps^2`` for Plummer and ``h^2 = (k eps)^2`` for
    a compact kernel, so ``eps^2 = soft / k^2`` with the kernel's static support
    factor ``k``.

    Parameters
    ----------
    r_sq : Array
        Squared pair distance.
    soft : Array
        The kernel's first softening parameter (``eps^2`` or ``h^2``).
    active : Array
        Live pairs (self and padding excluded by the caller).
    mass : Array
        Source mass.
    softening_kernel : str
        The pair kernel, static.
    fast_reciprocal : bool
        Multiply by :func:`_triton_f32_reciprocal` instead of dividing (Triton,
        float32): the division's bits whenever ``r^2 + eps^2`` lies in
        ``[2^-126, 2^126]`` -- every pair once ``eps^2 >= 2^-126`` -- at half the
        lane's cost (the 25M disc's ``_fb`` near kernel: 16 -> 8 SASS instructions
        per pair beside the force's 39; 117.8 -> 104.6 ms against 91.4 ms without
        the lane, A100). Static.

    Returns
    -------
    Array
        ``m / (r^2 + eps^2)`` on live pairs, zero elsewhere.
    """
    k = support_factor(softening_kernel)
    eps_sq = soft if k == 0.0 else soft * (1.0 / (k * k))
    d2 = r_sq + eps_sq
    ok = active & (d2 > 0.0)
    if fast_reciprocal:
        # dead lanes' reciprocals (inf, NaN) are dropped by the select
        return jnp.where(ok, mass * _triton_f32_reciprocal(d2), 0.0)
    return jnp.where(ok, mass / jnp.where(ok, d2, 1.0), 0.0)


#: A source leaf takes the Newtonian factors only when its box's squared gap to the
#: target leaf's box is at least this many ``h^2``. The gap bounds every pair's
#: separation from below up to the few roundings of a 3-term sum of squares (a
#: relative 4e-7), so the margin keeps every pair's clipped ``c`` at exactly 1.
_BEYOND_SUPPORT_MARGIN = 1.0 + 2.0**-12


def _ferrers3_newton_factors(
    r_sq: Array,
    active: Array,
    params: Any,
    kernel: str,
    *,
    potential: bool = False,
) -> tuple[Array, Optional[Array], None]:
    """:func:`masked_pair_factors`' ``"ferrers3"`` values on pairs beyond the support.

    Past the support the clipped ``c = min(r^2 / h^2, 1)`` is exactly ``1``, so
    :func:`jaccpot.softening.pair_factors` returns ``(1 + 0 R(c)) s^3 = s^3`` and
    ``s`` with ``s = rsqrt(max(r^2, h^2))``. This computes those, op for op, without
    the polynomials: on pairs whose ``fl(r^2 / h^2)`` is at least ``1`` the values
    are the polynomial's, bit for bit. The caller guarantees that
    (:func:`_beyond_support`).

    Parameters
    ----------
    r_sq : Array
        Squared separations, softening NOT added.
    active : Array
        Live pairs, broadcastable to ``r_sq``.
    params : Any
        ``(h^2, 1/h^2)`` (:func:`jaccpot.softening.softening_params_from_sq`).
    kernel : str
        ``"ferrers3"`` (the signature is :func:`masked_pair_factors`').
    potential : bool
        Also return the potential factor. Static.

    Returns
    -------
    tuple[Array, Optional[Array], None]
        ``(g, psi or None, None)``, zero on inactive pairs.

    Raises
    ------
    ValueError
        For any other kernel (Wendland's ``c`` goes through a square root).
    """
    if kernel != "ferrers3":
        raise ValueError(f"the tile skip is ferrers3's; got {kernel!r}")
    safe = jnp.where(active, r_sq, 1.0)
    s = lax.rsqrt(jnp.maximum(safe, params[0]))
    g = jnp.where(active, s * s * s, 0.0)
    return g, (jnp.where(active, s, 0.0) if potential else None), None


def _leaf_box_kernel(
    pm_ref: KernelRef,
    start_ref: KernelRef,
    count_ref: KernelRef,
    box_ref: KernelRef,
    *,
    lanes: int,
) -> None:
    """Each leaf's bounding box: ``B`` leaves per program, ``lanes`` particles a step.

    Parameters
    ----------
    pm_ref : KernelRef
        ``(N + pad, 4)`` sorted x, y, z, mass.
    start_ref : KernelRef
        ``(B,)`` block of first particles.
    count_ref : KernelRef
        ``(B,)`` block of particle counts (``0``: an empty box).
    box_ref : KernelRef
        ``(B, 8)`` output block: ``lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, 0, 0``.
    lanes : int
        Particles per leaf per step (a power of two). Static.

    Returns
    -------
    None
        Writes the output block.
    """
    start = start_ref[...]
    count = count_ref[...]
    lane = lax.broadcasted_iota(start.dtype, (start.shape[0], lanes), 1)

    def body(t: Array, acc: tuple) -> tuple:
        off = t * lanes + lane
        valid = off < count[:, None]
        idx = jnp.where(valid, start[:, None] + off, 0)
        out = []
        for k in range(3):
            p = pm_ref[idx, k]
            lo = jnp.min(jnp.where(valid, p, jnp.inf), axis=1)
            hi = jnp.max(jnp.where(valid, p, -jnp.inf), axis=1)
            out += [jnp.minimum(acc[2 * k], lo), jnp.maximum(acc[2 * k + 1], hi)]
        return tuple(out)

    trips = (jnp.max(count) + (lanes - 1)) // lanes
    init = tuple(
        jnp.full(start.shape, v, pm_ref.dtype) for v in (jnp.inf, -jnp.inf) * 3
    )
    acc = lax.fori_loop(0, trips, body, init)
    for k in range(6):
        box_ref[:, k] = acc[k]
    for k in range(6, 8):
        box_ref[:, k] = jnp.zeros(start.shape, pm_ref.dtype)


def _leaf_boxes(
    pm: Array, leaf_start: Array, leaf_count: Array, *, interpret: bool
) -> Array:
    """Per-leaf bounding boxes for the tile skip, ``(L', 8)`` with ``L' >= L``.

    One more read of the particles; 32 B per leaf.

    Parameters
    ----------
    pm : Array
        ``(N + pad, 4)`` sorted x, y, z, mass.
    leaf_start : Array
        ``(L,)`` int32 first particle per leaf.
    leaf_count : Array
        ``(L,)`` int32 particles per leaf.
    interpret : bool
        Pallas interpret mode.

    Returns
    -------
    Array
        Rows ``lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, 0, 0``; an empty leaf's box is
        ``(inf, -inf)`` on every axis.
    """
    block, lanes = 128, 8
    L = int(leaf_start.shape[0])
    Lp = -(-L // block) * block
    start = jnp.pad(leaf_start, (0, Lp - L))
    count = jnp.pad(leaf_count, (0, Lp - L))

    def _full(arr: Array) -> Any:
        shp = tuple(arr.shape)
        return pl.BlockSpec(shp, (lambda *_: (0,) * len(shp)))

    return pl.pallas_call(
        functools.partial(_leaf_box_kernel, lanes=lanes),
        grid=(Lp // block,),
        in_specs=[
            _full(pm),
            pl.BlockSpec((block,), lambda i: (i,)),
            pl.BlockSpec((block,), lambda i: (i,)),
        ],
        out_specs=pl.BlockSpec((block, 8), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((Lp, 8), pm.dtype),
        compiler_params=plgpu.CompilerParams(num_warps=4, num_stages=1),
        interpret=bool(interpret),
        name=f"nearfield_leaf_boxes_b{block}_k{lanes}",
    )(pm, start, count)


def _beyond_support(
    box_ref: Union[KernelRef, Array], sid: Union[int, Array], t_box: tuple, p1: Array
) -> Array:
    """Whether every particle of leaf ``sid`` lies beyond the support of ``t_box``.

    For a target in the box, ``|fl(t - s)| >= max(fl(lo_s - hi_t), fl(lo_t - hi_s),
    0)`` on each axis (rounding is monotone), so every pair's squared separation is
    at least the boxes' squared gap, up to the roundings of the two sums of squares
    (:data:`_BEYOND_SUPPORT_MARGIN`).

    Parameters
    ----------
    box_ref : Union[KernelRef, Array]
        The per-leaf boxes (:func:`_leaf_boxes`): the kernel's ref, or the array.
    sid : Union[int, Array]
        Source leaf (scalar).
    t_box : tuple
        ``((lo, hi),) * 3`` of the target leaf (scalars).
    p1 : Array
        ``1 / h^2``.

    Returns
    -------
    Array
        Scalar bool.
    """
    gap_sq = None
    for k, (t_lo, t_hi) in enumerate(t_box):
        s_lo, s_hi = box_ref[sid, 2 * k], box_ref[sid, 2 * k + 1]
        g = jnp.maximum(jnp.maximum(s_lo - t_hi, t_lo - s_hi), 0.0)
        gap_sq = g * g if gap_sq is None else gap_sq + g * g
    return gap_sq * p1 >= _BEYOND_SUPPORT_MARGIN


def leafpair_chunk_capacity(edge_capacity: int, num_leaves: int, chunk: int) -> int:
    """Static number of chunk programs that can never overflow.

    Parameters
    ----------
    edge_capacity : int
        Length of the flat neighbour array (the directed near-pair cap).
    num_leaves : int
        Number of target leaves (rows).
    chunk : int
        Entries per chunk.

    Returns
    -------
    int
        ``ceil(edge_capacity / chunk) + num_leaves``: each row rounds up to a
        whole chunk at most once and every row has at least one chunk (for the
        self term), so the sum of per-row chunk counts is bounded by this.
    """
    chunk = max(1, int(chunk))
    return (int(edge_capacity) + chunk - 1) // chunk + int(num_leaves)


@jaxtyped(typechecker=beartype)
def build_leafpair_chunk_table(
    # `_` and not `leaves+1`, though that is what it is: jaxtyping evaluates a
    # symbolic axis only against names already bound, and `offsets` PRECEDES
    # `counts` here, so `leaves` is unbound at that point ("Cannot process
    # symbolic axis 'leaves+1' as some axis names have not been processed").
    # The same constraint is documented in runtime/_adaptive_policy.py and
    # nearfield/_large_n_blocks.py. A bare `leavesp1` reads as a forward
    # reference to flake8 and trips F821.
    offsets: Int[Array, "_"],
    counts: Int[Array, "leaves"],
    *,
    chunk: int,
    capacity: int,
) -> LeafPairChunkTable:
    """Split every leaf's CSR row into chunks of at most ``chunk`` entries.

    A leaf with an empty row still gets ONE chunk (``count == 0``,
    ``is_first == 1``) so its self term has a program to run on.

    Parameters
    ----------
    offsets : Int[Array, '_']
        CSR row starts, ``num_leaves + 1`` entries.
    counts : Int[Array, 'leaves']
        Row lengths (``offsets[1:] - offsets[:-1]``; passed separately because
        the callers already hold them).
    chunk : int
        Entries per chunk. Static.
    capacity : int
        Static table length; use :func:`leafpair_chunk_capacity` so it cannot
        overflow. Rows beyond the live prefix are padding.

    Returns
    -------
    LeafPairChunkTable
        The chunk table, every field of length ``capacity``.
    """
    idx = counts.dtype
    chunk_i = jnp.asarray(int(chunk), idx)
    num_leaves = int(counts.shape[0])
    capacity = int(capacity)
    per_leaf = jnp.maximum(jnp.asarray(1, idx), (counts + chunk_i - 1) // chunk_i)
    ends = jnp.cumsum(per_leaf, dtype=idx)  # inclusive
    first = ends - per_leaf  # exclusive
    c = jnp.arange(capacity, dtype=idx)
    # leaf of chunk c: the first row whose inclusive end exceeds c
    leaf = jnp.searchsorted(ends, c, side="right", method=searchsorted_method()).astype(
        idx
    )
    valid = leaf < jnp.asarray(num_leaves, idx)
    leaf_safe = jnp.minimum(leaf, jnp.asarray(max(num_leaves - 1, 0), idx))
    k = c - first[leaf_safe]
    start = offsets[leaf_safe] + k * chunk_i
    count = jnp.clip(counts[leaf_safe] - k * chunk_i, 0, chunk_i)
    is_first = (k == 0) & valid
    return LeafPairChunkTable(
        leaf=jnp.where(valid, leaf, jnp.asarray(-1, idx)).astype(idx),
        start=jnp.where(valid, start, jnp.asarray(0, idx)).astype(idx),
        count=jnp.where(valid, count, jnp.asarray(0, idx)).astype(idx),
        is_first=is_first.astype(idx),
    )


def _nearfield_leafpair_csr_kernel(
    table_pos_ref: KernelRef,
    table_mass_ref: KernelRef,
    table_mask_ref: KernelRef,
    leaf_count_ref: KernelRef,
    neighbors_ref: KernelRef,
    chunk_leaf_ref: KernelRef,
    chunk_start_ref: KernelRef,
    chunk_count_ref: KernelRef,
    chunk_first_ref: KernelRef,
    softening_ref: KernelRef,
    g_ref: KernelRef,
    out_ref: KernelRef,
    *,
    leaf_width: int,
    subtile: int,
    accum_dtype: Any,
    out_dtype: Any,
    include_self: bool,
    softening_kernel: str = "plummer",
    fourth: str = "potential",
    fast_reciprocal: bool = False,
    per_particle_softening: bool = False,
    softening_combine: str = "max",
) -> None:
    """One CSR row chunk against one target subtile of its leaf.

    Parameters
    ----------
    table_pos_ref : KernelRef
        FULL particle position table ``(L, W, _POS_WIDTH)``: the target tile is
        a dynamic ``pl.ds`` load at the chunk's leaf and every source leaf is
        gathered by id.
    table_mass_ref : KernelRef
        Full mass table ``(L, W)``.
    table_mask_ref : KernelRef
        Full validity table ``(L, W)``.
    leaf_count_ref : KernelRef
        Occupancy per leaf ``(L,)``; the source and target loops run to it
        instead of the padded width.
    neighbors_ref : KernelRef
        Flat neighbour array of LEAF indices ``(E,)``.
    chunk_leaf_ref : KernelRef
        Chunk table: target leaf per chunk ``(C,)``, ``-1`` = padding.
    chunk_start_ref : KernelRef
        Chunk table: first entry in ``neighbors`` ``(C,)``.
    chunk_count_ref : KernelRef
        Chunk table: live entries ``(C,)``.
    chunk_first_ref : KernelRef
        Chunk table: ``1`` on each leaf's first chunk ``(C,)``.
    softening_ref : KernelRef
        ``(2,)`` softening parameters
        (:func:`jaccpot.softening.softening_params_from_sq`; ``[eps^2, 0]`` for
        Plummer).
    g_ref : KernelRef
        Gravitational constant ``(1,)``.
    out_ref : KernelRef
        **Output** ``(1, Bt, _OUT_WIDTH)``: the chunk's partial acceleration
        (lanes 0:3) and potential (lane 3) for this subtile.
    leaf_width : int
        ``W``. Static.
    subtile : int
        ``Bt``. Static.
    accum_dtype : Any
        ``None`` = accumulate in the input dtype; else the wide dtype of the
        cross-leaf accumulator (float32 partial per source leaf).
    out_dtype : Any
        Dtype of ``out_ref`` (the wide dtype when ``accum_dtype`` is set, so
        the caller's reduce sees the full precision).
    include_self : bool
        Add the leaf's own particles, diagonal removed, on its first chunk.
    softening_kernel : str
        The pair kernel, static (:mod:`jaccpot.softening`).
    fourth : str
        What lane 3 accumulates: ``"potential"`` (``-G m psi``, the default) or
        ``"force_scale"`` (eq (16b)'s ``G m / (r^2 + eps^2)``,
        :func:`_force_scale_term`, the sorted kernel's lane). Static.
    fast_reciprocal : bool
        ``"force_scale"`` only: :func:`_force_scale_term`'s Triton reciprocal.
        Static.

    Returns
    -------
    None
        The result is the write to ``out_ref``.
    """
    c = pl.program_id(0)
    sub = pl.program_id(1)
    bt = int(subtile)
    tl = chunk_leaf_ref[c]
    live = tl >= 0
    tl_safe = jnp.maximum(tl, 0)
    off = sub * bt
    lanes = pl.ds(off, bt)
    tcount = leaf_count_ref[tl_safe]

    # The block is written whatever happens; the work below only runs for a
    # live chunk whose target subtile holds at least one particle. Cell leaves
    # average 18 of 64 slots at N=2e5, so the second subtile of most leaves is
    # empty and used to loop over every source for nothing.
    zeros_bt = jnp.zeros((bt,), out_dtype)
    for comp in range(4):
        out_ref[0, :, comp] = zeros_bt

    @pl.when(live & (off < tcount))
    def _work():
        tx = table_pos_ref[tl_safe, lanes, 0]
        ty = table_pos_ref[tl_safe, lanes, 1]
        tz = table_pos_ref[tl_safe, lanes, 2]
        tvalid = table_mask_ref[tl_safe, lanes]
        if per_particle_softening:
            ts0 = softening_ref[tl_safe, lanes, 0]
            ts1 = softening_ref[tl_safe, lanes, 1]
            soft = None
            soft_params = None
        else:
            ts0 = None
            ts1 = None
            soft = softening_ref[0]
            soft_params = (soft, softening_ref[1])
        g_value = g_ref[0]

        zero = jnp.zeros_like(tx)
        wide = accum_dtype is not None
        acc0 = (
            tuple(jnp.zeros(tx.shape, accum_dtype) for _ in range(4))
            if wide
            else (zero, zero, zero, zero)
        )

        def _leaf_pass(sid, acc, exclude_lane=None):
            # The rectangle kernel's lane body, op for op (nearfield_fused_leaf.py),
            # so the two lanes agree to float32 summation order. The loop runs to
            # the source leaf's occupancy (its live slots are a prefix): the
            # skipped slots were masked to exact zeros, so the sums are unchanged.
            def _lane_body(j, acc):
                acc_x, acc_y, acc_z, acc_p = acc
                sx = table_pos_ref[sid, j, 0]
                sy = table_pos_ref[sid, j, 1]
                sz = table_pos_ref[sid, j, 2]
                sm = table_mass_ref[sid, j]
                lane_valid = table_mask_ref[sid, j]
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
                    pair_soft_params = combine_pair_softening_params(
                        ts0, ts1, ss0, ss1, softening_kernel, softening_combine
                    )
                    pair_soft0 = pair_soft_params[0]
                else:
                    pair_soft_params = soft_params
                    pair_soft0 = soft
                inv_dist3, inv_r, _ = masked_pair_factors(
                    r2, active, pair_soft_params, softening_kernel, potential=True
                )
                scale = -g_value * inv_dist3 * sm
                acc_x = acc_x + scale * dx
                acc_y = acc_y + scale * dy
                acc_z = acc_z + scale * dz
                if fourth == "force_scale":
                    acc_p = acc_p + g_value * _force_scale_term(
                        r2,
                        pair_soft0,
                        active,
                        sm,
                        softening_kernel,
                        fast_reciprocal=fast_reciprocal,
                    )
                else:
                    acc_p = acc_p - g_value * inv_r * sm
                return (acc_x, acc_y, acc_z, acc_p)

            scount = leaf_count_ref[sid]
            if not wide:
                return lax.fori_loop(0, scount, _lane_body, acc)
            part = lax.fori_loop(0, scount, _lane_body, (zero, zero, zero, zero))
            return tuple(a + q.astype(accum_dtype) for a, q in zip(acc, part))

        start = chunk_start_ref[c]
        cnt = chunk_count_ref[c]

        def _slot_body(s, acc):
            sid = neighbors_ref[start + s]
            return _leaf_pass(sid, acc)

        # Traced trip count: padding chunks and short rows cost one comparison,
        # not ``chunk`` predicated iterations.
        acc = lax.fori_loop(0, cnt, _slot_body, acc0)

        if include_self:
            lane_idx = off + lax.broadcasted_iota(jnp.int32, (bt,), 0)

            def _self_pass(acc):
                return _leaf_pass(tl_safe, acc, exclude_lane=lane_idx)

            acc = lax.cond(chunk_first_ref[c] != 0, _self_pass, lambda acc: acc, acc)

        acc_x, acc_y, acc_z, acc_p = acc
        if wide and out_dtype != accum_dtype:
            acc_x = acc_x.astype(out_dtype)
            acc_y = acc_y.astype(out_dtype)
            acc_z = acc_z.astype(out_dtype)
            acc_p = acc_p.astype(out_dtype)
        zero_out = jnp.zeros_like(acc_x)
        out_ref[0, :, 0] = jnp.where(tvalid, acc_x, zero_out)
        out_ref[0, :, 1] = jnp.where(tvalid, acc_y, zero_out)
        out_ref[0, :, 2] = jnp.where(tvalid, acc_z, zero_out)
        out_ref[0, :, 3] = jnp.where(tvalid, acc_p, zero_out)


@jaxtyped(typechecker=beartype)
def nearfield_leafpair_csr_pallas(
    leaf_positions: Float[Array, "leaves w 3"],
    leaf_masses: Float[Array, "leaves w"],
    leaf_mask: Bool[Array, "leaves w"],
    neighbors: Int[Array, "edges"],
    chunks: LeafPairChunkTable,
    *,
    softening_sq: Array,
    G: Array,
    chunk: int,
    num_warps: int | None = None,
    num_stages: int = 1,
    target_subtile: int | None = None,
    interpret: bool = False,
    accum: str = "input",
    include_self: bool = True,
    num_target_leaves: int | None = None,
    softening_kernel: Optional[str] = None,
    with_force_scale: bool = False,
    ordered_rows: bool = False,
    softening_combine: Optional[str] = None,
) -> Array:
    """Leaf-pair near field from a neighbour CSR, one Pallas program per row chunk.

    Parameters
    ----------
    leaf_positions : Float[Array, 'leaves w 3']
        Particle coordinates per leaf ``(L, W, 3)`` -- targets and the source
        gather table alike.
    leaf_masses : Float[Array, 'leaves w']
        Particle masses ``(L, W)``.
    leaf_mask : Bool[Array, 'leaves w']
        Which slots hold a real particle ``(L, W)``.
    neighbors : Int[Array, 'edges']
        Flat neighbour array of LEAF indices (``0 <= id < L``); entries past the
        rows' live ranges are never read.
    chunks : LeafPairChunkTable
        From :func:`build_leafpair_chunk_table` over this CSR.
    softening_sq : Array
        Scalar squared softening length.
    G : Array
        Scalar gravitational constant.
    chunk : int
        Entries per chunk, the value the table was built with. Static.
    num_warps : int | None
        Triton warps per program; ``None`` = ``max(1, Bt // 32)``.
    num_stages : int
        Triton pipelining depth.
    target_subtile : int | None
        Targets per program (``Bt``); ``None`` = 32, clamped to ``W``.
    interpret : bool
        Pallas interpret mode (CPU semantics).
    accum : str
        ``"input"`` (one float32 accumulator) or ``"wide"`` (float64 across
        source leaves, float32 within one) -- see the rectangle kernel.
    include_self : bool
        Add the intra-leaf term on each leaf's first chunk. Default True: the
        CSR never lists a leaf in its own row (the walk emits near pairs for
        ``different_nodes`` only).
    num_target_leaves : int | None
        Number of leading leaf rows that are TARGETS. ``None`` (default) means all
        ``L``, the single-tree case. Static.

        For the one-sided distributed lane the pool is ``[local ; halo]`` and only
        the local prefix receives, so ``L_source = L_local + L_halo`` while
        ``L_target = L_local``. The grid needs no help -- it comes from the chunk
        table, which is built over the target rows -- but the tail ``segment_sum``
        otherwise allocates ``L + 1`` segments and returns ``L`` rows, of which the
        halo ones are zero and then discarded.

        The chunk table must cover only rows below this bound. A chunk naming a
        higher row is dropped by the ``segment_sum``, as an out-of-range row is
        today; nothing can check that here because the table is traced.
    softening_kernel : Optional[str]
        The pair kernel (:mod:`jaccpot.softening`); ``None`` gives the default.
    with_force_scale : bool
        Lane 3 holds eq (16b)'s near-field force scale ``sum G m / (r^2 +
        eps^2)`` (:func:`_force_scale_term`, as the sorted kernel's
        ``with_force_scale`` lane) instead of the potential: the multi-GPU lane's
        cross-domain near term under ``mac_type='dehnen_error'``. ``False``
        (default): the potential, the kernel unchanged. Static.
    ordered_rows : bool
        Sum each row's chunk partials in one fixed order
        (:func:`_sum_chunks_in_fixed_order`) instead of the ``segment_sum``, whose
        order within a row of three or more chunks is the atomics' on a GPU: the
        same bits on every run. The table must be built over exactly the
        ``num_target_leaves`` target rows (each owns a first chunk). ``False``
        (default): the ``segment_sum``. For the multi-GPU lane's cross near term
        (:func:`jaccpot.distributed.cross.cross_near_acceleration`). Static.

    Returns
    -------
    Array
        ``(num_target_leaves, W, _OUT_WIDTH)``: acceleration lanes 0:3, potential
        (or, ``with_force_scale``, the force scale) lane 3, in the input dtype.

    Raises
    ------
    RuntimeError
        If Pallas or its Triton backend could not be imported.
    ValueError
        If ``num_target_leaves`` lies outside ``[0, L]``.
    """
    if pl is None or plgpu is None:
        raise RuntimeError("jax.experimental.pallas is not available")

    leaf_positions = jnp.asarray(leaf_positions)
    dtype = leaf_positions.dtype
    leaf_masses = jnp.asarray(leaf_masses, dtype=dtype)
    leaf_mask = jnp.asarray(leaf_mask, dtype=bool)
    num_leaves = int(leaf_positions.shape[0])
    leaf_width = int(leaf_positions.shape[1])
    _require_shape("leaf_masses", leaf_masses, (num_leaves, leaf_width))
    _require_shape("leaf_mask", leaf_mask, (num_leaves, leaf_width))
    capacity = int(chunks.leaf.shape[0])
    for name in ("start", "count", "is_first"):
        _require_shape(f"chunks.{name}", getattr(chunks, name), (capacity,))
    if num_leaves == 0 or leaf_width == 0:
        return jnp.zeros((num_leaves, leaf_width, _OUT_WIDTH), dtype=dtype)

    idx = chunks.leaf.dtype
    neighbors = jnp.asarray(neighbors, dtype=idx)
    softening_kernel = resolve_softening_kernel(softening_kernel)
    combine_rule = resolve_softening_combine(softening_combine)
    per_particle = int(jnp.ndim(softening_sq)) == 2
    if per_particle:
        _require_shape(
            "softening_sq", jnp.asarray(softening_sq), (num_leaves, leaf_width)
        )
        softening_sq_arr = per_particle_softening_params_from_sq(
            softening_kernel, softening_sq, combine=combine_rule, dtype=dtype
        )
    else:
        softening_sq_arr = softening_params_from_sq(
            softening_kernel, softening_sq, dtype
        )
    g_arr = jnp.asarray([G], dtype=dtype)

    pos_padded = jnp.pad(leaf_positions, ((0, 0), (0, 0), (0, _POS_WIDTH - 3)))
    bt = _resolve_subtile(target_subtile, leaf_width)
    width_pad = ((leaf_width + bt - 1) // bt) * bt
    n_sub = width_pad // bt
    pad_t = width_pad - leaf_width
    if pad_t:
        # The target tile is loaded with ``pl.ds`` from the same table the
        # sources come from, so pad the table itself; padded lanes are masked.
        pos_padded = jnp.pad(pos_padded, ((0, 0), (0, pad_t), (0, 0)))
        leaf_masses = jnp.pad(leaf_masses, ((0, 0), (0, pad_t)))
        leaf_mask = jnp.pad(leaf_mask, ((0, 0), (0, pad_t)))
        if per_particle:
            softening_sq_arr = jnp.pad(softening_sq_arr, ((0, 0), (0, pad_t), (0, 0)))
    if num_warps is None:
        num_warps = max(1, bt // 32)
    accum_dtype = _resolve_accum_dtype(accum, dtype)
    partial_dtype = accum_dtype if accum_dtype is not None else dtype
    include_self = bool(include_self)

    fourth_lane = (
        {}
        if not with_force_scale
        else dict(
            fourth="force_scale",
            # the division's bits at half its cost, as the sorted kernel's lane
            fast_reciprocal=(not interpret) and jnp.dtype(dtype) == jnp.float32,
        )
    )

    def _kernel(*refs):
        return _nearfield_leafpair_csr_kernel(
            *refs,
            leaf_width=width_pad,
            subtile=bt,
            accum_dtype=accum_dtype,
            out_dtype=partial_dtype,
            include_self=include_self,
            softening_kernel=softening_kernel,
            per_particle_softening=per_particle,
            softening_combine=combine_rule,
            **fourth_lane,
        )

    def _full(arr: Array) -> pl.BlockSpec:
        shp = tuple(arr.shape)
        return pl.BlockSpec(shp, (lambda *_: (0,) * len(shp)))

    # one past the last live slot of each leaf: the source loops run to it
    slot_no = jnp.arange(width_pad, dtype=jnp.int32)[None, :] + 1
    leaf_count = jnp.max(
        jnp.where(leaf_mask, slot_no, jnp.zeros_like(slot_no)), axis=1
    ).astype(jnp.int32)
    soft_spec = (
        _full(softening_sq_arr)
        if per_particle
        else pl.BlockSpec((2,), lambda c, sub: (0,))
    )
    kernel = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct(
            (capacity, width_pad, _OUT_WIDTH), partial_dtype
        ),
        in_specs=[
            _full(pos_padded),
            _full(leaf_masses),
            _full(leaf_mask),
            _full(leaf_count),
            _full(neighbors),
            _full(chunks.leaf),
            _full(chunks.start),
            _full(chunks.count),
            _full(chunks.is_first),
            soft_spec,
            pl.BlockSpec((1,), lambda c, sub: (0,)),
        ],
        out_specs=pl.BlockSpec((1, bt, _OUT_WIDTH), lambda c, sub: (c, sub, 0)),
        grid=(capacity, n_sub),
        compiler_params=plgpu.CompilerParams(
            num_warps=int(num_warps), num_stages=int(num_stages)
        ),
        interpret=bool(interpret),
        name=(
            f"nearfield_leafpair_csr_t{bt}_c{int(chunk)}_w{leaf_width}_a{accum}"
            f"{'_self' if include_self else ''}"
            f"{'' if softening_kernel == 'plummer' else '_' + softening_kernel}"
            f"{'_fb' if with_force_scale else ''}"
            f"{f'_pps_{combine_rule}' if per_particle else ''}"
        ),
    )
    partials = kernel(
        pos_padded,
        leaf_masses,
        leaf_mask,
        leaf_count,
        neighbors,
        chunks.leaf,
        chunks.start,
        chunks.count,
        chunks.is_first,
        softening_sq_arr,
        g_arr,
    )
    # Sorted segment sum onto the leaves: chunks of one leaf are consecutive.
    # Padding chunks (exact zeros) get the out-of-range id n_tgt and are DROPPED by
    # the scatter. They used to land on one extra segment that was sliced off --
    # the same result, but at a capacity-sized table most chunks are padding, and
    # every one of them was an atomic add onto that single row: 10 ms of a 74 ms
    # force at 1e6 particles per A100 (520k of 655k chunks, one row of 256 floats).
    n_tgt = num_leaves if num_target_leaves is None else int(num_target_leaves)
    if not (0 <= n_tgt <= num_leaves):
        raise ValueError(
            f"num_target_leaves must lie in [0, {num_leaves}], got {n_tgt}"
        )
    seg = jnp.where(chunks.leaf < 0, jnp.asarray(n_tgt, idx), chunks.leaf)
    if ordered_rows:
        out = _sum_chunks_in_fixed_order(partials, seg, chunks.is_first, n_tgt)
    else:
        out = jax.ops.segment_sum(
            partials,
            seg,
            num_segments=n_tgt,
            indices_are_sorted=True,
            mode=jax.lax.GatherScatterMode.FILL_OR_DROP,
        )
    out = out.astype(dtype)
    if pad_t:
        out = out[:, :leaf_width, :]
    return out


def _sum_chunks_in_fixed_order(
    partials: Array, rows: Array, is_first: Array, num_rows: int
) -> Array:
    """Each row's chunk partials summed in one fixed order, without a colliding scatter.

    ``jax.ops.segment_sum`` over the chunk table is ONE scatter-add, and on a GPU
    the order in which a row's chunks land is the atomics': a row of three or more
    chunks (more than ``2 * chunk`` neighbours) rounds differently run to run (two
    addends commute exactly). The chunks of a row are consecutive in the table
    (:func:`build_leafpair_chunk_table`): each row's first chunk is gathered, its
    later chunks -- compacted in table order into the table's slack, at most
    ``capacity - num_rows`` of them when every row owns a first chunk -- are summed
    by one segmented ``associative_scan`` (a fixed tree of additions, the same on
    every backend and run), and that sum is added to the first. A row of one or two
    chunks keeps the ``segment_sum``'s bits; a longer one is ``p_0 + (p_1 + ...
    + p_k)`` in the scan's tree order. No loop and no host round trip: a traced
    loop over the ranks cost one device-to-host sync per rank (6.5-7x the
    ``segment_sum``'s median time on a shared A100).

    Parameters
    ----------
    partials : Array
        ``(capacity, W, k)`` one partial per chunk.
    rows : Array
        ``(capacity,)`` each chunk's row; ``num_rows`` for a chunk to drop.
    is_first : Array
        ``(capacity,)`` nonzero on each row's first chunk.
    num_rows : int
        Output rows; the table is built over exactly these. Static.

    Returns
    -------
    Array
        ``(num_rows, W, k)``, in ``partials``' dtype.
    """
    idx = rows.dtype
    capacity = int(rows.shape[0])
    c = jnp.arange(capacity, dtype=idx)
    live = rows < num_rows
    rank = c - lax.cummax(jnp.where(is_first > 0, c, jnp.asarray(0, idx)))
    zero = jnp.zeros((), partials.dtype)
    first = (
        jnp.full((num_rows,), capacity, idx)
        .at[jnp.where(live & (rank == 0), rows, num_rows)]
        .set(c, mode="drop")
    )
    out = jnp.where(
        (first < capacity)[:, None, None],
        partials[jnp.minimum(first, capacity - 1)],
        zero,
    )
    slack = capacity - int(num_rows)
    if slack <= 0:
        return out
    later = live & (rank > 0)
    slot = jnp.where(later, jnp.cumsum(later, dtype=idx) - 1, slack)
    chunk_of = jnp.full((slack,), capacity, idx).at[slot].set(c, mode="drop")
    held = chunk_of < capacity
    take = jnp.minimum(chunk_of, capacity - 1)
    later_rows = jnp.where(held, rows[take], num_rows)
    values = jnp.where(held[:, None, None], partials[take], zero)
    change = later_rows[1:] != later_rows[:-1]
    starts = jnp.concatenate([jnp.ones((1,), bool), change])
    ends = jnp.concatenate([change, jnp.ones((1,), bool)])

    def segmented_add(
        a: tuple[Array, Array], b: tuple[Array, Array]
    ) -> tuple[Array, Array]:
        # a segment starting in `b` drops everything before it (where, not a
        # multiply: nothing from another row reaches this one's bits)
        return a[0] | b[0], jnp.where(b[0][:, None, None], b[1], a[1] + b[1])

    _, summed = lax.associative_scan(segmented_add, (starts, values))
    # each row's last later chunk holds the row's later sum; rows are distinct
    tgt = jnp.where(held & ends, later_rows, num_rows)
    extra = jnp.zeros_like(out).at[tgt].set(summed, mode="drop")
    has_extra = jnp.zeros((num_rows,), bool).at[tgt].set(True, mode="drop")
    return jnp.where(has_extra[:, None, None], out + extra, out)


def _nearfield_leafpair_csr_sorted_kernel(
    pm_ref: KernelRef,
    leaf_start_ref: KernelRef,
    leaf_count_ref: KernelRef,
    neighbors_ref: KernelRef,
    chunk_leaf_ref: KernelRef,
    chunk_start_ref: KernelRef,
    chunk_count_ref: KernelRef,
    chunk_first_ref: KernelRef,
    softening_ref: KernelRef,
    g_ref: KernelRef,
    *out_refs: KernelRef,
    subtile: int,
    out_dtype: Any,
    include_self: bool,
    direct: bool,
    num_out: int,
    source_tile: int = 0,
    source_flags: str = "",
    softening_kernel: str = "plummer",
    fourth: str = "potential",
    tile_skip: bool = False,
    fast_reciprocal: bool = False,
    per_particle_softening: bool = False,
    softening_combine: str = "max",
) -> None:
    """:func:`_nearfield_leafpair_csr_kernel` reading the SORTED particle array.

    The table kernel reads ``(L, W)`` tables gathered from the particles every
    force (positions, masses, mask: ~60 B per particle on cell leaves, which
    pad ~20 particles into 64 slots). A leaf's particles are a contiguous range
    of the Morton-sorted array, so here the target tile is ``pm[start + off :
    start + off + Bt]`` and source particle ``j`` of leaf ``sid`` is
    ``pm[start[sid] + j]``. The lane body, the loop bounds (the leaf's count)
    and the order of every sum are the table kernel's, so the result is the
    same to the bit.

    Parameters
    ----------
    pm_ref : KernelRef
        ``(N + Wpad, 4)``: x, y, z, mass in sorted order; the rows past ``N`` are
        zero (a target tile of the last leaf may read into them; masked).
    leaf_start_ref : KernelRef
        First particle of each leaf ``(L,)``.
    leaf_count_ref : KernelRef
        Particles per leaf ``(L,)``.
    neighbors_ref : KernelRef
        Flat neighbour array of LEAF indices ``(E,)``.
    chunk_leaf_ref : KernelRef
        Chunk table: target leaf per chunk ``(C,)``, ``-1`` = padding.
    chunk_start_ref : KernelRef
        Chunk table: first entry in ``neighbors`` ``(C,)``.
    chunk_count_ref : KernelRef
        Chunk table: live entries ``(C,)``.
    chunk_first_ref : KernelRef
        Chunk table: ``1`` on each leaf's first chunk ``(C,)``.
    softening_ref : KernelRef
        ``(2,)`` softening parameters
        (:func:`jaccpot.softening.softening_params_from_sq`; ``[eps^2, 0]`` for
        Plummer).
    g_ref : KernelRef
        Gravitational constant ``(1,)``.
    *out_refs : KernelRef
        Blocked (``direct=False``, the pieces of rows past the row limit): ONE
        ``(1, Bt, num_out)`` block of the per-chunk partials, as the table
        kernel's. Direct: ``num_out`` aliased
        zero inputs (unused here) then ``num_out`` whole ``(N,)`` outputs -- x,
        y, z (, potential) in particle order -- that each live target lane is
        stored into, once.
    subtile : int
        ``Bt``. Static.
    out_dtype : Any
        Dtype of the per-chunk partials (blocked); the input dtype, which is
        also the accumulator's (single-precision accumulation only: the wide
        accumulator of the table kernel is not implemented here). Static.
    include_self : bool
        Add the leaf's own particles, diagonal removed, on its first chunk.
    direct : bool
        Store into particle-order outputs instead of a per-chunk block. Static.
    num_out : int
        ``4`` with the potential, ``3`` without (the potential is then not
        accumulated at all; x, y, z are computed op for op as with it). Static.
    source_tile : int
        ``0``: one source particle per loop iteration, a scalar load each (the
        table kernel's order). ``Bs > 0``: a source leaf in vector tiles of
        ``Bs`` particles, a ``(Bt, Bs)`` block of pairs per iteration summed over
        its sources. The sources of a block are added as one tree sum, so the
        row sum is a different single-precision rounding. Static.
    source_flags : str
        With ``source_tile``, any of: ``a`` accumulate ``(Bt, Bs)`` partials and
        sum over the sources once at the end, not per tile; ``r`` merge
        consecutive row entries whose particle ranges touch into one range, and
        load the next entry's leaf range one iteration ahead (``p``, the
        prefetch, is part of ``r``); ``l`` a leaner pair body (the source mask and
        ``-G`` folded into the masses once per tile, one select per pair: the
        diagonal adds exact zeros to the acceleration). ``a``, ``r`` and ``l``
        change the single-precision rounding. The prefetch alone (``p`` without
        ``r``) and ``g`` (the tile's operands through 2D index arrays) were
        removed in the 2026-10 cleanup (X5). Static.
    softening_kernel : str
        The pair kernel, static (:mod:`jaccpot.softening`).
    fourth : str
        What the fourth output lane holds when ``num_out == 4``: ``"potential"``
        (``-G m psi``) or ``"force_scale"`` (eq (16b)'s ``G m / (r^2 + eps^2)``,
        self excluded, see :func:`_force_scale_term`). Static.
    tile_skip : bool
        With a source tile and ``"ferrers3"``: a source range whose leaves all lie
        beyond the support of the target leaf (:func:`_beyond_support`, on the
        boxes of :func:`_leaf_boxes`, the first of ``out_refs`` then) takes the
        Newtonian factors instead of the polynomial
        (:func:`_ferrers3_newton_factors`: the same bits). Static.
    fast_reciprocal : bool
        The force-scale lane multiplies by the division's reciprocal instead of
        dividing (``_force_scale_term``; Triton float32, the same bits). Static.

    Returns
    -------
    None
        The result is the write to ``out_refs``.
    """
    skip_beyond = bool(tile_skip and source_tile and softening_kernel == "ferrers3")
    box_ref = None
    if skip_beyond:
        box_ref, *out_refs = out_refs
    c = pl.program_id(0)
    sub = pl.program_id(1)
    bt = int(subtile)
    tl = chunk_leaf_ref[c]
    live = tl >= 0
    tl_safe = jnp.maximum(tl, 0)
    off = sub * bt
    tcount = leaf_count_ref[tl_safe]
    tstart = leaf_start_ref[tl_safe]
    out_block = None if direct else out_refs[0]

    if out_block is not None:
        zeros_bt = jnp.zeros((bt,), out_dtype)
        for comp in range(num_out):
            out_block[0, :, comp] = zeros_bt

    @pl.when(live & (off < tcount))
    def _work():
        rows = pl.ds(tstart + off, bt)
        tx = pm_ref[rows, 0]
        ty = pm_ref[rows, 1]
        tz = pm_ref[rows, 2]
        lane = lax.broadcasted_iota(jnp.int32, (bt,), 0)
        lane_idx = off + lane
        tvalid = lane_idx < tcount
        if per_particle_softening:
            ts0 = softening_ref[rows, 0]
            ts1 = softening_ref[rows, 1]
            soft = None
            soft_params = None
        else:
            ts0 = None
            ts1 = None
            soft = softening_ref[0]
            soft_params = (soft, softening_ref[1])
        g_value = g_ref[0]

        zero = jnp.zeros_like(tx)
        acc0 = (zero,) * num_out

        def _leaf_pass(sid, acc, exclude_lane=None):
            sstart = leaf_start_ref[sid]

            def _lane_body(j, acc):
                row = sstart + j
                sx = pm_ref[row, 0]
                sy = pm_ref[row, 1]
                sz = pm_ref[row, 2]
                sm = pm_ref[row, 3]
                dx = tx - sx
                dy = ty - sy
                dz = tz - sz
                r2 = dx * dx + dy * dy + dz * dz
                # every source slot below the count is live, as in the table
                active = tvalid
                if exclude_lane is not None:
                    active = active & (exclude_lane != j)
                if per_particle_softening:
                    ss0 = softening_ref[row, 0]
                    ss1 = softening_ref[row, 1]
                    pair_soft_params = combine_pair_softening_params(
                        ts0, ts1, ss0, ss1, softening_kernel, softening_combine
                    )
                    pair_soft0 = pair_soft_params[0]
                else:
                    pair_soft_params = soft_params
                    pair_soft0 = soft
                inv_dist3, inv_r, _ = masked_pair_factors(
                    r2, active, pair_soft_params, softening_kernel, potential=True
                )
                scale = -g_value * inv_dist3 * sm
                new = (
                    acc[0] + scale * dx,
                    acc[1] + scale * dy,
                    acc[2] + scale * dz,
                )
                if num_out == 4:
                    if fourth == "force_scale":
                        new = new + (
                            acc[3]
                            + g_value
                            * _force_scale_term(
                                r2,
                                pair_soft0,
                                active,
                                sm,
                                softening_kernel,
                                fast_reciprocal=fast_reciprocal,
                            ),
                        )
                    else:
                        new = new + (acc[3] - g_value * inv_r * sm,)
                return new

            scount = leaf_count_ref[sid]
            return lax.fori_loop(0, scount, _lane_body, acc)

        if source_tile:
            bs = int(source_tile)
            s_lane = lax.broadcasted_iota(jnp.int32, (bs,), 0)
            acc2d = "a" in source_flags
            lean = "l" in source_flags
            if skip_beyond:
                # the target leaf's box, once per program
                t_box = tuple(
                    (box_ref[tl_safe, 2 * k], box_ref[tl_safe, 2 * k + 1])
                    for k in range(3)
                )
            if acc2d:
                acc0 = tuple(jnp.zeros((bt, bs), tx.dtype) for _ in range(num_out))

            def _leaf_pass(  # noqa: F811
                sid, acc, exclude_lane=None, rng=None, beyond=None
            ):
                if rng is None:
                    sstart = leaf_start_ref[sid]
                    scount = leaf_count_ref[sid]
                else:
                    sstart, scount = rng

                def _block(b, acc):
                    j0 = b * bs
                    srows = pl.ds(sstart + j0, bs)
                    sx = pm_ref[srows, 0]
                    sy = pm_ref[srows, 1]
                    sz = pm_ref[srows, 2]
                    sm = pm_ref[srows, 3]
                    j = j0 + s_lane
                    dx = tx[:, None] - sx[None, :]
                    dy = ty[:, None] - sy[None, :]
                    dz = tz[:, None] - sz[None, :]
                    r_sq = dx * dx + dy * dy + dz * dz
                    if per_particle_softening:
                        ss0 = softening_ref[srows, 0]
                        ss1 = softening_ref[srows, 1]
                        pair_soft_params = combine_pair_softening_params(
                            ts0[:, None],
                            ts1[:, None],
                            ss0[None, :],
                            ss1[None, :],
                            softening_kernel,
                            softening_combine,
                        )
                        j2 = j[None, :]
                        active = tvalid[:, None] & (j2 < scount)
                        if exclude_lane is not None:
                            active = active & (exclude_lane[:, None] != j2)
                        want_psi = num_out == 4 and fourth == "potential"
                        g_k, psi_k, _ = masked_pair_factors(
                            r_sq,
                            active,
                            pair_soft_params,
                            softening_kernel,
                            potential=want_psi,
                        )
                        gm = -g_value * sm[None, :]
                        scale = g_k * gm
                        terms = (scale * dx, scale * dy, scale * dz)
                        if num_out == 4 and fourth == "force_scale":
                            fb = g_value * _force_scale_term(
                                r_sq,
                                pair_soft_params[0],
                                active,
                                sm[None, :],
                                softening_kernel,
                                fast_reciprocal=fast_reciprocal,
                            )
                            terms = terms + (fb,)
                        elif num_out == 4:
                            terms = terms + (psi_k * gm,)
                    elif softening_kernel != "plummer":
                        dist_sq = r_sq + soft
                        j2 = j[None, :]
                        active = tvalid[:, None] & (j2 < scount)
                        want_psi = num_out == 4 and fourth == "potential"

                        def _factors(fn):
                            def _call(r):
                                g, psi, _ = fn(
                                    r,
                                    active,
                                    soft_params,
                                    softening_kernel,
                                    potential=want_psi,
                                )
                                return g, psi

                            return _call

                        if beyond is None:
                            g_k, psi_k = _factors(masked_pair_factors)(r_sq)
                        else:
                            g_k, psi_k = lax.cond(
                                beyond,
                                _factors(_ferrers3_newton_factors),
                                _factors(masked_pair_factors),
                                r_sq,
                            )
                        gm = -g_value * sm[None, :]
                        scale = g_k * gm
                        terms = (scale * dx, scale * dy, scale * dz)
                        if num_out == 4 and fourth == "force_scale":
                            live = active
                            if exclude_lane is not None:
                                live = live & (exclude_lane[:, None] != j2)
                            fb = g_value * _force_scale_term(
                                r_sq,
                                soft,
                                live,
                                sm[None, :],
                                softening_kernel,
                                fast_reciprocal=fast_reciprocal,
                            )
                            terms = terms + (fb,)
                        elif num_out == 4:
                            pot = psi_k * gm
                            if exclude_lane is not None:
                                pot = jnp.where(exclude_lane[:, None] == j2, 0.0, pot)
                            terms = terms + (pot,)
                    elif lean:
                        dist_sq = r_sq + soft
                        gm = jnp.where(j < scount, -g_value * sm, 0.0)
                        safe_dist_sq = jnp.where(r_sq > 0.0, dist_sq, 1.0)
                        inv_r = lax.rsqrt(safe_dist_sq)
                        inv_r_m = inv_r * gm[None, :]
                        scale = (inv_r * inv_r) * inv_r_m
                        terms = (scale * dx, scale * dy, scale * dz)
                        if num_out == 4:
                            if exclude_lane is not None:
                                same = exclude_lane[:, None] == j[None, :]
                                inv_r_m = jnp.where(same, 0.0, inv_r_m)
                            if fourth == "force_scale":
                                terms = terms + (-(inv_r * inv_r_m),)
                            else:
                                terms = terms + (inv_r_m,)
                    else:
                        dist_sq = r_sq + soft
                        j2 = j[None, :]
                        active = tvalid[:, None] & (j2 < scount)
                        if exclude_lane is not None:
                            active = active & (exclude_lane[:, None] != j2)
                        safe_dist_sq = jnp.where(active, dist_sq, 1.0)
                        inv_r = lax.rsqrt(safe_dist_sq)
                        inv_r = jnp.where(active, inv_r, 0.0)
                        inv_r_m = inv_r * sm[None, :]
                        scale = -g_value * (inv_r * inv_r) * inv_r_m
                        terms = (scale * dx, scale * dy, scale * dz)
                        if num_out == 4 and fourth == "force_scale":
                            terms = terms + (g_value * inv_r * inv_r_m,)
                        elif num_out == 4:
                            terms = terms + (-g_value * inv_r_m,)
                    if acc2d:
                        # (Bt, Bs) partials; summed over the sources once, at the end
                        return tuple(a + t for a, t in zip(acc, terms))
                    return tuple(a + jnp.sum(t, axis=1) for a, t in zip(acc, terms))

                n_blocks = (scount + (bs - 1)) // bs
                return lax.fori_loop(0, n_blocks, _block, acc)

        start = chunk_start_ref[c]
        cnt = chunk_count_ref[c]

        if source_tile and "r" in source_flags:
            # the next entry's leaf range is loaded one iteration ahead, so its
            # dependent loads (neighbour id, then start and count) overlap this
            # entry's pairs instead of stalling the next iteration
            last_entry = neighbors_ref.shape[0] - 1

            def _range_of(s):
                e = jnp.clip(start + s, 0, last_entry)
                sid = neighbors_ref[e]
                rng = (leaf_start_ref[sid], leaf_count_ref[sid])
                if skip_beyond:
                    rng = rng + (_beyond_support(box_ref, sid, t_box, soft_params[1]),)
                return rng

            # Runs: a row lists leaves in Morton order, and neighbouring leaves
            # are often adjacent particle ranges. Consecutive entries whose
            # ranges touch are one range, run in full tiles; a range is
            # summed when the next entry does not continue it. (With the tile
            # skip, a run is beyond the support when all its leaves are.)
            def _slot_body(s, carry):
                acc, rs, rl, rb, cur = carry
                ss, sc = cur[:2]
                nxt = _range_of(jnp.minimum(s + 1, cnt - 1))
                joins = ss == rs + rl
                acc = lax.cond(
                    joins,
                    lambda a: a,
                    lambda a: _leaf_pass(None, a, rng=(rs, rl), beyond=rb),
                    acc,
                )
                rs = jnp.where(joins, rs, ss)
                rl = jnp.where(joins, rl + sc, sc)
                if skip_beyond:
                    rb = jnp.where(joins, rb & cur[2], cur[2])
                return acc, rs, rl, rb, nxt

            zero_i = jnp.zeros((), tcount.dtype)
            rb0 = jnp.asarray(True) if skip_beyond else None
            acc, rs, rl, rb, _ = lax.fori_loop(
                0, cnt, _slot_body, (acc0, zero_i, zero_i, rb0, _range_of(0))
            )
            acc = _leaf_pass(None, acc, rng=(rs, rl), beyond=rb)
        else:

            def _slot_body(s, acc):
                sid = neighbors_ref[start + s]
                if skip_beyond:
                    beyond = _beyond_support(box_ref, sid, t_box, soft_params[1])
                    return _leaf_pass(sid, acc, beyond=beyond)
                return _leaf_pass(sid, acc)

            acc = lax.fori_loop(0, cnt, _slot_body, acc0)

        if include_self:

            def _self_pass(acc):
                return _leaf_pass(tl_safe, acc, exclude_lane=lane_idx)

            acc = lax.cond(chunk_first_ref[c] != 0, _self_pass, lambda acc: acc, acc)

        if source_tile and acc2d:
            acc = tuple(jnp.sum(a, axis=1) for a in acc)
        if out_block is not None:
            zero_out = jnp.zeros_like(acc[0])
            for comp in range(num_out):
                out_block[0, :, comp] = jnp.where(tvalid, acc[comp], zero_out)
            return
        outs = out_refs[num_out:]
        n_rows = outs[0].shape[0]
        # masked lanes point PAST the outputs (unique, out of range), as the
        # mutual walk's emit does: Triton never touches them, the interpreter
        # drops them, and no in-range dummy row collides with a real store
        where = jnp.where(tvalid, tstart + lane_idx, n_rows + lane)
        for comp in range(num_out):
            plgpu.store(outs[comp].at[where], acc[comp], mask=tvalid)


def _sorted_pallas_call(
    pm: Array,
    leaf_start: Array,
    leaf_count: Array,
    neighbors: Array,
    chunk_leaf: Array,
    chunk_start: Array,
    chunk_count: Array,
    chunk_first: Array,
    softening_sq: Array,
    g: Array,
    *,
    bt: int,
    n_sub: int,
    partial_dtype: Any,
    include_self: bool,
    direct: bool,
    num_out: int,
    num_rows: int,
    num_warps: int,
    num_stages: int,
    interpret: bool,
    name: str,
    source_tile: int = 0,
    source_flags: str = "",
    outs_in: Optional[list] = None,
    softening_kernel: str = "plummer",
    fourth: str = "potential",
    tile_skip: bool = False,
    boxes: Optional[Array] = None,
    softening_combine: str = "max",
) -> Any:
    """One launch of :func:`_nearfield_leafpair_csr_sorted_kernel` over ``chunk_leaf``.

    Parameters
    ----------
    pm : Array
        ``(N + Wpad, 4)`` sorted x, y, z, mass (:func:`_sorted_inputs`).
    leaf_start : Array
        ``(L,)`` int32 first particle per leaf.
    leaf_count : Array
        ``(L,)`` int32 particles per leaf.
    neighbors : Array
        Flat neighbour array of leaf indices.
    chunk_leaf : Array
        ``(C,)`` target leaf per program row, ``-1`` = padding.
    chunk_start : Array
        ``(C,)`` first entry in ``neighbors``.
    chunk_count : Array
        ``(C,)`` live entries.
    chunk_first : Array
        ``(C,)`` ``1`` where the self term rides.
    softening_sq : Array
        ``(2,)`` softening parameters from :func:`_sorted_inputs`.
    g : Array
        ``(1,)`` gravitational constant.
    bt : int
        Target subtile.
    n_sub : int
        Subtiles per leaf (``Wpad / bt``).
    partial_dtype : Any
        Dtype of the outputs (the input dtype).
    include_self : bool
        Run the self pass on ``chunk_first`` rows.
    direct : bool
        Store into particle order instead of per-chunk blocks.
    num_out : int
        ``3`` (acceleration) or ``4`` (with the potential).
    num_rows : int
        ``N``, the length of the direct outputs (unused when blocked).
    num_warps : int
        Triton warps per program.
    num_stages : int
        Triton pipeline stages.
    interpret : bool
        Pallas interpret mode.
    name : str
        Kernel name.
    source_tile : int
        Sources per vector tile, ``0`` = the scalar loop (see the kernel).
    source_flags : str
        Options of the source tiles (see the kernel).
    outs_in : Optional[list]
        Direct mode: the ``num_out`` particle-order outputs to store into (aliased,
        so a launch over another set of leaves adds its rows to an earlier
        launch's); ``None`` = fresh zeros.

    softening_kernel : str
        The pair kernel, static.
    fourth : str
        The fourth lane's content (``"potential"`` / ``"force_scale"``), static.
    tile_skip : bool
        The kernel's tile skip (``"ferrers3"`` with a source tile), static.
    boxes : Optional[Array]
        With ``tile_skip``: the per-leaf boxes (:func:`_leaf_boxes`).

    Returns
    -------
    Any
        Blocked: the ``(C, Wpad, num_out)`` per-chunk partials. Direct: ``num_out``
        arrays of ``num_rows``, zero where no live target lane landed.
    """
    capacity = int(chunk_leaf.shape[0])
    per_particle = int(jnp.ndim(softening_sq)) == 2

    def _kernel(*refs):
        return _nearfield_leafpair_csr_sorted_kernel(
            *refs,
            subtile=bt,
            out_dtype=partial_dtype,
            include_self=include_self,
            direct=direct,
            num_out=num_out,
            source_tile=source_tile,
            source_flags=source_flags,
            softening_kernel=softening_kernel,
            fourth=fourth,
            tile_skip=tile_skip and not per_particle,
            # the Triton kernel's division bits without its range tests; interpret
            # mode (CPU semantics) and float64 keep the division
            fast_reciprocal=(not interpret) and jnp.dtype(pm.dtype) == jnp.float32,
            per_particle_softening=per_particle,
            softening_combine=softening_combine,
        )

    def _full(arr: Array) -> pl.BlockSpec:
        shp = tuple(arr.shape)
        return pl.BlockSpec(shp, (lambda *_: (0,) * len(shp)))

    operands = [
        pm,
        leaf_start,
        leaf_count,
        neighbors,
        chunk_leaf,
        chunk_start,
        chunk_count,
        chunk_first,
        softening_sq,
        g,
    ]
    in_specs = [_full(o) for o in operands[:8]] + [
        (
            _full(softening_sq)
            if per_particle
            else pl.BlockSpec((2,), lambda c, sub: (0,))
        ),
        pl.BlockSpec((1,), lambda c, sub: (0,)),
    ]
    if boxes is not None:
        # the kernel's first ref after g_ref (see its tile_skip)
        operands.append(boxes)
        in_specs.append(_full(boxes))
    extra: dict[str, Any] = {}
    if direct:
        zeros = (
            [jnp.zeros((int(num_rows),), partial_dtype) for _ in range(num_out)]
            if outs_in is None
            else list(outs_in)
        )
        in_specs += [_full(z) for z in zeros]
        out_specs: Any = [_full(z) for z in zeros]
        out_shape: Any = [jax.ShapeDtypeStruct(z.shape, z.dtype) for z in zeros]
        extra["input_output_aliases"] = {len(operands) + k: k for k in range(num_out)}
        operands += zeros
    else:
        out_specs = pl.BlockSpec((1, bt, num_out), lambda c, sub: (c, sub, 0))
        out_shape = jax.ShapeDtypeStruct((capacity, n_sub * bt, num_out), partial_dtype)
    return pl.pallas_call(
        _kernel,
        out_shape=out_shape,
        in_specs=in_specs,
        out_specs=out_specs,
        grid=(capacity, n_sub),
        compiler_params=plgpu.CompilerParams(
            num_warps=int(num_warps), num_stages=int(num_stages)
        ),
        interpret=bool(interpret),
        name=(
            name
            + ("" if softening_kernel == "plummer" else "_" + softening_kernel)
            + (f"_pps_{softening_combine}" if per_particle else "")
        ),
        **extra,
    )(*operands)


def _sorted_inputs(
    positions_sorted: Array,
    masses_sorted: Array,
    leaf_start: Array,
    leaf_count: Array,
    leaf_width: int,
    target_subtile: int | None,
    num_warps: int | None,
    softening_sq: Array,
    G: Array,
    source_tile: int = 0,
    softening_kernel: str = "plummer",
    softening_combine: Optional[str] = None,
) -> tuple[Any, ...]:
    """The shared ``(N + Wpad, 4)`` particle table and the launch geometry.

    Parameters
    ----------
    positions_sorted : Array
        ``(N, 3)`` positions in tree order.
    masses_sorted : Array
        ``(N,)`` masses in the same order.
    leaf_start : Array
        ``(L,)`` first particle per leaf.
    leaf_count : Array
        ``(L,)`` particles per leaf.
    leaf_width : int
        ``W``, the most particles a leaf holds.
    target_subtile : int | None
        Requested subtile (``None`` = the module default for ``W``).
    num_warps : int | None
        Requested warps (``None`` = one per 32 lanes).
    softening_sq : Array
        Scalar squared softening.
    G : Array
        Scalar gravitational constant.
    source_tile : int
        Sources per vector tile (``0`` = scalar loads): the table is padded by at
        least this many zero rows, so a tile that starts in the last leaf stays
        inside it.

    softening_kernel : str
        The pair kernel; picks the ``(2,)`` softening parameters.

    Returns
    -------
    tuple[Any, ...]
        ``(pm, leaf_start, leaf_count, softening_sq, G, bt, Wpad, num_warps)``:
        the padded table, int32 leaf ranges (starts clipped to ``N``), the two
        scalars as ``(1,)`` arrays and the static launch geometry.
    """
    dtype = positions_sorted.dtype
    n = int(positions_sorted.shape[0])
    bt = _resolve_subtile(target_subtile, leaf_width)
    width_pad = ((leaf_width + bt - 1) // bt) * bt
    pad_rows = max(width_pad, int(source_tile))
    pm = jnp.concatenate(
        [positions_sorted, jnp.asarray(masses_sorted, dtype=dtype)[:, None]], axis=1
    )
    pm = jnp.pad(pm, ((0, pad_rows), (0, 0)))
    if num_warps is None:
        num_warps = max(1, bt // 32)
    if int(jnp.ndim(softening_sq)) == 1:
        soft_arr = per_particle_softening_params_from_sq(
            softening_kernel, softening_sq, combine=softening_combine, dtype=dtype
        )
        soft_arr = jnp.pad(soft_arr, ((0, pad_rows), (0, 0)))
    else:
        soft_arr = softening_params_from_sq(softening_kernel, softening_sq, dtype)
    return (
        pm,
        jnp.minimum(jnp.asarray(leaf_start, jnp.int32), n),
        jnp.asarray(leaf_count, jnp.int32),
        soft_arr,
        jnp.asarray([G], dtype=dtype),
        bt,
        width_pad,
        int(num_warps),
    )


#: The direct near field's default kernel (2026-10-06): sources in vector tiles of 8,
#: (16, 8) pair tiles accumulated in 2D and summed once (``a``), the lean pair body
#: (``l``), touching leaves merged into runs (``r``), 16-lane target tiles. Alone on
#: the A100 at 8e6 / 1e8 particles (clipped Plummer, cell leaves of ~10-15 of 64):
#: 23.0 -> 19.7 ms and 291 -> 246 ms; the fp64 error of the near sums themselves
#: 3.4e-7 -> 1.5e-7 and 1.1e-7 -> 7.6e-8 (tree sums); the force's rel-L2 unchanged at
#: four digits. The kernel issues FP32 at the card's rate either way: the pair count
#: (6.3e10 at 1e8), not latency, sets its time.
DIRECT_SOURCE_TILE = 8
DIRECT_SOURCE_FLAGS = "alr"
DIRECT_TILED_TARGET_SUBTILE = 16

#: The tile skip: the direct near field takes the Newtonian factors instead of the
#: ``"ferrers3"`` polynomial for a source leaf whose box lies beyond the support of the
#: target leaf's (:func:`_beyond_support`). They are the polynomial's bits there
#: (:func:`_ferrers3_newton_factors`), so the Triton kernel's forces and potentials are
#: bitwise those without it. It pays only where the support is small against the
#: leaves. A100, 2026-10-17, against main, near kernel (boxes included) / step: clipped
#: Plummer at softening 1e-7, 8e6 24.92 -> 22.02 ms / 78.4 -> 75.6 ms and 1e8
#: 311.9 -> 271.3 ms / 870.6 -> 829.2 ms; the 25M disc+bulge at the production
#: 1.5e-3, where nearly every neighbour leaf comes within the support, 91.89 ->
#: 96.88 ms / 239.8 -> 244.0 ms. So it is OFF by default, opt-in with
#: ``JACCPOT_NEARFIELD_TILE_SKIP=1`` (or ``tile_skip=True``). Interpret mode keeps the
#: polynomial unless asked explicitly. A per-tile test (the (16, 8) tile's smallest
#: r^2) was bitwise too, but its reduction cost 0.76 of the polynomial's 0.88 ms.
DIRECT_TILE_SKIP = False

#: Entries of a near-field row that its own program runs
#: (:func:`nearfield_leafpair_csr_sorted_direct_pallas`); the rest of a longer row is
#: split into pieces of this many. Above every row of the standard configurations
#: (longest rows at cell_min_level 8: 101 clipped Plummer, 634 unclipped, 144 the
#: disc, at 2e6), so those keep their bits.
DIRECT_ROW_LIMIT = 1024


def leafpair_extra_chunk_capacity(edge_capacity: int, chunk: int) -> int:
    """Static number of NON-first chunks that can never overflow.

    A row of ``c`` entries has ``max(0, ceil(c / chunk) - 1) < c / chunk`` chunks
    after its first, so all rows together have fewer than ``E / chunk``.

    Parameters
    ----------
    edge_capacity : int
        Length of the flat neighbour array.
    chunk : int
        Entries per chunk.

    Returns
    -------
    int
        ``ceil(edge_capacity / chunk)``.
    """
    chunk = max(1, int(chunk))
    return (int(edge_capacity) + chunk - 1) // chunk


def _rest_pieces_in_fixed_order(
    partials: Array, rows: Array, leaf: Array, dropped: int
) -> tuple[Array, Array]:
    """A row's remaining pieces summed in one fixed order, each row's sum once.

    The direct kernel's remaining pieces (``row_limit``) come in the table in leaf
    order, a leaf's pieces consecutive. A segmented ``associative_scan`` over them
    (a fixed tree of additions, the same every run) leaves each leaf's sum of
    pieces on its last piece; the other pieces' rows are dropped, so the scatter
    that follows adds ONE value to each output row. A leaf of one piece keeps its
    piece's bits.

    Parameters
    ----------
    partials : Array
        ``(capacity, Wpad, num_out)`` one partial per piece.
    rows : Array
        ``(capacity, Wpad)`` each piece's output rows, ``dropped`` past its count.
    leaf : Array
        ``(capacity,)`` each piece's target leaf, ``-1`` for padding pieces.
    dropped : int
        The out-of-range row the scatter drops.

    Returns
    -------
    tuple[Array, Array]
        ``(sums, rows)``: on each leaf's last piece the sum of its pieces, and the
        rows with every other piece's dropped.
    """
    change = leaf[1:] != leaf[:-1]
    starts = jnp.concatenate([jnp.ones((1,), bool), change])
    ends = jnp.concatenate([change, jnp.ones((1,), bool)])

    def segmented_add(
        a: tuple[Array, Array], b: tuple[Array, Array]
    ) -> tuple[Array, Array]:
        # a segment starting in `b` drops everything before it
        return a[0] | b[0], jnp.where(b[0][:, None, None], b[1], a[1] + b[1])

    _, summed = lax.associative_scan(segmented_add, (starts, partials))
    keep = ends & (leaf >= 0)
    return summed, jnp.where(keep[:, None], rows, dropped)


def nearfield_leafpair_csr_sorted_direct_pallas(
    positions_sorted: Array,
    masses_sorted: Array,
    leaf_start: Array,
    leaf_count: Array,
    neighbors: Array,
    offsets: Array,
    counts: Array,
    *,
    leaf_width: int,
    softening_sq: Array,
    G: Array,
    chunk: int,
    num_warps: int | None = None,
    num_stages: int = 1,
    target_subtile: int | None = None,
    interpret: bool = False,
    with_potential: bool = False,
    with_force_scale: bool = False,
    row_limit: int | None = None,
    source_tile: int | None = None,
    source_flags: str | None = None,
    softening_kernel: Optional[str] = None,
    tile_skip: bool | None = None,
    include_self: bool = True,
    num_target_leaves: int | None = None,
    softening_combine: Optional[str] = None,
) -> tuple[Array, Array | None]:
    """The CSR near field straight into particle order: no per-leaf partials.

    The table kernel (:func:`nearfield_leafpair_csr_pallas`) emits a
    ``(Wpad, 4)`` partial for EVERY chunk -- and every leaf, padding leaves
    included, owns a first chunk -- then reduces them onto ``(L, W, 4)`` and the
    caller scatters that back to particles. On cell leaves (10-20 particles in 64
    slots) those three arrays are ~6x the particles. Here:

    one program per leaf (grid ``(L, subtiles)``) runs the leaf's whole row and
    its self term, and stores each live target lane straight into the ``(N,)``
    outputs (a masked store; a particle is one lane of one leaf). There are no
    partials and no scatter, and the row sums are deterministic. A row longer
    than a chunk is one running sum rather than chunk sums added afterwards: a
    different single-precision rounding from the table kernel's, the same
    accuracy. (``JACCPOT_NEARFIELD_DIRECT_ROWS=chunked``, which ran only each
    row's first chunk here and scatter-added the rest, was removed in the
    2026-10 cleanup, X5.)

    A whole row is ONE program, so one very long row serialises the launch: an
    outskirt cell of an unclipped Plummer draw at ``cell_min_level`` 6 neighbours
    101,870 leaves, and the step took 16.6 s instead of 44 ms (2026-10-05). So
    each row runs up to ``row_limit`` entries in its program, and only the rest of
    a longer row goes in pieces of ``row_limit`` entries, under a ``lax.cond``
    that skips them when no row is that long. A row's pieces are summed in one
    fixed order (:func:`_rest_pieces_in_fixed_order`) and added once: a scatter
    of every piece added the two or more pieces of a row past twice the limit in
    the atomics' order, so a few accelerations differed run to run (a 2e6
    disc+bulge on one A100). Rows up to twice the limit keep their bits.

    With the scalar source loop (``source_tile=0``) the lane body and the order of
    every sum inside a chunk are the table kernel's: rows of one chunk give the
    table path's bits. Single-precision accumulation only (``accum="input"``;
    the caller routes ``"wide"`` to the table kernel).

    Parameters
    ----------
    positions_sorted : Array
        ``(N, 3)`` particle positions in tree (Morton) order.
    masses_sorted : Array
        ``(N,)`` masses in the same order.
    leaf_start : Array
        ``(L,)`` first particle of each leaf.
    leaf_count : Array
        ``(L,)`` particles per leaf (at most ``leaf_width``).
    neighbors : Array
        Flat neighbour array of LEAF indices (``0 <= id < L``).
    offsets : Array
        CSR row starts into ``neighbors`` (``T`` or ``T + 1`` entries, ``T`` the
        target leaves: ``L`` unless ``num_target_leaves``).
    counts : Array
        ``(T,)`` row lengths.
    leaf_width : int
        ``W``, the most particles a leaf can hold. Static.
    softening_sq : Array
        Scalar squared softening length.
    G : Array
        Scalar gravitational constant.
    chunk : int
        Entries per chunk. Static.
    num_warps : int | None
        As :func:`nearfield_leafpair_csr_pallas`.
    num_stages : int
        As :func:`nearfield_leafpair_csr_pallas`.
    target_subtile : int | None
        As :func:`nearfield_leafpair_csr_pallas`; with a source tile ``None`` is
        :data:`DIRECT_TILED_TARGET_SUBTILE`.
    interpret : bool
        Pallas interpret mode.
    with_potential : bool
        Also accumulate and return the potential. Static.
    with_force_scale : bool
        Instead of the potential, accumulate and return eq (16b)'s near-field
        force scale ``sum G m / (r^2 + eps^2)`` over the same pairs (self excluded):
        the near half of Dehnen's cancellation-free ``f_b``. On a compact kernel
        that is a reciprocal, a select and two multiply-adds per pair: 8 SASS
        instructions beside the force's 39 at ferrers3 (``_force_scale_term``).
        Exclusive with ``with_potential``. Static.
    row_limit : int | None
        Entries of a row its own program runs (the rest in pieces of this
        many). ``None``: ``JACCPOT_NEARFIELD_DIRECT_ROW_LIMIT``,
        default :data:`DIRECT_ROW_LIMIT`. Static.
    source_tile : int | None
        Sources per vector tile of the kernel, ``0`` = one scalar source per
        iteration (see :func:`_nearfield_leafpair_csr_sorted_kernel`). ``None``:
        ``JACCPOT_NEARFIELD_SOURCE_TILE``, default :data:`DIRECT_SOURCE_TILE`. Static.
    source_flags : str | None
        With a source tile, the kernel's options (``a``, ``l``, ``r``; ``p``, the
        prefetch, is part of ``r`` and is accepted and ignored; see
        :func:`_nearfield_leafpair_csr_sorted_kernel`). ``None``:
        ``JACCPOT_NEARFIELD_SOURCE_FLAGS``, default :data:`DIRECT_SOURCE_FLAGS`.
        Static.
    softening_kernel : Optional[str]
        The pair kernel (:mod:`jaccpot.softening`); ``None`` gives the default.
    tile_skip : bool | None
        With a source tile and ``"ferrers3"``: skip the polynomial for source leaves
        whose box lies beyond the support of the target leaf's, with the same bits
        on the Triton kernel (:data:`DIRECT_TILE_SKIP`, which says when it pays; one
        more read of the particles for the boxes, 32 B per leaf). ``None``:
        ``JACCPOT_NEARFIELD_TILE_SKIP``, default :data:`DIRECT_TILE_SKIP` (off), and
        off in interpret mode. Static.
    include_self : bool
        Add each target leaf's own particles, the diagonal removed (the default).
        ``False``: the rows' entries only -- the multi-GPU cross term, whose
        targets' self term is already in the local force. Static.
    num_target_leaves : int | None
        Leaves ``0 .. T - 1`` are the targets: one program each, their rows the
        CSR's (``offsets`` and ``counts`` hold ``T`` rows); the leaves past them
        are sources only, and their particles' outputs stay zero. ``None``: every
        leaf (the default). Static.

    Returns
    -------
    tuple[Array, Array | None]
        ``(N, 3)`` accelerations and the ``(N,)`` fourth lane -- the potential with
        ``with_potential``, the near-field force scale with ``with_force_scale``,
        ``None`` with neither; zero on rows no target leaf holds.

    Raises
    ------
    RuntimeError
        If Pallas or its Triton backend could not be imported.
    ValueError
        If ``source_tile`` is not ``0`` or a power of two, ``source_flags``
        holds a letter other than ``a``, ``l``, ``p``, ``r``, both
        ``with_potential`` and ``with_force_scale`` are set, or
        ``num_target_leaves`` is not in ``[0, L]``.
    """
    if pl is None or plgpu is None:
        raise RuntimeError("jax.experimental.pallas is not available")
    positions_sorted = jnp.asarray(positions_sorted)
    dtype = positions_sorted.dtype
    n = int(positions_sorted.shape[0])
    num_leaves = int(leaf_start.shape[0])
    # the programs' leaves: every leaf, or the leading targets (the rest only source)
    num_targets = num_leaves if num_target_leaves is None else int(num_target_leaves)
    if not 0 <= num_targets <= num_leaves:
        raise ValueError(
            f"num_target_leaves={num_target_leaves} is not in [0, {num_leaves}]"
        )
    leaf_width = int(leaf_width)
    if with_potential and with_force_scale:
        raise ValueError("with_potential and with_force_scale share the fourth lane")
    fourth_lane = bool(with_potential or with_force_scale)
    num_out = 4 if fourth_lane else 3
    if num_targets == 0 or leaf_width == 0 or n == 0:
        acc = jnp.zeros((n, 3), dtype)
        return acc, (jnp.zeros((n,), dtype) if fourth_lane else None)
    idx = jnp.asarray(counts).dtype
    chunk = max(1, int(chunk))
    counts = jnp.asarray(counts, idx)
    row_start = jnp.asarray(offsets, idx)[:num_targets]
    neighbors = jnp.asarray(neighbors, dtype=idx)
    if source_tile is None:
        source_tile = env_int(
            "JACCPOT_NEARFIELD_SOURCE_TILE", DIRECT_SOURCE_TILE, minimum=0
        )
    source_tile = int(source_tile)
    if source_tile & (source_tile - 1):
        raise ValueError(f"source_tile must be 0 or a power of two, got {source_tile}")
    if source_flags is None:
        source_flags = env_text("JACCPOT_NEARFIELD_SOURCE_FLAGS", DIRECT_SOURCE_FLAGS)
    source_flags = "".join(sorted(set(source_flags))) if source_tile else ""
    if set(source_flags) - set("alpr"):
        raise ValueError(
            f"source_flags takes the letters a, l, p, r; got {source_flags!r}"
        )
    if source_tile and target_subtile is None:
        target_subtile = DIRECT_TILED_TARGET_SUBTILE
    if tile_skip is None:
        tile_skip = not interpret and env_flag(
            "JACCPOT_NEARFIELD_TILE_SKIP", DIRECT_TILE_SKIP
        )
    kernel_name = resolve_softening_kernel(softening_kernel)
    combine_rule = resolve_softening_combine(softening_combine)
    per_particle = int(jnp.ndim(softening_sq)) == 1
    pm, start_i, count_i, soft, g, bt, width_pad, num_warps = _sorted_inputs(
        positions_sorted,
        masses_sorted,
        leaf_start,
        leaf_count,
        leaf_width,
        target_subtile,
        num_warps,
        softening_sq,
        G,
        source_tile=source_tile,
        softening_kernel=kernel_name,
        softening_combine=combine_rule,
    )
    tile_skip = bool(
        tile_skip and source_tile and kernel_name == "ferrers3" and not per_particle
    )
    common = dict(
        bt=bt,
        n_sub=width_pad // bt,
        partial_dtype=dtype,
        num_out=num_out,
        num_warps=num_warps,
        num_stages=num_stages,
        interpret=interpret,
        source_tile=source_tile,
        source_flags=source_flags,
        softening_kernel=kernel_name,
        softening_combine=combine_rule,
        fourth="force_scale" if with_force_scale else "potential",
        tile_skip=tile_skip,
        boxes=(
            _leaf_boxes(pm, start_i, count_i, interpret=interpret)
            if tile_skip
            else None
        ),
    )
    if row_limit is None:
        row_limit = env_int(
            "JACCPOT_NEARFIELD_DIRECT_ROW_LIMIT", DIRECT_ROW_LIMIT, minimum=1
        )
    # entries a row's own program runs; the rest of the row goes in pieces of it
    piece = max(int(row_limit), chunk)
    piece_i = jnp.asarray(piece, idx)
    tag = (
        f"t{bt}_c{chunk}_w{leaf_width}{f'_s{source_tile}' if source_tile else ''}"
        f"{source_flags}"
        f"{'_pot' if with_potential else ''}"
        f"{'_fb' if with_force_scale else ''}"
        f"{'' if include_self else '_noself'}"
    )
    # 1. each row up to ``piece`` entries (all of it, when shorter) + self, stored
    # in particle order
    outs = _sorted_pallas_call(
        pm,
        start_i,
        count_i,
        neighbors,
        jnp.arange(num_targets, dtype=idx),
        row_start,
        jnp.minimum(counts, piece_i),
        jnp.ones((num_targets,), idx),
        soft,
        g,
        include_self=bool(include_self),
        direct=True,
        num_rows=n,
        name=f"nearfield_leafpair_csr_direct_first_{tag}",
        **common,
    )
    outs = list(outs)
    # 2. the rows' remaining pieces: partials, scatter-added onto the outputs
    capacity = leafpair_extra_chunk_capacity(int(neighbors.shape[0]), piece)

    def _rest(outs_in: list) -> list:
        per_leaf = jnp.maximum((counts + piece_i - 1) // piece_i - 1, 0)
        ends = jnp.cumsum(per_leaf, dtype=idx)  # inclusive
        first = ends - per_leaf
        c = jnp.arange(capacity, dtype=idx)
        leaf = jnp.searchsorted(
            ends, c, side="right", method=searchsorted_method()
        ).astype(idx)
        valid = leaf < jnp.asarray(num_targets, idx)
        leaf_safe = jnp.minimum(leaf, jnp.asarray(num_targets - 1, idx))
        k = c - first[leaf_safe] + 1  # piece k >= 1 of its row
        partials = _sorted_pallas_call(
            pm,
            start_i,
            count_i,
            neighbors,
            jnp.where(valid, leaf_safe, jnp.asarray(-1, idx)),
            jnp.where(valid, row_start[leaf_safe] + k * piece_i, 0),
            jnp.where(valid, jnp.clip(counts[leaf_safe] - k * piece_i, 0, piece_i), 0),
            jnp.zeros((capacity,), idx),
            soft,
            g,
            include_self=False,
            direct=False,
            num_rows=0,
            name=f"nearfield_leafpair_csr_direct_rest_{tag}",
            **common,
        )
        lane = jnp.arange(width_pad, dtype=jnp.int32)
        tcount = jnp.where(valid, count_i[leaf_safe], 0)
        rows = start_i[leaf_safe][:, None] + lane[None, :]
        rows = jnp.where(lane[None, :] < tcount[:, None], rows, n)  # n = dropped
        partials, rows = _rest_pieces_in_fixed_order(
            partials, rows, jnp.where(valid, leaf_safe, -1), n
        )
        return [
            o.at[rows].add(partials[..., comp], mode="drop")
            for comp, o in enumerate(outs_in)
        ]

    if capacity > 0:
        # rows past the limit are rare (outlier cells): skip the pieces' launch,
        # partials and scatter unless one is there
        outs = lax.cond(jnp.max(counts) > piece_i, _rest, lambda o: o, outs)
    acc = jnp.stack(outs[:3], axis=1)
    return acc, (outs[3] if fourth_lane else None)


@jaxtyped(typechecker=beartype)
def nearfield_leafpair_csr_jax(
    leaf_positions: Float[Array, "leaves w 3"],
    leaf_masses: Float[Array, "leaves w"],
    leaf_mask: Bool[Array, "leaves w"],
    neighbors: Int[Array, "edges"],
    # `_` and not `leaves+1`, though that is what it is: jaxtyping evaluates a
    # symbolic axis only against names already bound, and `offsets` PRECEDES
    # `counts` here, so `leaves` is unbound at that point ("Cannot process
    # symbolic axis 'leaves+1' as some axis names have not been processed").
    # The same constraint is documented in runtime/_adaptive_policy.py and
    # nearfield/_large_n_blocks.py. A bare `leavesp1` reads as a forward
    # reference to flake8 and trips F821.
    offsets: Int[Array, "_"],
    counts: Int[Array, "leaves"],
    *,
    softening_sq: Array,
    G: Array,
    include_self: bool = True,
    softening_kernel: Optional[str] = None,
) -> Array:
    """Dense pure-JAX twin of :func:`nearfield_leafpair_csr_pallas` (the reference).

    Expands the CSR into the rectangle ``(L, max_count)`` and sums every valid
    source leaf per target with a float64-free but order-independent
    formulation (a full ``(L, W, S*W)`` reduction), so it is exact up to the
    input dtype's round-off and small enough only for tests.

    Parameters
    ----------
    leaf_positions : Float[Array, 'leaves w 3']
        Particle coordinates per leaf.
    leaf_masses : Float[Array, 'leaves w']
        Particle masses.
    leaf_mask : Bool[Array, 'leaves w']
        Slot validity.
    neighbors : Int[Array, 'edges']
        Flat neighbour array of leaf indices.
    offsets : Int[Array, '_']
        CSR row starts.
    counts : Int[Array, 'leaves']
        CSR row lengths.
    softening_sq : Array
        Scalar squared softening length.
    G : Array
        Scalar gravitational constant.
    include_self : bool
        Add the intra-leaf term, diagonal removed.
    softening_kernel : Optional[str]
        The pair kernel (:mod:`jaccpot.softening`); ``None`` gives the default.

    Returns
    -------
    Array
        ``(L, W, _OUT_WIDTH)`` acceleration and potential.
    """
    from jaccpot.pallas.nearfield_fused_leaf import nearfield_leafpair_jax

    num_leaves = int(counts.shape[0])
    max_count = int(jnp.max(counts)) if num_leaves else 0
    slots = jnp.arange(max(max_count, 1), dtype=counts.dtype)
    valid = slots[None, :] < counts[:, None]
    edge_idx = jnp.where(valid, offsets[:-1, None] + slots[None, :], 0)
    ids = jnp.where(valid, neighbors[edge_idx], 0)
    return nearfield_leafpair_jax(
        leaf_positions,
        leaf_masses,
        leaf_mask,
        ids,
        valid,
        softening_sq=softening_sq,
        G=G,
        include_self=bool(include_self),
        softening_kernel=softening_kernel,
    )


# ------------------------------------------------------------------ reverse
# Analytic adjoint of the CSR near field (plan fast-gradients, Phase 2), the
# same tidal-tensor contraction as ``nearfield/grad.py`` (``k = -G (I/r^3 -
# 3 d d^T / r^5)``, symmetric in the pair), driven by the SAME CSR rows and
# chunk table as the forward, with the output cotangent gathered into the leaf
# layout like the masses. The near list is SYMMETRIC (a leaf's row lists every
# leaf that lists it -- the one-sided forward is only a correct force because
# it is), so a target-centric pass sees every pair from both ends: for target
# particle p and source q, with ``d = x_p - x_q``, ``c`` the acceleration
# cotangents,
#
#     x_p_bar += -G m_q (c_p / r^3 - 3 d (c_p . d) / r^5)     own term
#     x_p_bar +=  G m_p (c_q / r^3 - 3 d (c_q . d) / r^5)     p as a source of q
#     m_p_bar +=  G (c_q . d) / r^3
#     G_bar   += -m_q (c_p . d) / r^3
#     soft_bar += 3/2 G m_q (c_p . d) / r^5                    (softening_sq)
#
# so nothing is scattered by source leaf, no rectangle is materialised, and the
# per-chunk partials reduce onto the leaves exactly as the forward's do.

_REV_OUT_WIDTH = 8  # x, y, z, mass, G, softening_sq, pad, pad


def _nearfield_leafpair_csr_rev_kernel(
    table_pos_ref: KernelRef,
    table_mass_ref: KernelRef,
    table_mask_ref: KernelRef,
    table_cot_ref: KernelRef,
    leaf_count_ref: KernelRef,
    neighbors_ref: KernelRef,
    chunk_leaf_ref: KernelRef,
    chunk_start_ref: KernelRef,
    chunk_count_ref: KernelRef,
    chunk_first_ref: KernelRef,
    softening_ref: KernelRef,
    g_ref: KernelRef,
    out_ref: KernelRef,
    *,
    leaf_width: int,
    subtile: int,
    accum_dtype: Any,
    out_dtype: Any,
    include_self: bool,
    softening_kernel: str = "plummer",
    per_particle_softening: bool = False,
    softening_combine: str = "max",
) -> None:
    """One CSR row chunk against one target subtile: the six cotangent lanes.

    Parameters
    ----------
    table_pos_ref : KernelRef
        Full padded position table ``(L, W, _POS_WIDTH)``.
    table_mass_ref : KernelRef
        Full mass table ``(L, W)``.
    table_mask_ref : KernelRef
        Full validity table ``(L, W)``.
    table_cot_ref : KernelRef
        Full acceleration-cotangent table ``(L, W, _POS_WIDTH)`` (lanes 0:3).
    leaf_count_ref : KernelRef
        One past the last live slot per leaf ``(L,)``.
    neighbors_ref : KernelRef
        Flat neighbour array of leaf indices ``(E,)``.
    chunk_leaf_ref : KernelRef
        Chunk table: target leaf ``(C,)``.
    chunk_start_ref : KernelRef
        Chunk table: first entry ``(C,)``.
    chunk_count_ref : KernelRef
        Chunk table: live entries ``(C,)``.
    chunk_first_ref : KernelRef
        Chunk table: first chunk of its leaf ``(C,)``.
    softening_ref : KernelRef
        ``(2,)`` softening parameters
        (:func:`jaccpot.softening.softening_params_from_sq`).
    g_ref : KernelRef
        Gravitational constant ``(1,)``.
    out_ref : KernelRef
        **Output** ``(1, Bt, _REV_OUT_WIDTH)``: position cotangent (0:3), mass
        cotangent (3), and this tile's partial ``G`` (4) and ``softening_sq``
        (5) cotangents, per target lane.
    leaf_width : int
        ``W``. Static.
    subtile : int
        ``Bt``. Static.
    accum_dtype : Any
        Wide accumulator dtype or ``None`` (as the forward).
    out_dtype : Any
        Output dtype.
    include_self : bool
        Add the intra-leaf term on the leaf's first chunk.
    softening_kernel : str
        The pair kernel, static (:mod:`jaccpot.softening`).

    Returns
    -------
    None
        Writes ``out_ref``.
    """
    c = pl.program_id(0)
    sub = pl.program_id(1)
    bt = int(subtile)
    tl = chunk_leaf_ref[c]
    live = tl >= 0
    tl_safe = jnp.maximum(tl, 0)
    off = sub * bt
    lanes = pl.ds(off, bt)
    tcount = leaf_count_ref[tl_safe]

    zeros_bt = jnp.zeros((bt,), out_dtype)
    for comp in range(_REV_OUT_WIDTH):
        out_ref[0, :, comp] = zeros_bt

    @pl.when(live & (off < tcount))
    def _work():
        tx = table_pos_ref[tl_safe, lanes, 0]
        ty = table_pos_ref[tl_safe, lanes, 1]
        tz = table_pos_ref[tl_safe, lanes, 2]
        tm = table_mass_ref[tl_safe, lanes]
        tvalid = table_mask_ref[tl_safe, lanes]
        cx = table_cot_ref[tl_safe, lanes, 0]
        cy = table_cot_ref[tl_safe, lanes, 1]
        cz = table_cot_ref[tl_safe, lanes, 2]
        if per_particle_softening:
            ts0 = softening_ref[tl_safe, lanes, 0]
            ts1 = softening_ref[tl_safe, lanes, 1]
            soft = None
            soft_params = None
        else:
            ts0 = None
            ts1 = None
            soft = softening_ref[0]
            soft_params = (soft, softening_ref[1])
        g_value = g_ref[0]

        zero = jnp.zeros_like(tx)
        wide = accum_dtype is not None
        n_acc = 6
        acc0 = (
            tuple(jnp.zeros(tx.shape, accum_dtype) for _ in range(n_acc))
            if wide
            else tuple(zero for _ in range(n_acc))
        )

        def _leaf_pass(sid, acc, exclude_lane=None):
            def _lane_body(j, acc):
                xb, yb, zb, mb, gb, sb = acc
                sx = table_pos_ref[sid, j, 0]
                sy = table_pos_ref[sid, j, 1]
                sz = table_pos_ref[sid, j, 2]
                sm = table_mass_ref[sid, j]
                lane_valid = table_mask_ref[sid, j]
                qx = table_cot_ref[sid, j, 0]
                qy = table_cot_ref[sid, j, 1]
                qz = table_cot_ref[sid, j, 2]
                dx = tx - sx
                dy = ty - sy
                dz = tz - sz
                active = tvalid & lane_valid
                if exclude_lane is not None:
                    active = active & (exclude_lane != j)
                cd = cx * dx + cy * dy + cz * dz
                qd = qx * dx + qy * dy + qz * dz
                if per_particle_softening:
                    ss0 = softening_ref[sid, j, 0]
                    ss1 = softening_ref[sid, j, 1]
                    pair_soft_params = combine_pair_softening_params(
                        ts0, ts1, ss0, ss1, softening_kernel, softening_combine
                    )
                    r2 = dx * dx + dy * dy + dz * dz
                    inv3, _, dgr = masked_pair_factors(
                        r2, active, pair_soft_params, softening_kernel, derivative=True
                    )
                    dgde = jnp.where(
                        active,
                        pair_softening_sq_derivative(
                            jnp.where(active, r2, 1.0),
                            pair_soft_params,
                            softening_kernel,
                        ),
                        0.0,
                    )
                    w_t, _ = pair_softening_sq_weights(ts0, ss0, softening_combine)
                    diff_cd = sm * cd - tm * qd
                    b_d = -g_value * dgr * diff_cd
                    s_d = -g_value * diff_cd * dgde * w_t
                elif softening_kernel == "plummer":
                    dist_sq = dx * dx + dy * dy + dz * dz + soft
                    safe_dist_sq = jnp.where(active, dist_sq, 1.0)
                    inv_r = lax.rsqrt(safe_dist_sq)
                    inv_r = jnp.where(active, inv_r, 0.0)
                    inv_r2 = inv_r * inv_r
                    inv3 = inv_r2 * inv_r
                    inv5 = inv3 * inv_r2
                    b_d = 3.0 * g_value * inv5 * (sm * cd - tm * qd)
                    s_d = 1.5 * g_value * sm * cd * inv5
                else:
                    # the same contraction with the kernel's g, (1/r) dg/dr and
                    # dg/d(eps^2): -3 r^-5 and -1.5 r^-5 above
                    r2 = dx * dx + dy * dy + dz * dz
                    inv3, _, dgr = masked_pair_factors(
                        r2, active, soft_params, softening_kernel, derivative=True
                    )
                    dgde = jnp.where(
                        active,
                        pair_softening_sq_derivative(
                            jnp.where(active, r2, 1.0), soft_params, softening_kernel
                        ),
                        0.0,
                    )
                    b_d = -g_value * dgr * (sm * cd - tm * qd)
                    s_d = -g_value * sm * cd * dgde
                a_own = -g_value * sm * inv3
                a_src = g_value * tm * inv3
                xb = xb + a_own * cx + a_src * qx + b_d * dx
                yb = yb + a_own * cy + a_src * qy + b_d * dy
                zb = zb + a_own * cz + a_src * qz + b_d * dz
                mb = mb + g_value * qd * inv3
                gb = gb - sm * cd * inv3
                sb = sb + s_d
                return (xb, yb, zb, mb, gb, sb)

            scount = leaf_count_ref[sid]
            if not wide:
                return lax.fori_loop(0, scount, _lane_body, acc)
            part = lax.fori_loop(
                0, scount, _lane_body, tuple(zero for _ in range(n_acc))
            )
            return tuple(a + q.astype(accum_dtype) for a, q in zip(acc, part))

        start = chunk_start_ref[c]
        cnt = chunk_count_ref[c]

        def _slot_body(s, acc):
            sid = neighbors_ref[start + s]
            return _leaf_pass(sid, acc)

        acc = lax.fori_loop(0, cnt, _slot_body, acc0)

        if include_self:
            lane_idx = off + lax.broadcasted_iota(jnp.int32, (bt,), 0)

            def _self_pass(acc):
                return _leaf_pass(tl_safe, acc, exclude_lane=lane_idx)

            acc = lax.cond(chunk_first_ref[c] != 0, _self_pass, lambda acc: acc, acc)

        zero_out = jnp.zeros((bt,), out_dtype)
        for comp, a in enumerate(acc):
            if wide and out_dtype != accum_dtype:
                a = a.astype(out_dtype)
            out_ref[0, :, comp] = jnp.where(tvalid, a, zero_out)


def nearfield_leafpair_csr_reverse_pallas(
    leaf_positions: Array,
    leaf_masses: Array,
    leaf_mask: Array,
    neighbors: Array,
    chunks: LeafPairChunkTable,
    cotangent: Array,
    *,
    softening_sq: Array,
    G: Array,
    chunk: int,
    num_warps: int | None = None,
    num_stages: int = 1,
    target_subtile: int | None = None,
    interpret: bool = False,
    accum: str = "input",
    include_self: bool = True,
    softening_kernel: Optional[str] = None,
    softening_combine: Optional[str] = None,
) -> tuple[Array, Array, Array, Array]:
    """Adjoint of :func:`nearfield_leafpair_csr_pallas` for the acceleration lanes.

    Parameters
    ----------
    leaf_positions : Array
        ``(L, W, 3)`` per-leaf positions.
    leaf_masses : Array
        ``(L, W)`` per-leaf masses.
    leaf_mask : Array
        ``(L, W)`` slot validity.
    neighbors : Array
        Flat neighbour array of leaf indices. Must be SYMMETRIC (see the module
        comment); the one-sided forward is only a correct force when it is.
    chunks : LeafPairChunkTable
        The forward's chunk table.
    cotangent : Array
        ``(L, W, 3)`` cotangent of the acceleration lanes, leaf layout. The
        potential lane has no reverse here (the differentiable lane is
        acceleration-only).
    softening_sq : Array
        Scalar squared softening.
    G : Array
        Scalar gravitational constant.
    chunk : int
        Entries per chunk. Static.
    num_warps : int | None
        Warps per program.
    num_stages : int
        Pipelining depth.
    target_subtile : int | None
        Targets per program.
    interpret : bool
        Pallas interpret mode.
    accum : str
        ``"input"`` or ``"wide"``, as the forward.
    include_self : bool
        Intra-leaf term on each leaf's first chunk.
    softening_kernel : Optional[str]
        The pair kernel (:mod:`jaccpot.softening`); ``None`` gives the default.

    Returns
    -------
    tuple[Array, Array, Array, Array]
        ``(positions_bar (L, W, 3), masses_bar (L, W), softening_sq_bar (),
        G_bar ())`` in the input dtype.

    Raises
    ------
    RuntimeError
        If Pallas or its Triton backend could not be imported.
    """
    if pl is None or plgpu is None:
        raise RuntimeError("jax.experimental.pallas is not available")
    leaf_positions = jnp.asarray(leaf_positions)
    dtype = leaf_positions.dtype
    leaf_masses = jnp.asarray(leaf_masses, dtype=dtype)
    leaf_mask = jnp.asarray(leaf_mask, dtype=bool)
    cot = jnp.asarray(cotangent, dtype=dtype)
    num_leaves = int(leaf_positions.shape[0])
    leaf_width = int(leaf_positions.shape[1])
    _require_shape("leaf_masses", leaf_masses, (num_leaves, leaf_width))
    _require_shape("leaf_mask", leaf_mask, (num_leaves, leaf_width))
    _require_shape("cotangent", cot, (num_leaves, leaf_width, 3))
    capacity = int(chunks.leaf.shape[0])
    per_particle = int(jnp.ndim(softening_sq)) == 2
    if num_leaves == 0 or leaf_width == 0:
        return (
            jnp.zeros_like(leaf_positions),
            jnp.zeros_like(leaf_masses),
            jnp.zeros_like(leaf_masses) if per_particle else jnp.zeros((), dtype),
            jnp.zeros((), dtype),
        )
    idx = chunks.leaf.dtype
    neighbors = jnp.asarray(neighbors, dtype=idx)
    softening_kernel = resolve_softening_kernel(softening_kernel)
    combine_rule = resolve_softening_combine(softening_combine)
    if per_particle:
        _require_shape(
            "softening_sq", jnp.asarray(softening_sq), (num_leaves, leaf_width)
        )
        softening_sq_arr = per_particle_softening_params_from_sq(
            softening_kernel, softening_sq, combine=combine_rule, dtype=dtype
        )
    else:
        softening_sq_arr = softening_params_from_sq(
            softening_kernel, softening_sq, dtype
        )
    g_arr = jnp.asarray([G], dtype=dtype).reshape(1)
    pos_padded = jnp.pad(leaf_positions, ((0, 0), (0, 0), (0, _POS_WIDTH - 3)))
    cot_padded = jnp.pad(cot, ((0, 0), (0, 0), (0, _POS_WIDTH - 3)))
    bt = _resolve_subtile(target_subtile, leaf_width)
    width_pad = ((leaf_width + bt - 1) // bt) * bt
    n_sub = width_pad // bt
    pad_t = width_pad - leaf_width
    if pad_t:
        pos_padded = jnp.pad(pos_padded, ((0, 0), (0, pad_t), (0, 0)))
        cot_padded = jnp.pad(cot_padded, ((0, 0), (0, pad_t), (0, 0)))
        leaf_masses = jnp.pad(leaf_masses, ((0, 0), (0, pad_t)))
        leaf_mask = jnp.pad(leaf_mask, ((0, 0), (0, pad_t)))
        if per_particle:
            softening_sq_arr = jnp.pad(softening_sq_arr, ((0, 0), (0, pad_t), (0, 0)))
    if num_warps is None:
        num_warps = max(1, bt // 32)
    accum_dtype = _resolve_accum_dtype(accum, dtype)
    partial_dtype = accum_dtype if accum_dtype is not None else dtype
    include_self = bool(include_self)

    def _kernel(*refs):
        return _nearfield_leafpair_csr_rev_kernel(
            *refs,
            leaf_width=width_pad,
            subtile=bt,
            accum_dtype=accum_dtype,
            out_dtype=partial_dtype,
            include_self=include_self,
            softening_kernel=softening_kernel,
            per_particle_softening=per_particle,
            softening_combine=combine_rule,
        )

    def _full(arr: Array) -> pl.BlockSpec:
        shp = tuple(arr.shape)
        return pl.BlockSpec(shp, (lambda *_: (0,) * len(shp)))

    slot_no = jnp.arange(width_pad, dtype=jnp.int32)[None, :] + 1
    leaf_count = jnp.max(
        jnp.where(leaf_mask, slot_no, jnp.zeros_like(slot_no)), axis=1
    ).astype(jnp.int32)
    soft_spec = (
        _full(softening_sq_arr)
        if per_particle
        else pl.BlockSpec((2,), lambda c, sub: (0,))
    )
    kernel = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct(
            (capacity, width_pad, _REV_OUT_WIDTH), partial_dtype
        ),
        in_specs=[
            _full(pos_padded),
            _full(leaf_masses),
            _full(leaf_mask),
            _full(cot_padded),
            _full(leaf_count),
            _full(neighbors),
            _full(chunks.leaf),
            _full(chunks.start),
            _full(chunks.count),
            _full(chunks.is_first),
            soft_spec,
            pl.BlockSpec((1,), lambda c, sub: (0,)),
        ],
        out_specs=pl.BlockSpec((1, bt, _REV_OUT_WIDTH), lambda c, sub: (c, sub, 0)),
        grid=(capacity, n_sub),
        compiler_params=plgpu.CompilerParams(
            num_warps=int(num_warps), num_stages=int(num_stages)
        ),
        interpret=bool(interpret),
        name=(
            f"near_rev_leafpair_csr_t{bt}_c{int(chunk)}_w{leaf_width}_a{accum}"
            f"{'_self' if include_self else ''}"
            f"{'' if softening_kernel == 'plummer' else '_' + softening_kernel}"
            f"{f'_pps_{combine_rule}' if per_particle else ''}"
        ),
    )
    partials = kernel(
        pos_padded,
        leaf_masses,
        leaf_mask,
        cot_padded,
        leaf_count,
        neighbors,
        chunks.leaf,
        chunks.start,
        chunks.count,
        chunks.is_first,
        softening_sq_arr,
        g_arr,
    )
    seg = jnp.where(chunks.leaf < 0, jnp.asarray(num_leaves, idx), chunks.leaf)
    out = jax.ops.segment_sum(
        partials, seg, num_segments=num_leaves + 1, indices_are_sorted=True
    )[:num_leaves]
    g_bar = jnp.sum(partials[:, :, 4]).astype(dtype)
    out = out.astype(dtype)
    if pad_t:
        out = out[:, :leaf_width, :]
    soft_bar = out[..., 5] if per_particle else jnp.sum(partials[:, :, 5]).astype(dtype)
    return out[..., :3], out[..., 3], soft_bar, g_bar


@functools.partial(
    jax.custom_vjp, nondiff_argnums=(7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
)
def nearfield_leafpair_csr_pallas_cvjp(
    leaf_positions: Array,
    leaf_masses: Array,
    leaf_mask: Array,
    neighbors: Array,
    chunks: LeafPairChunkTable,
    softening_sq: Array,
    G: Array,
    chunk: int,
    num_warps: int | None,
    num_stages: int,
    target_subtile: int | None,
    interpret: bool,
    accum: str,
    include_self: bool,
    num_target_leaves: int | None = None,
    softening_kernel: Optional[str] = None,
    softening_combine: Optional[str] = None,
) -> Array:
    """Differentiable :func:`nearfield_leafpair_csr_pallas` (forward byte-identical).

    ACCELERATION ONLY: the reverse contracts the cotangent of lanes ``0:3`` and
    ignores the potential lane, so a caller must not differentiate through
    ``out[..., 3]`` (the differentiable near-field lane never returns it).

    Parameters
    ----------
    leaf_positions : Array
        ``(L, W, 3)``. Differentiable.
    leaf_masses : Array
        ``(L, W)``. Differentiable.
    leaf_mask : Array
        ``(L, W)`` bool (topology).
    neighbors : Array
        Flat SYMMETRIC neighbour array (topology).
    chunks : LeafPairChunkTable
        Chunk table (topology).
    softening_sq : Array
        Scalar. Differentiable.
    G : Array
        Scalar. Differentiable.
    chunk : int
        ``nondiff_argnums``.
    num_warps : int | None
        ``nondiff_argnums``.
    num_stages : int
        ``nondiff_argnums``.
    target_subtile : int | None
        ``nondiff_argnums``.
    interpret : bool
        ``nondiff_argnums``.
    accum : str
        ``nondiff_argnums``.
    include_self : bool
        ``nondiff_argnums``.
    num_target_leaves : int | None
        Forwarded to :func:`nearfield_leafpair_csr_pallas`: the number of leading
        leaf rows that receive. ``nondiff_argnums``. The reverse refuses a
        non-trivial value rather than return a wrong gradient; gradients through
        the cross-domain import are a later phase by decision.
    softening_kernel : Optional[str]
        The pair kernel (:mod:`jaccpot.softening`). ``nondiff_argnums``.

    Returns
    -------
    Array
        ``(L, W, 4)`` acceleration lanes 0:3 and potential lane 3, with ``L``
        replaced by ``num_target_leaves`` when it is given.
    """
    return nearfield_leafpair_csr_pallas(
        leaf_positions,
        leaf_masses,
        leaf_mask,
        neighbors,
        chunks,
        softening_sq=softening_sq,
        G=G,
        chunk=chunk,
        num_warps=num_warps,
        num_stages=num_stages,
        target_subtile=target_subtile,
        interpret=interpret,
        accum=accum,
        include_self=include_self,
        num_target_leaves=num_target_leaves,
        softening_kernel=softening_kernel,
        softening_combine=softening_combine,
    )


def _near_csr_cvjp_fwd(
    leaf_positions,
    leaf_masses,
    leaf_mask,
    neighbors,
    chunks,
    softening_sq,
    G,
    chunk,
    num_warps,
    num_stages,
    target_subtile,
    interpret,
    accum,
    include_self,
    num_target_leaves,
    softening_kernel=None,
    softening_combine=None,
):
    out = nearfield_leafpair_csr_pallas(
        leaf_positions,
        leaf_masses,
        leaf_mask,
        neighbors,
        chunks,
        softening_sq=softening_sq,
        G=G,
        chunk=chunk,
        num_warps=num_warps,
        num_stages=num_stages,
        target_subtile=target_subtile,
        interpret=interpret,
        accum=accum,
        include_self=include_self,
        num_target_leaves=num_target_leaves,
        softening_kernel=softening_kernel,
        softening_combine=softening_combine,
    )
    return out, (
        leaf_positions,
        leaf_masses,
        leaf_mask,
        neighbors,
        chunks,
        jnp.asarray(softening_sq),
        jnp.asarray(G),
    )


def _near_csr_cvjp_bwd(
    chunk,
    num_warps,
    num_stages,
    target_subtile,
    interpret,
    accum,
    include_self,
    num_target_leaves,
    softening_kernel,
    softening_combine,
    residual,
    cotangent,
):
    leaf_positions, leaf_masses, leaf_mask, neighbors, chunks, softening_sq, G = (
        residual
    )
    if num_target_leaves is not None and int(num_target_leaves) != int(
        leaf_positions.shape[0]
    ):
        raise NotImplementedError(
            "nearfield_leafpair_csr_pallas_cvjp: the reverse does not support "
            f"num_target_leaves={num_target_leaves} against "
            f"{int(leaf_positions.shape[0])} leaf rows. The one-sided cross-domain "
            "lane is forward-only for now; the reverse would have to rebase its own "
            "segment sum and accept a cotangent shorter than the pool."
        )
    pos_bar, mass_bar, soft_bar, g_bar = nearfield_leafpair_csr_reverse_pallas(
        leaf_positions,
        leaf_masses,
        leaf_mask,
        neighbors,
        chunks,
        cotangent[..., :3],
        softening_sq=softening_sq,
        G=G,
        chunk=chunk,
        num_warps=num_warps,
        num_stages=num_stages,
        target_subtile=target_subtile,
        interpret=interpret,
        accum=accum,
        include_self=include_self,
        softening_kernel=softening_kernel,
        softening_combine=softening_combine,
    )
    return (
        pos_bar.astype(leaf_positions.dtype),
        mass_bar.astype(leaf_masses.dtype),
        None,
        None,
        None,
        jnp.reshape(soft_bar.astype(softening_sq.dtype), jnp.shape(softening_sq)),
        jnp.reshape(g_bar.astype(G.dtype), jnp.shape(G)),
    )


nearfield_leafpair_csr_pallas_cvjp.defvjp(_near_csr_cvjp_fwd, _near_csr_cvjp_bwd)
