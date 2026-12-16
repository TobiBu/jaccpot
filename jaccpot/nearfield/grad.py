"""Reverse-mode rules for the near field -- the term that dominates the gradient.

Profiling put the near field at ~83% of the forward and ~91% of the reverse of
``differentiable_accelerations``, so essentially all of the gradient path's cost
and all of its memory risk live here. This module holds the two analytic reverse
rules and their shared machinery, extracted from ``near_field.py`` (still ~4200
lines of forward kernels) so the differentiable surface can be read on its own.

Two rules, for two near-field layouts:

* :func:`_pair_accel_cvjp` -- the **bucketed edge-list** lane. The reverse is the
  symmetric tidal tensor ``J = -G sum_s m_s (I/r^3 - 3 r r^T / r^5)`` contracted
  with the output cotangent (``J^T c = J c``) in one extra pair pass. Its pair
  intermediates are **rematerialized** rather than stored: storing them cost
  ``40 * near_field_edges * max_leaf_size**2`` bytes, measured at a single
  **52 GiB** allocation at N=65536 against 1.13 GB for the whole forward.
* :func:`_leafpair_accel_analytic_vjp` -- the **leaf-major prepacked** lane, in
  O(N) memory. This is the one that makes galaxy scale reachable: the bucketed
  reverse OOMs at N=200000 (30 GB peak) where this completes in 6.8 GB.

The recurring theme, and the reason both are hand-written rather than
``jax.vjp`` of a pure-JAX twin: **a ``bwd`` rule is never itself differentiated**,
so everything it computes is a transient bounded by the tile size instead of a
residual retained per scan iteration. Taking the reverse from ``jax.vjp(twin)``
is correct but linearizes the twin, reinstating its O(edges * W) scan residuals
as a backward-pass peak (~67 GB at N=1048576 on the canonical leaf-256 config).
Those twins remain the correctness oracles in
``tests/unit/test_custom_vjp_parity.py``; they are not production reverses.

**Nothing here imports from ``near_field``**, which is what keeps the two files
acyclic. The split follows that constraint rather than a tidier one: the bucketed
rule is self-contained, so its whole ``custom_vjp`` lives here, while the
leaf-major rule's forward *is* a Pallas kernel (in ``_fast_lane`` since that split
out of ``near_field``), so only its mathematics (:func:`_leafpair_accel_analytic_vjp`)
moved and the wrapper stayed behind next to the kernel it wraps.
"""

from __future__ import annotations

import warnings
from collections import OrderedDict
from functools import partial
from typing import Any, Optional, Union

import jax
import jax.numpy as jnp
import numpy as np
from beartype import beartype
from beartype.typing import Tuple
from jax import lax
from jaxtyping import Array, Bool, Float, Int, jaxtyped
from yggdrax.dtypes import INDEX_DTYPE

from jaccpot._env import env_float, env_int
from jaccpot.softening import (
    combine_pair_softening_params,
    masked_pair_factors,
    pair_softening_sq_derivative,
    pair_softening_sq_weights,
    per_particle_softening_params_from_sq,
    resolve_softening_combine,
    resolve_softening_kernel,
    softening_params_from_sq,
)

__all__ = [
    "build_leafpair_reverse_tiers",
    "clear_leafpair_reverse_tier_cache",
]


# SHAPES BUT NO `@jaxtyped`, AND THAT IS THE MEASUREMENT RATHER THAN AN OMISSION.
#
# This module was picked as the next annotation target on a structural argument: it holds
# the reverse rule that receives `_fast_lane.py`'s `custom_vjp` residual, and nothing
# checked it. The argument was good and the prediction was wrong. Every malformed input
# tried is either already rejected by JAX or already harmless, which is STYLE_GUIDE
# section 4.1's "skip it when the value flows straight into something that checks it" --
# the E.3 pilots' finding that the payoff varies by an order of magnitude, landing near
# zero here:
#
#   _pair_accel_cvjp, boolean masks instead of the `_f` floats   accepted, SAME force,
#                                                                and under `jax.grad` the
#                                                                gradient is identical to
#                                                                rel-L2 0
#   _pair_accel_cvjp, target and source masks swapped            already ValueError
#   _pair_accel_masked_accels, target/source arrays swapped      already ValueError
#   analytic vjp, cotangent leaf-major instead of particle order already ValueError
#   analytic vjp, leaf_mask or source_valid as int 0/1           accepted, SAME result
#   analytic vjp, source ids re-split (leaves, 3, 2) for (2, 3)  accepted, SAME result --
#                                                                and NOT caught by these
#                                                                annotations either, since
#                                                                `blocks`/`blocksize` bind
#                                                                freely
#
# So a decorator here would buy error LOCALITY on the rows that already raise, and would
# newly REJECT the rows that currently work -- section 4.1 calls replacing a working call
# or a domain error with a generic `TypeCheckError` a loss, not a gain. It would also put a
# beartype pass on the hottest path in the library: this module is ~91% of the reverse by
# the profile in the docstring above, and `_pair_accel_masked_accels` is traced per
# edge-chunk scan.
#
# The annotations stay because they are not free. They document the contract in the place a
# reader checks it, they pin the one distinction the docstrings make but nothing enforced --
# `w` is the TARGET width and `sw` the SOURCE width, observed differing at 5 against 7 --
# and the `JACCPOT_RUNTIME_TYPECHECK=1` import hook enforces them on undecorated functions,
# which is the leg that exists to catch signature-level mistakes and where turning a working
# call into an error costs nothing.
#
# WHAT WOULD CHANGE THE ANSWER: a caller that reaches these rules without going through the
# gathers that currently do the validating -- a fused Pallas near-field `custom_vjp` reusing
# `_pair_accel_cvjp_bwd`, which the primal's docstring already anticipates. Decorate then,
# and re-run the table above first.

_FLOAT32_EXACT_INT_LIMIT = 2**24


def _check_float_id_range(num_particles: int, dtype: Any, *, what: str) -> None:
    """Refuse float id encoding when the ids would not be exactly representable.

    ``custom_vjp`` rules must not close over tracers, so index/mask arrays have to
    be passed as ordinary arguments -- and integer args would yield ``float0``
    cotangents rather than plain zeros. The differentiable lanes therefore encode
    ids as floats (reconstructed with ``round().astype``), which is exact only
    below the mantissa bound.

    Parameters
    ----------
    num_particles : int
        Largest id that will be encoded.
    dtype : Any
        Float dtype the ids will be stored in.
    what : str
        Caller name, used to prefix the error message.

    Returns
    -------
    None
        Returns normally when the encoding is exact.

    Raises
    ------
    ValueError
        If ``dtype`` is float32 and ``num_particles`` exceeds the float32 exact
        integer limit. Refused rather than rounded, because a silently rounded id
        aliases one particle onto another.
    """
    if (
        jnp.dtype(dtype) == jnp.float32
        and int(num_particles) > _FLOAT32_EXACT_INT_LIMIT
    ):
        raise ValueError(
            f"{what}: float32 represents integers exactly only up to "
            f"{_FLOAT32_EXACT_INT_LIMIT} but N={int(num_particles)}. The "
            "differentiable near-field lane encodes particle ids as floats (a "
            "custom_vjp rule may not close over tracers, and integer args would "
            "yield float0 cotangents), so ids beyond that bound would be silently "
            "rounded. Use float64, or split the evaluation."
        )


def _grad_rev_tier_max() -> int:
    """Maximum occupancy tiers for the analytic reverse (``JACCPOT_GRAD_REV_TIERS``).

    Returns
    -------
    int
        Tier cap, default ``4``.
    """
    return env_int("JACCPOT_GRAD_REV_TIERS", 4)


def _grad_rev_tier_min_gain() -> float:
    """Minimum predicted slot-visit reduction before tiering pays for itself.

    See :func:`build_leafpair_reverse_tiers` for the measurements behind 3.0.

    Returns
    -------
    float
        Minimum gain factor, default ``3.0``.
    """
    return env_float("JACCPOT_GRAD_REV_TIER_MIN_GAIN", 3.0)


def build_leafpair_reverse_tiers(
    source_valid: Any,
    *,
    slot_tile: int,
    max_tiers: Optional[int] = None,
    min_gain: Optional[float] = None,
) -> Optional[Tuple[Tuple[Tuple[int, ...], int], ...]]:
    """Partition leaves into static occupancy tiers for the analytic reverse.

    The prepacked payload is a rectangle whose width is the GLOBAL maximum
    neighbour count. That maximum comes from a single pathological leaf (measured:
    exactly ``leaves - 1``, i.e. it neighbours every other leaf, at every N and
    every geometry tried), while the median leaf uses a fraction of it -- fill is
    45% at N=200000 and 14.5% at N=1000000. Every leaf therefore pays the worst
    leaf's width.

    This splits the leaves into a few groups by how many slots they actually use,
    so each group's reverse pass reads only its own width. Two properties matter:

    * widths are **static** (computed here, on the host, from the frozen topology),
      so each pass compiles to a right-sized ``lax.scan``; and
    * leaves keep their **Morton order within a tier** -- only the visiting order
      across tiers changes, and source ids are never renumbered. A global
      occupancy sort was tried instead and ran ~7x slower precisely because it
      broke that locality.

    Returns ``None`` when tiering cannot pay (one tier, or no usable split), which
    keeps the single-pass path byte-identical. Leaf ids come back as plain int
    tuples so the result is hashable -- it rides through the ``custom_vjp`` in
    ``nondiff_argnums``, which JAX requires to be hashable and comparable.

    Parameters
    ----------
    source_valid : Any
        Padded per-slot validity mask of the frozen payload. Pulled to the host
        and histogrammed, so it must be concrete. ``Any`` rather than
        ``Bool[Array, ...]``, and measured rather than assumed: this is a **public**
        entry point that accepts a numpy array as readily as a JAX one (both
        verified), so an ``Array`` annotation would reject a working call. What it
        really requires is *concreteness* rather than any dtype or shape -- it pulls
        the mask to the host -- and no jaxtyping annotation expresses that.
    slot_tile : int
        Slot-tile width the reverse pass will scan with; tier widths are rounded
        against it.
    max_tiers : Optional[int]
        Tier cap; ``None`` takes :func:`_grad_rev_tier_max`.
    min_gain : Optional[float]
        Minimum predicted slot-visit reduction before tiering is worth it;
        ``None`` takes :func:`_grad_rev_tier_min_gain`.

    Returns
    -------
    Optional[Tuple[Tuple[Tuple[int, ...], int], ...]]
        One ``(leaf_ids, width)`` entry per tier, or ``None`` when tiering cannot
        pay -- which keeps the single-pass path byte-identical.

    Raises
    ------
    ValueError
        If ``slot_tile`` is not positive.
    """
    valid = np.asarray(jax.device_get(source_valid))
    num_leaves = int(valid.shape[0])
    if num_leaves == 0:
        return None
    slots = int(np.prod(valid.shape[1:]))
    counts = valid.reshape(num_leaves, slots).sum(axis=1)
    tile = max(1, int(slot_tile))
    # Round each leaf's occupancy up to a whole tile: that is the width its pass
    # must read.
    widths = (np.maximum(counts, 1) + tile - 1) // tile * tile
    limit = int(_grad_rev_tier_max() if max_tiers is None else max_tiers)
    if limit <= 1:
        return None

    unique = np.unique(widths)
    if unique.size <= 1:
        return None  # uniform occupancy: the rectangle is already right-sized
    # Geometric tier edges: cheap, and matches how occupancy is distributed (a long
    # tail of near-empty leaves under one very wide outlier).
    edges = np.unique(
        np.round(
            np.geomspace(max(unique[0], tile), unique[-1], num=min(limit, unique.size))
        ).astype(np.int64)
    )
    edges = (edges + tile - 1) // tile * tile

    tiers: list[tuple[tuple[int, ...], int]] = []
    lower = 0
    for edge in edges:
        members = np.nonzero((widths > lower) & (widths <= edge))[0]
        if members.size:
            # np.nonzero returns ascending indices => Morton order preserved.
            tiers.append((tuple(int(i) for i in members), int(min(edge, slots))))
        lower = int(edge)
    if not tiers or len(tiers) == 1:
        return None
    covered = sum(len(t[0]) for t in tiers)
    if covered != num_leaves:  # defensive: never silently drop a leaf
        raise ValueError(
            f"reverse tiering covered {covered} of {num_leaves} leaves; "
            "every leaf must appear in exactly one tier"
        )
    # Accept only when the slot-visit saving is big enough to pay for the extra
    # indirection. Tiering makes the target-side gather go through an index array
    # instead of a consecutive range, and splits one scan into several smaller
    # ones; both cost throughput, and at small leaf counts the per-pass fixed cost
    # is amortised over very little work. MEASURED, near-field reverse only,
    # contention-corrected against the untouched far-field row:
    #
    #   N=200000  (782 leaves): predicted 1.64x fewer slot visits -> 4.3x SLOWER
    #   N=1000000 (3907 leaves): predicted 4.33x fewer slot visits -> 1.91x FASTER
    #
    # So the break-even predicted reduction lies between those; 3.0 is the
    # conservative pick. Calibrated on exactly two points on one A100 -- re-measure
    # before trusting it on other hardware or a very different occupancy profile.
    tiered_slots = sum(len(t[0]) * int(t[1]) for t in tiers)
    if tiered_slots <= 0:
        return None
    reduction = float(num_leaves * slots) / float(tiered_slots)
    if reduction < float(_grad_rev_tier_min_gain() if min_gain is None else min_gain):
        return None
    return tuple(tiers)


_TIER_CACHE_MAX = 8
_tier_cache: "OrderedDict[tuple[Any, ...], tuple[Any, Any]]" = OrderedDict()


def clear_leafpair_reverse_tier_cache() -> None:
    """Drop every memoized reverse-tier plan (tests / memory pressure).

    Returns
    -------
    None
        Clears the module-level cache in place.
    """
    _tier_cache.clear()


def _leafpair_reverse_tiers_cached(
    cache_key_mask: Any,
    source_valid: Any,
    *,
    slot_tile: int,
    max_tiers: Optional[int] = None,
    min_gain: Optional[float] = None,
) -> Optional[Tuple[Tuple[Tuple[int, ...], int], ...]]:
    """Memoized :func:`build_leafpair_reverse_tiers`, keyed on frozen topology.

    Tiering depends only on the payload's validity mask, which is frozen
    topology -- but the builder has to pull that mask to the host to histogram
    it. Uncached, that is a device-to-host copy of the whole padded mask on
    **every forward call** (32M elements at N=1000000), for a value that cannot
    change between steps of an optimisation loop.

    Keyed by the *identity* of the payload's own mask array, the same cheap-and-
    sound key :func:`~jaccpot.runtime._nearfield_fastlane.leaf_major_nearfield_payload_cached`
    uses: the entry keeps a strong reference to that array, so a live entry pins
    its key and no freed object can have its id reused by a different array.

    ``cache_key_mask`` is the raw payload attribute (stable across calls, since
    the payload itself is memoized); ``source_valid`` is what actually gets
    histogrammed. They are the same data -- passing both lets the reduction read
    the host-side original when there is one, instead of a fresh device copy.

    Parameters
    ----------
    cache_key_mask : Any
        The payload's own mask attribute, used only for its ``id()`` as the cache
        key. The entry keeps a strong reference to it, so a live entry pins its
        key and no freed object can have its id reused by a different array.
    source_valid : Any
        The same data, histogrammed by the builder.
    slot_tile : int
        Slot-tile width; part of the key.
    max_tiers : Optional[int]
        Tier cap; resolved before keying, so ``None`` and the resolved default
        share one entry.
    min_gain : Optional[float]
        Minimum gain factor; resolved before keying, as above.

    Returns
    -------
    Optional[Tuple[Tuple[Tuple[int, ...], int], ...]]
        The memoized tier plan, or ``None`` when tiering cannot pay.
    """
    resolved_max_tiers = _grad_rev_tier_max() if max_tiers is None else int(max_tiers)
    resolved_min_gain = (
        _grad_rev_tier_min_gain() if min_gain is None else float(min_gain)
    )
    key = (id(cache_key_mask), int(slot_tile), resolved_max_tiers, resolved_min_gain)
    hit = _tier_cache.get(key)
    if hit is not None:
        _tier_cache.move_to_end(key)
        return hit[1]

    source = cache_key_mask if isinstance(cache_key_mask, np.ndarray) else source_valid
    try:
        tiers = build_leafpair_reverse_tiers(
            source,
            slot_tile=slot_tile,
            max_tiers=resolved_max_tiers,
            min_gain=resolved_min_gain,
        )
    except jax.errors.JAXTypeError:
        # The mask reached us as a tracer, so no static slot width can be read.
        # The single full-width pass is always correct; do NOT cache this, since
        # the key would be a tracer's id.
        return None
    except Exception as exc:  # pragma: no cover - defensive
        # Tiering is a pure optimisation, so a failure here must not break an
        # otherwise-working gradient -- but it must not be silent either: falling
        # back costs ~1.9x on the reverse at N=1000000.
        warnings.warn(
            f"reverse-pass occupancy tiering failed ({exc!r}); falling back to a "
            "single full-width pass. The gradient is unaffected, but the reverse "
            "will be slower at large N.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None

    _tier_cache[key] = (cache_key_mask, tiers)
    while len(_tier_cache) > _TIER_CACHE_MAX:
        _tier_cache.popitem(last=False)
    return tiers


def _leafpair_accel_analytic_vjp(
    leaf_positions: Float[Array, "leaves w 3"],
    leaf_masses: Float[Array, "leaves w"],
    leaf_mask: Bool[Array, "leaves w"],
    leaf_particle_idx: Int[Array, "leaves w"],
    source_leaf_ids: Int[Array, "farleaves blocks blocksize"],
    source_valid: Bool[Array, "farleaves blocks blocksize"],
    cotangent: Float[Array, "n 3"],
    *,
    softening_sq: Array,
    G: Array,
    leaf_batch: int,
    slot_tile: int,
    skip_empty_tiles: bool = True,
    occupancy_sort: bool = False,
    tiers: Optional[Tuple[Tuple[Any, int], ...]] = None,
    parameter_cotangents: bool = False,
    softening_kernel: Optional[str] = None,
    leaf_softening_sq: Optional[Float[Array, "leaves w"]] = None,
    softening_combine: Optional[str] = None,
) -> Tuple[Array, ...]:
    """Analytic reverse of the leaf-pair near field in **O(N) memory**.

    Returns ``(leaf_positions_bar, leaf_masses_bar)`` for a particle-order output
    ``cotangent`` -- and, with ``parameter_cotangents``, the scalar cotangents of
    ``softening_sq`` and ``G`` appended: ``(..., softening_sq_bar, G_bar)``.

    Why hand-written rather than ``jax.vjp`` of a pure-JAX twin: a ``bwd`` rule is
    never itself differentiated, so everything it computes is a *transient* bounded
    by the tile size instead of a *residual* retained per scan iteration. Taking
    the reverse from ``jax.vjp(twin)`` is correct but linearizes the twin, which
    reinstates the twin's own O(edges * W) scan residuals as a peak during the
    backward -- ~67 GB at N=1048576 on the canonical leaf-256 config. This form
    keeps only O(N) accumulators, which is what makes 1M gradients reachable.

    The contraction is the same symmetric near-field tidal tensor already used by
    :func:`_pair_accel_cvjp_bwd`,
    ``J = -G sum_s m_s (I/r^3 - 3 r r^T / r^5)`` with ``J^T c = J c``, just applied
    per leaf pair and accumulated leaf-major so no particle-order scatter is
    needed (cotangents are w.r.t. the leaf-major tensors; the caller's gather
    transposes them back to particle order).

    Newton's third law supplies the source-side term: the contribution a target
    leaf receives from a source leaf gives equal and opposite position sensitivity
    to that source leaf, scattered by source leaf id.

    Parameters
    ----------
    leaf_positions : Float[Array, 'leaves w 3']
        Padded per-leaf positions ``[num_leaves, W, 3]``.
    leaf_masses : Float[Array, 'leaves w']
        Padded per-leaf masses ``[num_leaves, W]``.
    leaf_mask : Bool[Array, 'leaves w']
        Padded per-leaf validity ``[num_leaves, W]``; masked slots contribute
        exactly zero.
    leaf_particle_idx : Int[Array, 'leaves w']
        Particle index behind each padded slot ``[num_leaves, W]``, clipped so a
        masked slot cannot gather out of bounds.
    source_leaf_ids : Int[Array, 'farleaves blocks blocksize']
        Source leaf id per (target leaf, block, slot); reshaped to
        ``[num_leaves, num_slots]`` here. ``farleaves`` rather than ``leaves`` for
        the reason ``_large_n_blocks.py`` records: this rectangle tracks the
        far-field leaf view, which the octree backend (removed in the 2026-10
        cleanup) separated from the near-field leaf table.
    source_valid : Bool[Array, 'farleaves blocks blocksize']
        Validity mask with the same shape as ``source_leaf_ids``.
    cotangent : Float[Array, 'n 3']
        Output cotangent in **particle order** ``[N, 3]``; gathered leaf-major and
        masked exactly as the forward masks its output.
    softening_sq : Array
        Squared Plummer softening length.
    G : Array
        Gravitational constant. Normalised with ``jnp.asarray`` on entry -- a
        jitted caller can hand these over as host-side literals that do not
        implement ``__neg__``; see the comment at the site.
    leaf_batch : int
        Target leaves per scan step. Static under ``jit``; bounds the transient,
        not the result.
    slot_tile : int
        Source slots per tile within a batch. Static under ``jit``.
    skip_empty_tiles : bool
        Skip tiles whose slots are all invalid. Static under ``jit``; default
        ``True``.
    occupancy_sort : bool
        Process target leaves in occupancy order to even out tile fill. Static
        under ``jit``; default ``False``.
    tiers : Optional[Tuple[Tuple[Any, int], ...]]
        A precomputed tier plan from ``build_leafpair_reverse_tiers``: groups of
        target leaves sharing a slot width, so a low-occupancy leaf does not pay
        the global maximum. ``None`` runs untiered.

    parameter_cotangents : bool
        Also accumulate and return the cotangents of ``softening_sq`` and ``G``:
        two scalar accumulators in the scan carry, one masked reduction each per
        tile over terms the position rule already forms. With the forward
        ``a_t = -G sum_s m_s diff r^-3``, ``Gbar = -sum m r^-3 (c . diff)`` and
        ``softbar = (3/2) G sum m r^-5 (c . diff)``. Off by default so the two
        existing callers keep their two-tuple.

    softening_kernel : Optional[str]
        The pair kernel (:mod:`jaccpot.softening`). A compact kernel contracts
        ``-G m (g I + (1/r) dg/dr r r^T)`` and its ``dg/d(eps^2)``; Plummer keeps
        the expressions above bit for bit.
    leaf_softening_sq : Optional[Float[Array, 'leaves w']]
        Optional per-particle squared softening in leaf-major layout
        ``[num_leaves, W]``. When provided, overrides scalar ``softening_sq``
        and ``softening_sq_bar`` is returned with shape ``[num_leaves, W]``.
    softening_combine : Optional[str]
        Symmetric pairwise combining rule (``"max"`` or ``"mean"``) when
        ``leaf_softening_sq`` is provided.

    Returns
    -------
    Tuple[Array, ...]
        ``(leaf_positions_bar, leaf_masses_bar)`` in the leaf-major layout, both
        zero-shaped-like their primal when the tables are empty; with
        ``parameter_cotangents`` also ``softening_sq_bar`` (0-d for scalar
        softening or ``[num_leaves, W]`` for per-particle) and ``G_bar`` as 0-d
        arrays.
    """
    dtype = leaf_positions.dtype
    num_leaves = int(leaf_positions.shape[0])
    width = int(leaf_positions.shape[1])
    num_slots = int(source_leaf_ids.shape[1]) * int(source_leaf_ids.shape[2])
    per_particle = leaf_softening_sq is not None
    if num_leaves == 0 or width == 0 or num_slots == 0:
        empty = (jnp.zeros_like(leaf_positions), jnp.zeros_like(leaf_masses))
        if parameter_cotangents:
            soft_empty = (
                jnp.zeros_like(leaf_masses) if per_particle else jnp.zeros((), dtype)
            )
            return empty + (soft_empty, jnp.zeros((), dtype))
        return empty

    # Normalise the scalars to arrays. A caller whose ``G``/``softening_sq`` are
    # Python constants inside a jitted region hands them over as JAX host-side
    # literals (``TypedNdArray``), which reach this rule through the custom_vjp
    # residual and do not implement ``__neg__`` -- ``-G`` below then raises. The
    # single-GPU caller happens to pass concrete device arrays, so only a jitted
    # caller (e.g. the distributed shard_map body) trips it.
    G = jnp.asarray(G, dtype)
    kernel = resolve_softening_kernel(softening_kernel)
    combine = resolve_softening_combine(softening_combine)
    plummer = kernel == "plummer"
    if per_particle:
        leaf_soft_sq_arr = jnp.asarray(leaf_softening_sq, dtype)
        leaf_sp = per_particle_softening_params_from_sq(
            kernel, leaf_soft_sq_arr, combine=combine, dtype=dtype
        )
        kparams = None
    else:
        softening_sq = jnp.asarray(softening_sq, dtype)
        leaf_sp = None
        kparams = softening_params_from_sq(kernel, softening_sq, dtype)

    slot_ids = jnp.reshape(source_leaf_ids, (num_leaves, num_slots))
    slot_valid = jnp.reshape(source_valid, (num_leaves, num_slots))

    # Cotangent, gathered leaf-major and masked exactly as the forward masks its
    # output. O(N).
    cot_leaf = jnp.where(
        leaf_mask[..., None], cotangent[leaf_particle_idx], jnp.zeros((), dtype)
    )

    # DO NOT occupancy-SORT here (permuting the leaf arrays themselves). Tried and
    # measured **~6.8x SLOWER** at N=200000 (near-only reverse 1632 -> 20987 ms,
    # after dividing out a 1.9x GPU-contention factor read off the untouched
    # far-field row) and a wash at 1M. Leaves arrive in Morton order, which keeps
    # the per-tile source gather ``leaf_positions[safe_src]`` and the
    # ``.at[safe_src].add`` scatter spatially coherent; a global permutation
    # destroys that and the extra memory traffic dwarfs the arithmetic saved.
    #
    # ``tiers`` is the salvaged version of that idea. It changes only WHICH TARGET
    # leaves each pass visits and how many slots that pass reads -- source ids are
    # never renumbered and ``leaf_positions`` is never permuted, so source-side
    # locality is untouched. Each tier is a (leaf-index array, slot width) pair with
    # STATIC width, built on the host from the occupancy histogram, and leaves stay
    # in Morton order within a tier. A tier of near-empty leaves then reads only its
    # own narrow slot window instead of the global maximum, which is what actually
    # removes the padding: measured fill is 45% at N=200000 and 14.5% at N=1000000,
    # i.e. most of the rectangle is padding set by a single pathological leaf.
    del occupancy_sort

    batch = max(1, min(int(leaf_batch), num_leaves))
    tile = max(1, min(int(slot_tile), num_slots))
    leaf_offsets = jnp.arange(batch, dtype=INDEX_DTYPE)
    slot_offsets = jnp.arange(tile, dtype=INDEX_DTYPE)

    def _pass(
        carry: Tuple[Array, Array, Array, Array], tier_leaves: Array, tier_slots: int
    ) -> Tuple[Array, Array, Array, Array]:
        """One occupancy tier: ``tier_leaves`` targets against ``tier_slots`` slots.

        Parameters
        ----------
        carry : Tuple[Array, Array, Array, Array]
            ``(pos_bar, mass_bar, soft_bar, g_bar)`` accumulators threaded across
            tiers; the two scalars only move when ``parameter_cotangents``.
        tier_leaves : Array
            Global leaf ids in this tier, in Morton order. Ids are never
            renumbered -- only the visiting order changes.
        tier_slots : int
            This tier's slot width. Static, so the pass compiles to a
            right-sized ``lax.scan``.

        Returns
        -------
        Tuple[Array, Array, Array, Array]
            The updated ``(pos_bar, mass_bar, soft_bar, g_bar)`` accumulators.
        """
        tier_count = int(tier_leaves.shape[0])
        leaf_starts = jnp.arange(0, tier_count, batch, dtype=INDEX_DTYPE)
        slot_starts = jnp.arange(0, tier_slots, tile, dtype=INDEX_DTYPE)

        def leaf_body(
            carry: Tuple[Array, Array, Array, Array], leaf_start: Array
        ) -> Tuple[Tuple[Array, Array, Array, Array], None]:
            pos_bar, mass_bar, soft_bar, g_bar = carry
            pos_in_tier = leaf_start + leaf_offsets
            tgt_in_range = pos_in_tier < tier_count
            # Target leaf ids stay GLOBAL: only the visiting order changes.
            safe_tgt = tier_leaves[jnp.where(tgt_in_range, pos_in_tier, 0)]

            tgt_pos = leaf_positions[safe_tgt]  # (B, W, 3)
            tgt_mask = leaf_mask[safe_tgt] & tgt_in_range[:, None]
            cot_t = jnp.where(
                tgt_mask[..., None], cot_leaf[safe_tgt], jnp.zeros((), dtype)
            )
            tgt_sp = leaf_sp[safe_tgt] if per_particle else None  # (B, W, 2)

            def slot_body(
                inner: Tuple[Array, Array, Array, Array, Array, Array],
                slot_start: Array,
            ) -> Tuple[Tuple[Array, Array, Array, Array, Array, Array], None]:
                pos_acc, mass_acc, tgt_acc, soft_acc, tgt_soft_acc, g_acc = inner
                sl = slot_start + slot_offsets
                sl_in_range = sl < tier_slots
                safe_sl = jnp.where(sl_in_range, sl, 0)

                src_leaf = slot_ids[safe_tgt][:, safe_sl]  # (B, T)
                valid_slot = slot_valid[safe_tgt][:, safe_sl] & sl_in_range[None, :]
                valid_slot = valid_slot & tgt_in_range[:, None]
                safe_src = jnp.where(valid_slot, src_leaf, 0)

                def _apply(
                    acc_in: Tuple[Array, Array, Array, Array, Array, Array],
                ) -> Tuple[Array, Array, Array, Array, Array, Array]:
                    pos_in, mass_in, tgt_in, soft_in, tgt_soft_in, g_in = acc_in
                    src_pos = leaf_positions[safe_src]  # (B, T, W, 3)
                    src_mass = leaf_masses[safe_src]  # (B, T, W)
                    src_mask = leaf_mask[safe_src] & valid_slot[..., None]

                    # (B, T, Wt, Ws, 3)
                    diff = tgt_pos[:, None, :, None, :] - src_pos[:, :, None, :, :]
                    pair_mask = tgt_mask[:, None, :, None] & src_mask[:, :, None, :]
                    cot_b = cot_t[:, None, :, None, :]  # (B, 1, Wt, 1, 3)
                    cd = jnp.sum(cot_b * diff, axis=-1)  # (B, T, Wt, Ws)
                    m = src_mass[:, :, None, :, None]  # (B, T, 1, Ws, 1)
                    if per_particle:
                        src_sp = leaf_sp[safe_src]  # (B, T, Ws, 2)
                        p0_t = tgt_sp[:, None, :, None, 0]
                        p1_t = tgt_sp[:, None, :, None, 1]
                        p0_s = src_sp[:, :, None, :, 0]
                        p1_s = src_sp[:, :, None, :, 1]
                        pair_params = combine_pair_softening_params(
                            p0_t, p1_t, p0_s, p1_s, kernel, combine
                        )
                        r2 = jnp.sum(diff * diff, axis=-1)
                        inv_dist3, _, dgr = masked_pair_factors(
                            r2, pair_mask, pair_params, kernel, derivative=True
                        )
                        dgde = jnp.where(
                            pair_mask,
                            pair_softening_sq_derivative(
                                jnp.where(pair_mask, r2, 1.0), pair_params, kernel
                            ),
                            0.0,
                        )
                        pair = m * (
                            inv_dist3[..., None] * cot_b
                            + dgr[..., None] * cd[..., None] * diff
                        )
                    elif plummer:
                        dist_sq = jnp.sum(diff * diff, axis=-1) + softening_sq
                        safe_dist_sq = jnp.where(
                            pair_mask, dist_sq, jnp.ones_like(dist_sq)
                        )
                        inv_r = jnp.where(pair_mask, lax.rsqrt(safe_dist_sq), 0.0)
                        inv_dist3 = jnp.where(pair_mask, inv_r * inv_r * inv_r, 0.0)
                        inv_dist5 = jnp.where(pair_mask, inv_dist3 * inv_r * inv_r, 0.0)
                        pair = m * (
                            inv_dist3[..., None] * cot_b
                            - 3.0 * inv_dist5[..., None] * cd[..., None] * diff
                        )
                    else:
                        r2 = jnp.sum(diff * diff, axis=-1)
                        inv_dist3, _, dgr = masked_pair_factors(
                            r2, pair_mask, kparams, kernel, derivative=True
                        )
                        dgde = jnp.where(
                            pair_mask,
                            pair_softening_sq_derivative(
                                jnp.where(pair_mask, r2, 1.0), kparams, kernel
                            ),
                            0.0,
                        )
                        pair = m * (
                            inv_dist3[..., None] * cot_b
                            + dgr[..., None] * cd[..., None] * diff
                        )

                    # Target side: sum over sources (slots and their particles).
                    tgt_contrib = -G * jnp.sum(pair, axis=(1, 3))  # (B, Wt, 3)
                    # Source side (third law): sum over targets, scattered by source leaf.
                    src_contrib = G * jnp.sum(pair, axis=2)  # (B, T, Ws, 3)
                    src_mass_contrib = -G * jnp.sum(
                        inv_dist3 * cd, axis=2
                    )  # (B, T, Ws)

                    src_contrib = jnp.where(
                        valid_slot[..., None, None], src_contrib, 0.0
                    )
                    src_mass_contrib = jnp.where(
                        valid_slot[..., None], src_mass_contrib, 0.0
                    )

                    if parameter_cotangents:
                        # Masked pairs have inv_dist3 == inv_dist5 == 0, so no extra
                        # masking; `m * cd` is the product the mass cotangent reduces.
                        m_cd = src_mass[:, :, None, :] * cd  # (B, T, Wt, Ws)
                        g_in = g_in - jnp.sum(m_cd * inv_dist3)
                        if per_particle:
                            w_t, w_s = pair_softening_sq_weights(p0_t, p0_s, combine)
                            pair_sbar = -G * m_cd * dgde
                            tgt_soft_in = tgt_soft_in + jnp.sum(
                                pair_sbar * w_t, axis=(1, 3)
                            )
                            src_soft_contrib = jnp.where(
                                valid_slot[..., None],
                                jnp.sum(pair_sbar * w_s, axis=2),
                                0.0,
                            )
                            soft_in = soft_in.at[safe_src].add(src_soft_contrib)
                        elif plummer:
                            soft_in = soft_in + 1.5 * G * jnp.sum(m_cd * inv_dist5)
                        else:
                            soft_in = soft_in - G * jnp.sum(m_cd * dgde)

                    return (
                        pos_in.at[safe_src].add(src_contrib),
                        mass_in.at[safe_src].add(src_mass_contrib),
                        tgt_in + tgt_contrib,
                        soft_in,
                        tgt_soft_in,
                        g_in,
                    )

                if skip_empty_tiles:
                    return (
                        lax.cond(jnp.any(valid_slot), _apply, lambda acc: acc, inner),
                        None,
                    )
                return _apply(inner), None

            tgt_soft_zero = (
                jnp.zeros_like(tgt_pos[..., 0])
                if (per_particle and parameter_cotangents)
                else jnp.zeros((), dtype)
            )
            (pos_bar, mass_bar, tgt_total, soft_bar, tgt_soft_total, g_bar), _ = (
                lax.scan(
                    slot_body,
                    (
                        pos_bar,
                        mass_bar,
                        jnp.zeros_like(tgt_pos),
                        soft_bar,
                        tgt_soft_zero,
                        g_bar,
                    ),
                    slot_starts,
                )
            )
            tgt_total = jnp.where(tgt_in_range[:, None, None], tgt_total, 0.0)
            pos_bar = pos_bar.at[safe_tgt].add(tgt_total)
            if per_particle and parameter_cotangents:
                tgt_soft_total = jnp.where(tgt_in_range[:, None], tgt_soft_total, 0.0)
                soft_bar = soft_bar.at[safe_tgt].add(tgt_soft_total)
            return (pos_bar, mass_bar, soft_bar, g_bar), None

        return lax.scan(leaf_body, carry, leaf_starts)[0]

    carry = (
        jnp.zeros_like(leaf_positions),
        jnp.zeros_like(leaf_masses),
        (
            jnp.zeros_like(leaf_masses)
            if (per_particle and parameter_cotangents)
            else jnp.zeros((), dtype)
        ),
        jnp.zeros((), dtype),
    )
    if tiers is None:
        carry = _pass(carry, jnp.arange(num_leaves, dtype=INDEX_DTYPE), num_slots)
    else:
        # Python loop: tier count and each tier's slot width are STATIC, so every
        # pass compiles to its own right-sized scan.
        for tier_leaves, tier_slots in tiers:
            if len(tier_leaves) == 0 or int(tier_slots) == 0:
                continue
            carry = _pass(
                carry,
                jnp.asarray(tier_leaves, dtype=INDEX_DTYPE),
                int(tier_slots),
            )
    positions_bar, masses_bar, softening_bar, g_bar = carry
    if parameter_cotangents:
        return positions_bar, masses_bar, softening_bar, g_bar
    return positions_bar, masses_bar


def _pair_accel_masked_accels(
    target_positions: Float[Array, "pairs w 3"],
    source_positions: Float[Array, "pairs sw 3"],
    source_masses: Float[Array, "pairs sw"],
    target_mask: Bool[Array, "pairs w"],
    source_mask: Bool[Array, "pairs sw"],
    softening_sq: Union[float, Array],
    G: Array,
    softening_kernel: Optional[str] = None,
) -> Array:
    """Accel-only batched pair contributions (matches the accel output of
    :func:`_pair_contributions_batched`).

    Parameters
    ----------
    target_positions : Float[Array, 'pairs w 3']
        ``(B, Wt, 3)`` target positions.
    source_positions : Float[Array, 'pairs sw 3']
        ``(B, Ws, 3)`` source positions. ``sw`` is not ``w``: the two widths
        were observed differing, 5 against 7.
    source_masses : Float[Array, 'pairs sw']
        ``(B, Ws)`` source masses.
    target_mask : Bool[Array, 'pairs w']
        ``(B, Wt)`` boolean target validity.
    source_mask : Bool[Array, 'pairs sw']
        ``(B, Ws)`` boolean source validity.
    softening_sq : Union[float, Array]
        Squared Plummer-equivalent softening length.
    G : Array
        Gravitational constant.
    softening_kernel : Optional[str]
        The pair kernel (:mod:`jaccpot.softening`); ``None`` gives the default.

    Returns
    -------
    Array
        ``(B, Wt, 3)`` accelerations, zero on masked targets.
    """
    diff = target_positions[:, :, None, :] - source_positions[:, None, :, :]
    r2 = jnp.sum(diff * diff, axis=-1)
    pair_mask = target_mask[:, :, None] & source_mask[:, None, :]
    params = softening_params_from_sq(softening_kernel, softening_sq, r2.dtype)
    inv_dist3 = masked_pair_factors(r2, pair_mask, params, softening_kernel)[0]
    weighted = inv_dist3 * source_masses[:, None, :]
    accels = -G * jnp.sum(weighted[..., None] * diff, axis=2)
    return jnp.where(target_mask[..., None], accels, 0.0)


def _pair_accel_pair_terms(
    target_positions: Float[Array, "pairs w 3"],
    source_positions: Float[Array, "pairs sw 3"],
    target_mask: Bool[Array, "pairs w"],
    source_mask: Bool[Array, "pairs sw"],
    softening_sq: Union[float, Array],
) -> Tuple[Array, Array, Array]:
    """``(diff, inv_dist3, inv_dist5)`` exactly as :func:`_pair_accel_masked_accels`
    forms them.

    Factored out so the analytic reverse rule can REMATERIALIZE these
    ``(B, Wt, Ws)``-shaped pair intermediates instead of carrying them in the
    ``custom_vjp`` residual, without the forward and reverse expressions drifting
    apart. See :func:`_pair_accel_cvjp_fwd` for why that matters.

    Parameters
    ----------
    target_positions : Float[Array, 'pairs w 3']
        ``(B, Wt, 3)`` target positions.
    source_positions : Float[Array, 'pairs sw 3']
        ``(B, Ws, 3)`` source positions. ``sw`` is not ``w``: the two widths
        were observed differing, 5 against 7.
    target_mask : Bool[Array, 'pairs w']
        ``(B, Wt)`` boolean target validity.
    source_mask : Bool[Array, 'pairs sw']
        ``(B, Ws)`` boolean source validity.
    softening_sq : Union[float, Array]
        Squared Plummer softening length.

    Returns
    -------
    Tuple[Array, Array, Array]
        ``(diff, inv_dist3, inv_dist5)``, shapes ``(B, Wt, Ws, 3)`` and
        ``(B, Wt, Ws)`` twice. Masked pairs are exactly zero.
    """
    diff = target_positions[:, :, None, :] - source_positions[:, None, :, :]
    dist_sq = jnp.sum(diff * diff, axis=-1) + softening_sq
    pair_mask = target_mask[:, :, None] & source_mask[:, None, :]
    safe_dist_sq = jnp.where(pair_mask, dist_sq, jnp.ones_like(dist_sq))
    inv_r = jnp.where(pair_mask, lax.rsqrt(safe_dist_sq), 0.0)
    inv_dist3 = jnp.where(pair_mask, inv_r * inv_r * inv_r, 0.0)
    inv_dist5 = jnp.where(pair_mask, inv_dist3 * inv_r * inv_r, 0.0)
    return diff, inv_dist3, inv_dist5


def _pair_accel_kernel_terms(
    target_positions: Float[Array, "pairs w 3"],
    source_positions: Float[Array, "pairs sw 3"],
    target_mask: Bool[Array, "pairs w"],
    source_mask: Bool[Array, "pairs sw"],
    softening_sq: Union[float, Array],
    softening_kernel: Optional[str],
) -> Tuple[Array, Array, Array, Array]:
    """``(diff, g, (1/r) dg/dr, dg/d(eps^2))`` for a compact softening kernel.

    The general form of :func:`_pair_accel_pair_terms`, which stays the Plummer
    path so its reverse is unchanged bit for bit: there ``g = r^-3`` and ``(1/r)
    dg/dr = -3 r^-5``.

    Parameters
    ----------
    target_positions : Float[Array, 'pairs w 3']
        ``(B, Wt, 3)`` target positions.
    source_positions : Float[Array, 'pairs sw 3']
        ``(B, Ws, 3)`` source positions.
    target_mask : Bool[Array, 'pairs w']
        ``(B, Wt)`` boolean target validity.
    source_mask : Bool[Array, 'pairs sw']
        ``(B, Ws)`` boolean source validity.
    softening_sq : Union[float, Array]
        Squared Plummer-equivalent softening length.
    softening_kernel : Optional[str]
        The pair kernel.

    Returns
    -------
    Tuple[Array, Array, Array, Array]
        Shapes ``(B, Wt, Ws, 3)`` then ``(B, Wt, Ws)`` three times; masked pairs
        are exactly zero.
    """
    diff = target_positions[:, :, None, :] - source_positions[:, None, :, :]
    r2 = jnp.sum(diff * diff, axis=-1)
    pair_mask = target_mask[:, :, None] & source_mask[:, None, :]
    params = softening_params_from_sq(softening_kernel, softening_sq, r2.dtype)
    g, _, dg = masked_pair_factors(
        r2, pair_mask, params, softening_kernel, derivative=True
    )
    dgde = jnp.where(
        pair_mask,
        pair_softening_sq_derivative(
            jnp.where(pair_mask, r2, 1.0), params, softening_kernel
        ),
        0.0,
    )
    return diff, g, dg, dgde


# The residual `_pair_accel_cvjp_fwd` saves, spelled out. Seven entries and no pair
# intermediates: the O(B*Wt*Ws) terms are rematerialized in the reverse instead, which is
# the decision the comment inside `_fwd` measures at 52.14 GiB. So the annotation's job here
# is to make that shape of the residual explicit -- if a future change "optimises" by saving
# `diff` or `inv_dist3`, the tuple no longer matches and `_bwd` says so.
#
# What it does NOT catch, measured the same way as `_fast_lane.py`'s: the two float mask
# entries have the same shape as nothing else only because `w != sw`; where a caller has
# equal widths they become interchangeable and a swap passes. NUMERICS_AND_JAX section 1's
# rule stands -- re-run `bench/audit_reverse_residuals.py`, do not lean on this.
_PairAccelReverseResidual = Tuple[
    Float[Array, "pairs w 3"],  # target_positions
    Float[Array, "pairs sw 3"],  # source_positions
    Float[Array, "pairs sw"],  # source_masses
    Float[Array, "pairs w"],  # target_mask_f
    Float[Array, "pairs sw"],  # source_mask_f
    Array,  # softening_sq -- scalar, observed `()` in every call
    Array,  # G -- scalar, likewise
]


@partial(jax.custom_vjp, nondiff_argnums=(7,))
def _pair_accel_cvjp(
    target_positions: Float[Array, "pairs w 3"],
    source_positions: Float[Array, "pairs sw 3"],
    source_masses: Float[Array, "pairs sw"],
    target_mask_f: Float[Array, "pairs w"],
    source_mask_f: Float[Array, "pairs sw"],
    softening_sq: Array,
    G: Array,
    softening_kernel: Optional[str] = None,
) -> Array:
    """Accel-only batched near-field pair kernel with an analytic reverse rule.

    All arguments are float arrays (masks as 0/1 floats), so the reverse returns
    ordinary zero cotangents for the masks -- no closure over tracers (which
    ``custom_vjp`` forbids) -- and analytic cotangents for ``softening_sq`` and
    ``G``, which the force is smooth in. The forward is
    byte-identical to the accel output of :func:`_pair_contributions_batched`; the
    reverse is the analytic symmetric near-field tidal tensor
    ``J = -G Σ_s m_s (I/r³ − 3 r rᵀ/r⁵)`` contracted with the output cotangent
    (``Jᵀc = Jc``) in one extra pair pass -- exactly the reverse rule a future
    fused-Pallas near-field ``custom_vjp`` reuses. Verified bit-for-bit against
    autodiff in ``tests/unit/test_custom_vjp_parity.py``.

    Parameters
    ----------
    target_positions : Float[Array, 'pairs w 3']
        ``(B, Wt, 3)`` target positions.
    source_positions : Float[Array, 'pairs sw 3']
        ``(B, Ws, 3)`` source positions. ``sw`` is not ``w``: the two widths
        were observed differing, 5 against 7.
    source_masses : Float[Array, 'pairs sw']
        ``(B, Ws)`` source masses.
    target_mask_f : Float[Array, 'pairs w']
        ``(B, Wt)`` target validity as 0/1 floats, thresholded at ``0.5``.
    source_mask_f : Float[Array, 'pairs sw']
        ``(B, Ws)`` source validity, same encoding.
    softening_sq : Array
        Squared Plummer-equivalent softening length.
    G : Array
        Gravitational constant.
    softening_kernel : Optional[str]
        The pair kernel, static (a ``nondiff_argnums`` entry). For a compact
        kernel the reverse contracts ``-G m (g I + (1/r) dg/dr r r^T)`` instead.

    Returns
    -------
    Array
        ``(B, Wt, 3)`` accelerations, zero on masked targets.
    """
    target_mask = target_mask_f > 0.5
    source_mask = source_mask_f > 0.5
    return _pair_accel_masked_accels(
        target_positions,
        source_positions,
        source_masses,
        target_mask,
        source_mask,
        softening_sq,
        G,
        softening_kernel,
    )


def _pair_accel_cvjp_fwd(
    target_positions: Float[Array, "pairs w 3"],
    source_positions: Float[Array, "pairs sw 3"],
    source_masses: Float[Array, "pairs sw"],
    target_mask_f: Float[Array, "pairs w"],
    source_mask_f: Float[Array, "pairs sw"],
    softening_sq: Array,
    G: Array,
    softening_kernel: Optional[str] = None,
) -> Tuple[Array, _PairAccelReverseResidual]:
    # The residual carries only the O(B*W) INPUTS; the O(B*Wt*Ws) pair
    # intermediates are rematerialized in the reverse pass. Storing
    # (diff, inv_dist3, inv_dist5) instead cost 5 doubles per particle PAIR, and
    # because the bucketed near-field drives this kernel from a ``lax.scan`` over
    # edge chunks, reverse mode retained EVERY chunk's residual -- i.e.
    # ``40 * near_field_edges * max_leaf_size**2`` bytes in total, independent of
    # ``edge_chunk_size``. Measured: a single 52.14 GiB ``diff`` allocation at
    # N=65536 / leaf 64 on a 40 GB A100, versus 1.13 GB for the whole forward.
    # Recomputing costs one extra pair pass inside a backward that already
    # materializes a (B, Wt, Ws, 3) array, and keeps the reverse residual
    # O(edges * max_leaf_size) so galaxy-scale N fits.
    accels = _pair_accel_masked_accels(
        target_positions,
        source_positions,
        source_masses,
        target_mask_f > 0.5,
        source_mask_f > 0.5,
        softening_sq,
        G,
        softening_kernel,
    )
    residual = (
        target_positions,
        source_positions,
        source_masses,
        target_mask_f,
        source_mask_f,
        jnp.asarray(softening_sq),
        jnp.asarray(G),
    )
    return accels, residual


def _pair_accel_cvjp_bwd(
    softening_kernel: Optional[str],
    residual: _PairAccelReverseResidual,
    cotangent: Float[Array, "pairs w 3"],
) -> Tuple[Array, ...]:
    (
        target_positions,
        source_positions,
        source_masses,
        target_mask_f,
        source_mask_f,
        softening_sq,
        G,
    ) = residual
    # Forward masks accels by target_mask, so mask the incoming cotangent alike.
    cot = jnp.where(target_mask_f[..., None] > 0.5, cotangent, 0.0)  # (B, Wt, 3)
    m = source_masses[:, None, :, None]  # (B, 1, Ws, 1)
    plummer = resolve_softening_kernel(softening_kernel) == "plummer"
    if plummer:
        # Rematerialize the pair intermediates the forward deliberately did not
        # save (see _pair_accel_cvjp_fwd). Same expressions, so the analytic
        # reverse below is unchanged bit-for-bit.
        diff, inv_dist3, inv_dist5 = _pair_accel_pair_terms(
            target_positions,
            source_positions,
            target_mask_f > 0.5,
            source_mask_f > 0.5,
            softening_sq,
        )
        cd = jnp.sum(cot[:, :, None, :] * diff, axis=-1)  # (B, Wt, Ws) = c_t · r_ts
        # per-pair P_{t,s,l} = m_s [ inv_dist3 c_{t,l} - 3 inv_dist5 (c_t·r) r_l ]
        pair = m * (
            inv_dist3[..., None] * cot[:, :, None, :]
            - 3.0 * inv_dist5[..., None] * cd[..., None] * diff
        )  # (B, Wt, Ws, 3)
    else:
        # The same contraction with the kernel's g and (1/r) dg/dr.
        diff, inv_dist3, dg, dgde = _pair_accel_kernel_terms(
            target_positions,
            source_positions,
            target_mask_f > 0.5,
            source_mask_f > 0.5,
            softening_sq,
            softening_kernel,
        )
        cd = jnp.sum(cot[:, :, None, :] * diff, axis=-1)
        pair = m * (
            inv_dist3[..., None] * cot[:, :, None, :]
            + dg[..., None] * cd[..., None] * diff
        )
    target_positions_bar = -G * jnp.sum(pair, axis=2)  # sum over sources
    source_positions_bar = G * jnp.sum(pair, axis=1)  # sum over targets (3rd law)
    source_masses_bar = -G * jnp.sum(inv_dist3 * cd, axis=1)  # sum over targets
    # The two scalar parameters the force is smooth in. The forward is
    # a_t = -G sum_s m_s diff_ts r^-3 with r^2 = |diff|^2 + softening_sq, so
    #   Gbar    = sum_ts (a_t / G) . c_t          = -sum_ts m_s r^-3 (c_t . diff)
    #   softbar = sum_ts d a_t / d(soft) . c_t    = (3/2) G sum_ts m_s r^-5 (c_t . diff)
    # -- one masked reduction each over tiles the position rule already formed.
    # Until 2026-09-04 both were returned as zeros on the grounds that they are
    # "non-differentiated inputs"; they are inputs the forward multiplies by, and a
    # zero here silently drops the near field's whole share of d/d(softening) and
    # d/dG (the same defect jaccpot#319 fixed in the mutual Pallas kernel).
    m_cd = source_masses[:, None, :] * cd  # (B, Wt, Ws)
    G_bar = -jnp.sum(m_cd * inv_dist3)
    if plummer:
        softening_bar = 1.5 * G * jnp.sum(m_cd * inv_dist5)
    else:
        # d a_t / d(eps^2) = -G sum_s m_s diff dg/d(eps^2)
        softening_bar = -G * jnp.sum(m_cd * dgde)
    # Masks are discrete and get zero cotangents; they travel as floats so the zero
    # is an ordinary float zero rather than a float0.
    return (
        target_positions_bar,
        source_positions_bar,
        source_masses_bar,
        jnp.zeros_like(target_mask_f),
        jnp.zeros_like(source_mask_f),
        jnp.reshape(softening_bar.astype(softening_sq.dtype), jnp.shape(softening_sq)),
        jnp.reshape(G_bar.astype(G.dtype), jnp.shape(G)),
    )


_pair_accel_cvjp.defvjp(_pair_accel_cvjp_fwd, _pair_accel_cvjp_bwd)


def _pair_accel_per_particle_masked(
    target_positions: Float[Array, "pairs w 3"],
    source_positions: Float[Array, "pairs sw 3"],
    source_masses: Float[Array, "pairs sw"],
    target_mask: Bool[Array, "pairs w"],
    source_mask: Bool[Array, "pairs sw"],
    target_softening_sq: Float[Array, "pairs w"],
    source_softening_sq: Float[Array, "pairs sw"],
    G: Array,
    softening_kernel: Optional[str] = None,
    softening_combine: Optional[str] = None,
) -> Array:
    """Accel-only batched pair contributions with per-particle softening."""
    diff = target_positions[:, :, None, :] - source_positions[:, None, :, :]
    r2 = jnp.sum(diff * diff, axis=-1)
    pair_mask = target_mask[:, :, None] & source_mask[:, None, :]
    kernel = resolve_softening_kernel(softening_kernel)
    combine = resolve_softening_combine(softening_combine)
    tgt_sp = per_particle_softening_params_from_sq(
        kernel, target_softening_sq, combine=combine, dtype=r2.dtype
    )
    src_sp = per_particle_softening_params_from_sq(
        kernel, source_softening_sq, combine=combine, dtype=r2.dtype
    )
    params = combine_pair_softening_params(
        tgt_sp[:, :, None, 0],
        tgt_sp[:, :, None, 1],
        src_sp[:, None, :, 0],
        src_sp[:, None, :, 1],
        kernel,
        combine,
    )
    inv_dist3 = masked_pair_factors(r2, pair_mask, params, kernel)[0]
    weighted = inv_dist3 * source_masses[:, None, :]
    accels = -G * jnp.sum(weighted[..., None] * diff, axis=2)
    return jnp.where(target_mask[..., None], accels, 0.0)


@partial(jax.custom_vjp, nondiff_argnums=(8, 9))
def _pair_accel_per_particle_cvjp(
    target_positions: Float[Array, "pairs w 3"],
    source_positions: Float[Array, "pairs sw 3"],
    source_masses: Float[Array, "pairs sw"],
    target_mask_f: Float[Array, "pairs w"],
    source_mask_f: Float[Array, "pairs sw"],
    target_softening_sq: Float[Array, "pairs w"],
    source_softening_sq: Float[Array, "pairs sw"],
    G: Array,
    softening_kernel: Optional[str] = None,
    softening_combine: Optional[str] = None,
) -> Array:
    """Analytic ``custom_vjp`` twin of :func:`_pair_accel_cvjp` for per-particle softening."""
    return _pair_accel_per_particle_masked(
        target_positions,
        source_positions,
        source_masses,
        target_mask_f > 0.5,
        source_mask_f > 0.5,
        target_softening_sq,
        source_softening_sq,
        G,
        softening_kernel,
        softening_combine,
    )


def _pair_accel_per_particle_cvjp_fwd(
    target_positions: Float[Array, "pairs w 3"],
    source_positions: Float[Array, "pairs sw 3"],
    source_masses: Float[Array, "pairs sw"],
    target_mask_f: Float[Array, "pairs w"],
    source_mask_f: Float[Array, "pairs sw"],
    target_softening_sq: Float[Array, "pairs w"],
    source_softening_sq: Float[Array, "pairs sw"],
    G: Array,
    softening_kernel: Optional[str] = None,
    softening_combine: Optional[str] = None,
) -> Tuple[Array, Tuple[Array, ...]]:
    accels = _pair_accel_per_particle_masked(
        target_positions,
        source_positions,
        source_masses,
        target_mask_f > 0.5,
        source_mask_f > 0.5,
        target_softening_sq,
        source_softening_sq,
        G,
        softening_kernel,
        softening_combine,
    )
    return accels, (
        target_positions,
        source_positions,
        source_masses,
        target_mask_f,
        source_mask_f,
        target_softening_sq,
        source_softening_sq,
        jnp.asarray(G),
    )


def _pair_accel_per_particle_cvjp_bwd(
    softening_kernel: Optional[str],
    softening_combine: Optional[str],
    residual: Tuple[Array, ...],
    cotangent: Float[Array, "pairs w 3"],
) -> Tuple[Array, ...]:
    (
        target_positions,
        source_positions,
        source_masses,
        target_mask_f,
        source_mask_f,
        target_softening_sq,
        source_softening_sq,
        G,
    ) = residual
    target_mask = target_mask_f > 0.5
    source_mask = source_mask_f > 0.5
    cot = jnp.where(target_mask[..., None], cotangent, 0.0)
    diff = target_positions[:, :, None, :] - source_positions[:, None, :, :]
    r2 = jnp.sum(diff * diff, axis=-1)
    pair_mask = target_mask[:, :, None] & source_mask[:, None, :]
    kernel = resolve_softening_kernel(softening_kernel)
    combine = resolve_softening_combine(softening_combine)
    tgt_sp = per_particle_softening_params_from_sq(
        kernel, target_softening_sq, combine=combine, dtype=r2.dtype
    )
    src_sp = per_particle_softening_params_from_sq(
        kernel, source_softening_sq, combine=combine, dtype=r2.dtype
    )
    p0_t = tgt_sp[:, :, None, 0]
    p1_t = tgt_sp[:, :, None, 1]
    p0_s = src_sp[:, None, :, 0]
    p1_s = src_sp[:, None, :, 1]
    params = combine_pair_softening_params(p0_t, p1_t, p0_s, p1_s, kernel, combine)
    inv_dist3, _, dg = masked_pair_factors(
        r2, pair_mask, params, kernel, derivative=True
    )
    dgde = jnp.where(
        pair_mask,
        pair_softening_sq_derivative(jnp.where(pair_mask, r2, 1.0), params, kernel),
        0.0,
    )
    m = source_masses[:, None, :, None]
    cd = jnp.sum(cot[:, :, None, :] * diff, axis=-1)
    pair = m * (
        inv_dist3[..., None] * cot[:, :, None, :] + dg[..., None] * cd[..., None] * diff
    )
    target_positions_bar = -G * jnp.sum(pair, axis=2)
    source_positions_bar = G * jnp.sum(pair, axis=1)
    source_masses_bar = -G * jnp.sum(inv_dist3 * cd, axis=1)
    m_cd = source_masses[:, None, :] * cd
    G_bar = -jnp.sum(m_cd * inv_dist3)
    w_t, w_s = pair_softening_sq_weights(p0_t, p0_s, combine)
    pair_sbar = -G * m_cd * dgde
    target_soft_bar = jnp.sum(pair_sbar * w_t, axis=2).astype(target_softening_sq.dtype)
    source_soft_bar = jnp.sum(pair_sbar * w_s, axis=1).astype(source_softening_sq.dtype)
    return (
        target_positions_bar,
        source_positions_bar,
        source_masses_bar,
        jnp.zeros_like(target_mask_f),
        jnp.zeros_like(source_mask_f),
        target_soft_bar,
        source_soft_bar,
        jnp.reshape(G_bar.astype(G.dtype), jnp.shape(G)),
    )


_pair_accel_per_particle_cvjp.defvjp(
    _pair_accel_per_particle_cvjp_fwd, _pair_accel_per_particle_cvjp_bwd
)
