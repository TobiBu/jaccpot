"""The single-GPU fused lane, per device, under one ``shard_map``.

The distributed FMM (:mod:`jaccpot.distributed.fmm`) is a separately assembled
per-device pipeline: a bucket radix tree rebuilt in-trace, the traced dual-tree
wavefront walk, by-level JAX cascades, the pure-JAX rotate-scale M2L and the
rectangle near-field kernel. None of the sub-10 ms kernels reach it, and it runs
0.2-1.3 M particles/s against the fused lane's 17 M.

This module runs the *fused* lane's own pipeline on each device instead. The
per-device force is exactly what ``strict_run_v2`` computes per endpoint --
refresh the static template, then evaluate -- with three differences that the
mesh forces and that are the whole content of this module:

1. **The Morton box is global, not per shard.** The fused step infers its box
   from the positions it is handed; per device that gives every card its own
   frame and makes cell codes incomparable across domains. The box is taken from
   :func:`yggdrax.distributed.partition.global_bounds` and passed in explicitly.
   The refresh already accepts one, so nothing downstream changes.
2. **Dead padding rows are cut.** A shard is capacity-padded, and
   ``num_valid`` keeps those rows out of the leaves.
3. **Overflow leaves the map reduced.** A capacity that saturated on one device
   must be visible to all of them, or one card silently truncates its lists
   while its peers look clean.

**Array convention, and it is a trap.** ``shard_map`` does NOT remove the mapped
axis: with ``in_specs=P("gpus")`` a ``(ndev, cap, 3)`` input arrives inside the
body as ``(1, cap, 3)``, so a ``min(axis=0)`` reduces the device axis instead of
the particles and every subsequent collective compares whole shards elementwise
-- silently, with plausible shapes. This module therefore follows the convention
:mod:`jaccpot.distributed.fmm` already uses: particle arrays are passed FLAT as
``(ndev * cap, ...)`` so a device sees ``(cap, ...)``. Per-device pytrees that
genuinely need a leading device axis (the prepared states) are sliced with
``[0]`` on entry.

Static shapes come from a :class:`~jaccpot.runtime.capacity_plan.FusedCapacityPlan`
rather than from the process-level registry, because inside ``shard_map`` no
eager prepare ever fills that registry -- see the plan module for what fails
silently when it is cold.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Union

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

__all__ = [
    "AXIS_NAME",
    "RAGGED_EXCHANGE_XLA_FLAGS",
    "assemble_prepared_states",
    "bounds_from_extents",
    "cube_bounds",
    "fused_force_step",
    "global_mesh_bounds",
    "host_mesh_bounds",
    "live_extent",
    "make_fused_force_evaluator",
    "reduce_flag_across_mesh",
    "stack_prepared_states",
]

#: Mesh axis the distributed lanes agree on (matches ``yggdrax.distributed``).
AXIS_NAME = "gpus"

#: Add these to ``XLA_FLAGS`` before JAX starts its GPU backend. XLA reads its flags
#: once, so jaccpot cannot set them for you; the mesh evaluator warns when one is
#: missing. Together they select XLA's NCCL send/recv ``ragged_all_to_all``:
#:
#: * ``one_shot_kernel=false``: XLA's default one-shot kernel stores straight into
#:   peer memory and, across PCIe (no NVLink), takes 4-6x the NCCL path's time at the
#:   cross field's message sizes (``bench/multigpu_exchange_bench.py``: 2026-10-02 on
#:   jax 0.10.2, A100 pairs on one PCIe switch and across switches alike; 2026-10-12 on
#:   jax 0.11.2 across sockets, e.g. 65,536 rows of 312 float32: 37.5 vs 6.4-7.0 ms).
#:   On the 2-card force that was 41.1 -> 33.2 ms at 2e5 particles per card and
#:   189 -> 138 ms at 1e6, with bit-identical forces.
#: * ``allow_..._nccl_send_recv_fallback=true``: from jax 0.11, XLA refuses that path
#:   without it (INVALID_ARGUMENT).
#: * ``use_barrier_with_nccl=false``: jax 0.11 turned this on by default, and with it
#:   on the NCCL path delivers none of the cross-device rows and the next call
#:   deadlocks (``bench/repro_jax_ragged_all_to_all_nccl_fallback.py``, pure JAX: from
#:   ~512 rows of 56 float32 per message up, on 0.11.2 and on 0.10.2 with the flag
#:   set). It is how the fused two-card lane hung on 0.11.2.
#:
#: ``xla_gpu_ragged_all_to_all_mode=symmetric`` hangs on that hardware and
#: ``=private`` is slower still; XLA's ragged decomposer is ~1.2x the NCCL time.
RAGGED_EXCHANGE_XLA_FLAGS = (
    "--xla_gpu_unsupported_use_ragged_all_to_all_one_shot_kernel=false "
    "--xla_gpu_allow_ragged_all_to_all_nccl_send_recv_fallback=true "
    "--xla_gpu_experimental_ragged_all_to_all_use_barrier_with_nccl=false"
)

_WARNED_RAGGED_FLAG: list[bool] = []


def _missing_ragged_exchange_flags(xla_flags: str) -> list[str]:
    """The flags of :data:`RAGGED_EXCHANGE_XLA_FLAGS` that ``xla_flags`` does not set.

    Parameters
    ----------
    xla_flags : str
        An ``XLA_FLAGS`` string. A later ``--name=value`` wins, as in XLA.

    Returns
    -------
    list[str]
        The wanted ``--name=value`` tokens that are absent or set to another value.
    """
    values: dict[str, str] = {}
    for token in xla_flags.split():
        name, _, value = token.partition("=")
        values[name] = value.lower() if value else "true"
    missing = []
    for wanted in RAGGED_EXCHANGE_XLA_FLAGS.split():
        name, _, value = wanted.partition("=")
        if values.get(name) != value:
            missing.append(wanted)
    return missing


def _warn_if_slow_ragged_exchange(mesh: Any) -> None:
    """Warn once when a multi-GPU mesh runs without :data:`RAGGED_EXCHANGE_XLA_FLAGS`.

    Parameters
    ----------
    mesh : Any
        The device mesh the evaluator is built on; only its devices are read.

    Returns
    -------
    None
        Emits at most one ``RuntimeWarning`` per process.
    """
    import warnings

    from jaccpot._env import env_text

    if _WARNED_RAGGED_FLAG:
        return
    devices = list(getattr(mesh, "devices", np.zeros(0)).flat)
    if len(devices) < 2 or getattr(devices[0], "platform", "") != "gpu":
        return
    missing = _missing_ragged_exchange_flags(env_text("XLA_FLAGS"))
    if not missing:
        return
    _WARNED_RAGGED_FLAG.append(True)
    one_shot_flag = RAGGED_EXCHANGE_XLA_FLAGS.split()[0]
    if one_shot_flag in missing:
        why = (
            "the multi-GPU fused lane is running with XLA's default one-shot "
            "ragged_all_to_all, which is 4-6x slower than the NCCL path on PCIe GPUs"
        )
    else:
        why = (
            "XLA_FLAGS selects the NCCL ragged_all_to_all without "
            f"{' '.join(missing)}; without the barrier flag that path delivers no "
            "cross-device rows and deadlocks on the next call (jax 0.11 turned the "
            "barrier on by default)"
        )
    warnings.warn(
        f"{why}; start the process with XLA_FLAGS='{RAGGED_EXCHANGE_XLA_FLAGS}' "
        "(jaccpot.distributed.fused.RAGGED_EXCHANGE_XLA_FLAGS).",
        RuntimeWarning,
        stacklevel=3,
    )


def _refuse_error_criterion(solver: Any, *, entry: str) -> None:
    """Refuse Dehnen's error criterion (eq 16a) on the fused multi-GPU lane.

    The single-card fused lane runs ``mac_type='dehnen_error'`` by carrying eq
    (16b)'s per-particle force scale ``f_b`` from one step's evaluation into the
    next step's walk. This lane carries none: :func:`fused_force_step` refreshes
    without a force scale, so the local walks keep the eager prepare's ``f_b`` for
    good, and the cross-domain walks test the geometric MAC at ``theta`` whatever
    the solver asked for. A run would silently use another criterion, so every
    entry point raises instead, before anything is built. The mesh lane
    (:mod:`jaccpot.distributed.fmm`) carries the criterion and is not affected.

    Parameters
    ----------
    solver : Any
        The ``FastMultipoleMethod`` (or its runtime impl) the lane would run.
    entry : str
        The entry point's name, for the message.

    Returns
    -------
    None
        Returns normally when the solver uses a geometric MAC.

    Raises
    ------
    NotImplementedError
        If the solver evaluates Dehnen's error criterion: ``mac_type`` is
        ``'dehnen_error'`` (or the refuted ``'dehnen_theta'``), or
        ``adaptive_error_model`` is ``'dehnen_paper'``.
    """
    engine = getattr(solver, "_impl", solver)
    uses_criterion = getattr(engine, "_uses_paper_style_traversal_policy", None)
    if uses_criterion is None or not uses_criterion():
        return
    mac_type = str(getattr(engine, "mac_type", ""))
    if mac_type in ("dehnen_error", "dehnen_theta"):
        asked = f"mac_type={mac_type!r}"
    else:
        asked = f"adaptive_error_model={engine.adaptive_error_model!r}"
    raise NotImplementedError(
        f"{entry}: {asked} (Dehnen's error criterion, eq 16a) is not supported on "
        "the fused multi-GPU lane yet: its force step carries no per-particle force "
        "scale f_b and its cross-domain walks test the geometric MAC only, so the "
        "criterion would be silently replaced. Run the criterion on the single-card "
        "fused lane (one device) or on the mesh lane (jaccpot.distributed.fmm), or "
        "use the geometric criterion mac_type='dehnen' here."
    )


def global_mesh_bounds(
    positions: Array,
    *,
    num_valid: Optional[Array] = None,
    axis_name: str = AXIS_NAME,
    pad: float = 1e-6,
    cubic: Optional[bool] = None,
) -> tuple[Array, Array]:
    """Morton box covering every device's particles.

    Every device must encode into the SAME frame or its cell codes mean nothing
    to any other device: leaf codes stop being comparable, aligned domain
    boundaries stop lining up, and the imported forest indexes a different space
    from the local tree. One all-reduce per force buys all of that.

    Dead padding rows are excluded by folding them onto a live position rather
    than by masking with infinities, so the reduction stays finite even on a
    device whose shard is entirely padding.

    Parameters
    ----------
    positions : Array
        This device's padded positions ``(cap, 3)``.
    num_valid : Optional[Array]
        Number of leading live rows; ``None`` treats every row as live.
    axis_name : str
        Mesh axis to reduce over.
    pad : float
        Fractional slack added to each side, so a particle never sits exactly on
        the box edge.
    cubic : Optional[bool]
        The configured box shape (:func:`cube_bounds`).

    Returns
    -------
    tuple[Array, Array]
        ``(min_corner, max_corner)``, identical on every device.
    """
    pos = jnp.asarray(positions)
    if num_valid is not None:
        live = jnp.arange(pos.shape[0]) < jnp.asarray(num_valid)
        # Fold dead rows onto row 0: it is a real position, so it can only
        # tighten nothing and widen nothing. Masking with +-inf would make a
        # fully padded shard reduce to inf and poison the whole mesh.
        pos = jnp.where(live[:, None], pos, pos[0][None, :])
    lo = jax.lax.pmin(jnp.min(pos, axis=0), axis_name)
    hi = jax.lax.pmax(jnp.max(pos, axis=0), axis_name)
    return cube_bounds(lo, hi, pad=pad, cubic=cubic)


def host_mesh_bounds(
    positions: list,
    num_valid: list,
    *,
    pad: float = 1e-6,
    cubic: Optional[bool] = None,
) -> tuple[Array, Array]:
    """:func:`global_mesh_bounds` on the host, from per-device pieces.

    For setup code that has every shard in hand and must reproduce the box the traced
    force will build in -- e.g. to measure the capacity plan on the trees the force
    actually walks (:func:`~jaccpot.runtime.capacity_plan.measure_shard_plan`).

    Parameters
    ----------
    positions : list
        Per-device padded positions ``(cap, 3)``.
    num_valid : list
        Per-device live row counts.
    pad : float
        As :func:`global_mesh_bounds`.
    cubic : Optional[bool]
        As :func:`global_mesh_bounds`.

    Returns
    -------
    tuple[Array, Array]
        ``(min_corner, max_corner)``, the same box the mesh reduction gives.
    """
    extents = [live_extent(pos, n) for pos, n in zip(positions, num_valid)]
    return bounds_from_extents(extents, pad=pad, cubic=cubic)


def live_extent(positions: Any, num_valid: int) -> Optional[tuple[Array, Array]]:
    """One device's ``(min, max)`` corner over its live rows, or ``None`` if empty.

    Parameters
    ----------
    positions : Any
        ``(cap, 3)`` padded positions.
    num_valid : int
        Live rows.

    Returns
    -------
    Optional[tuple[Array, Array]]
        The corners, or ``None``.
    """
    live = jnp.asarray(positions)[: int(num_valid)]
    if int(live.shape[0]) == 0:
        return None
    return jnp.min(live, axis=0), jnp.max(live, axis=0)


def bounds_from_extents(
    extents: list, *, pad: float = 1e-6, cubic: Optional[bool] = None
) -> tuple[Array, Array]:
    """:func:`host_mesh_bounds` from the devices' :func:`live_extent` (mesh order).

    Min and max are exact, so the box does not depend on which process measured
    which device (the multi-process prepare gathers the extents).

    Parameters
    ----------
    extents : list
        Per device ``(min, max)`` or ``None`` (no live row).
    pad : float
        As :func:`global_mesh_bounds`.
    cubic : Optional[bool]
        As :func:`global_mesh_bounds`.

    Returns
    -------
    tuple[Array, Array]
        ``(min_corner, max_corner)``.
    """
    los = [jnp.asarray(e[0]) for e in extents if e is not None]
    his = [jnp.asarray(e[1]) for e in extents if e is not None]
    lo = jnp.min(jnp.stack(los), axis=0)
    hi = jnp.max(jnp.stack(his), axis=0)
    return cube_bounds(lo, hi, pad=pad, cubic=cubic)


def cube_bounds(
    lo: Array, hi: Array, *, pad: float, cubic: Optional[bool] = None
) -> tuple[Array, Array]:
    """Padded Morton box around ``[lo, hi]``; a cube if ``JACCPOT_CUBIC_BOUNDS=1``.

    ``morton_encode`` normalises each axis by its OWN extent, so a box that is longer
    in x than in z makes every octree cell longer in x than in z by the same factor --
    and a handful of outliers decide that factor. A cube makes every cell a cube.

    It is OPT-IN because it is a trade, not a fix (one A100, Plummer, leaf 64, theta
    0.8, p6, interleaved A/B, 2026-10-02):

    ====  ======================  ======================
    N     per-axis box            cube
    ====  ======================  ======================
    2M    111.0 ms, 8.7e-4        125.8 ms, 4.5e-4
    4M    374 ms, 2.7e-3          256 ms, 4.9e-4
    8M    393.9 ms, 4.6e-4        502.8 ms, 4.0e-4
    ====  ======================  ======================

    The 4M draw (box 3.2:1) is pathological under the per-axis box -- 58.1M directed
    far pairs against 14.2M in the cube -- but at 2M and 8M the cube walks MORE pairs,
    so how the dense core sits on the Morton grid matters more than the box's aspect.

    Kept a separate function so the reference arm of a probe can build exactly the
    box the mesh builds.

    Parameters
    ----------
    lo, hi : Array
        Per-axis minimum and maximum of the live positions, shape ``(3,)``.
    pad : float
        Fractional slack added to each side.
    cubic : Optional[bool]
        The solver's ``TreeConfig.cubic_bounds`` (``preset="galaxy"``: ``True``),
        which the single card's box honours: ``JACCPOT_CUBIC_BOUNDS`` wins when it
        is set, as there (``kernels._evaluate._cubic_bounds_active``). ``None``
        (the stacked route's default): the environment alone.

    Returns
    -------
    tuple[Array, Array]
        ``(min_corner, max_corner)``.
    """
    from jaccpot._env import env_flag
    from jaccpot.runtime.kernels._evaluate import _cubic_bounds_active

    lo = jnp.asarray(lo)
    hi = jnp.asarray(hi)
    padv = jnp.asarray(pad, lo.dtype)
    use_cube = (
        env_flag("JACCPOT_CUBIC_BOUNDS", False)
        if cubic is None
        else _cubic_bounds_active(bool(cubic))
    )
    if not use_cube:
        span = jnp.maximum(hi - lo, padv)
        slack = span * padv
        return lo - slack, hi + slack
    edge = jnp.maximum(jnp.max(hi - lo), padv)
    centre = (lo + hi) * jnp.asarray(0.5, lo.dtype)
    half = edge * jnp.asarray(0.5, lo.dtype) + edge * padv
    return centre - half, centre + half


def reduce_flag_across_mesh(flag: Array, *, axis_name: str = AXIS_NAME) -> Array:
    """OR a boolean across the mesh: one device's overflow is everyone's.

    A capacity guard read per device lets one card truncate its interaction
    lists while its peers report clean -- the same shape of defect as a halo
    that silently drops its payload, where every invariant looks healthy over a
    wrong force.

    Reduce ONCE per step over a single scalar. OR the local flags together
    first; nine separate collectives buy nothing.

    **Never feed the reduced flag back into a per-device count.** The fused
    walk saturates its own pair count when it overflows, and driving that from
    the mesh flag would corrupt a healthy device's lists for a step that is
    already known bad.

    Parameters
    ----------
    flag : Array
        This device's boolean scalar.
    axis_name : str
        Mesh axis to reduce over.

    Returns
    -------
    Array
        Boolean scalar, identical on every device.
    """
    as_int = jnp.asarray(flag, jnp.int32).astype(jnp.int32)
    return jax.lax.pmax(as_int, axis_name) > 0


def fused_force_step(
    solver: Any,
    prepared: Any,
    positions: Array,
    masses: Array,
    *,
    bounds: tuple[Array, Array],
    leaf_size: int,
    max_order: int,
    theta: Optional[float] = None,
    num_valid: Optional[Array] = None,
    cross_hook: Optional[Any] = None,
    cross_near_sink: Optional[dict] = None,
    cross_record: Optional[dict] = None,  # filled by the hook; read by the caller
) -> tuple[Any, Array]:
    """One fused-lane force: refresh the static template, then evaluate.

    This is the seam ``strict_run_v2`` calls per endpoint
    (``_refresh_and_evaluate_endpoint``), lifted out of its velocity-Verlet
    scan. The two entry points either side of it are both wrong for a force
    evaluator: ``strict_run_v2`` bundles the integrator, and
    ``strict_fused_prepared_eval_fn`` is a benchmarking seam that deliberately
    omits the refresh.

    Parameters
    ----------
    solver : Any
        A ``FastMultipoleMethod`` on the large-N production profile.
    prepared : Any
        The device's ``LargeNPreparedState``; supplies the static template.
    positions : Array
        Padded positions ``(cap, 3)`` for this device.
    masses : Array
        Padded masses ``(cap,)``; dead rows carry zero.
    bounds : tuple[Array, Array]
        The GLOBAL Morton box, from :func:`global_mesh_bounds`. Passing ``None``
        here would re-infer a per-shard box and silently de-align the mesh, so
        it is required.
    leaf_size : int
        Leaf width the template was built with.
    max_order : int
        Expansion order.
    theta : Optional[float]
        Opening-angle override.
    num_valid : Optional[Array]
        Live row count of this shard.
    cross_hook : Optional[Any]
        Called between the upward and downward sweeps with the upward artifacts --
        the one point where the cross-domain exchange belongs, because the
        multipoles exist there and the downward sweep has not consumed them.
        ``None`` (the default) means the force is bit-identical to a run without it.

    Returns
    -------
    tuple[Any, Array]
        ``(prepared_refreshed, acceleration)``; the acceleration is in input row
        order, dead rows included and meaningless.

    Raises
    ------
    RuntimeError
        If the refresh rejects the state (topology or profile mismatch).
    NotImplementedError
        If the solver asks for Dehnen's error criterion
        (:func:`_refuse_error_criterion`).
    """
    from jaccpot.runtime._large_n_pipeline import evaluate_large_n_state

    _refuse_error_criterion(solver, entry="fused_force_step")
    # ``FastMultipoleMethod`` is a facade; the refresh and the evaluator both
    # live on the runtime impl it delegates to. Accept either so callers can
    # pass whichever object they already hold.
    engine = getattr(solver, "_impl", solver)
    if bounds is None:
        raise ValueError(
            "fused_force_step needs an explicit global box: inferring it per "
            "device gives every card its own Morton frame and de-aligns the mesh."
        )
    # Clear before the hook refills it: on a RE-TRACE the dict would still hold
    # the previous trace's tracers, and reading those below would leak a value
    # across jaxprs.
    if cross_near_sink is not None:
        cross_near_sink.clear()
    if cross_record is not None:
        cross_record.clear()
    refreshed = engine._refresh_large_n_same_topology(
        prepared,
        jnp.asarray(positions),
        jnp.asarray(masses),
        bounds=bounds,
        leaf_size=int(leaf_size),
        max_order=int(max_order),
        theta=theta,
        runtime_overrides_override=None,
        fused_device_mode=True,
        num_valid=num_valid,
        cross_hook=cross_hook,
        # the strict lane's per-step refresh, stated here rather than read off
        # the engine's flag (which `strict_fused_prepared_eval_fn` happened to set)
        strict_fused_lane=True,
    )
    if refreshed is None:
        raise RuntimeError(
            "fused refresh failed: topology/profile mismatch on this device"
        )
    acceleration = evaluate_large_n_state(
        engine,
        refreshed,
        target_indices=None,
        return_potential=False,
        max_acc_derivative_order=0,
    )
    acceleration = _add_cross_near_term(
        engine,
        refreshed,
        jnp.asarray(acceleration),
        cross_near_sink,
        cross_record=cross_record,
    )
    return refreshed, acceleration


def _add_cross_near_term(
    engine: Any,
    refreshed: Any,
    acceleration: Array,
    cross_near_sink: Optional[dict],
    *,
    cross_record: Optional[dict] = None,
    force_scale: Optional[Array] = None,
) -> Union[Array, tuple[Array, Array]]:
    """Add the cross-domain NEAR field the hook left in ``cross_near_sink``.

    The cross NEAR field is ADDED after the evaluation rather than interleaved. A
    far contribution arrives as a local expansion and would need a second L2L
    cascade, which is why that half goes between the sweeps; a near contribution is
    a direct sum with no cascade behind it, so one small extra kernel is cheaper than
    plumbing it through the prepared state. Gravity is linear in the sources, so
    adding is exact.

    Shared by both force routes of the lane -- :func:`fused_force_step` (the
    stacked prepared states) and the segment runner's template route
    (:mod:`jaccpot.distributed.segment`) -- so the two add the same term with the
    same arithmetic (:func:`_cross_near_lanes`: the local near field's direct
    layout by default).

    Parameters
    ----------
    engine : Any
        The runtime engine (its softening, kernel and ``G``).
    refreshed : Any
        The refreshed ``LargeNPreparedState`` of this trace: its tree and sorted
        particles.
    acceleration : Array
        ``(cap, 3)`` local force in input row order.
    cross_near_sink : Optional[dict]
        The near sink the hook filled in this trace; empty or ``None`` adds nothing.
    cross_record : Optional[dict]
        Diagnostics record; given, the layout's invariants are checked into it.
    force_scale : Optional[Array]
        ``(cap,)`` the local evaluation's eq (16b) force scale (input row order),
        under ``mac_type='dehnen_error'``: the imported leaves' share is added to
        it from the same kernel launch (its fourth lane), so the next step's
        thresholds see the other domains' near field too.

    Returns
    -------
    Union[Array, tuple[Array, Array]]
        ``acceleration`` plus the cross near term (``acceleration`` itself when the
        sink is empty); with ``force_scale``, ``(acceleration, force_scale)``, both
        with the cross term added.
    """
    if cross_near_sink:
        term = _cross_near_lanes(
            engine,
            refreshed,
            cross_near_sink,
            acceleration.dtype,
            fourth=None if force_scale is None else "force_scale",
            cross_record=cross_record,
            name="cross_near_term",
        )
        if force_scale is not None:
            term, scale_term = term
            force_scale = force_scale + jnp.asarray(scale_term, force_scale.dtype)
        acceleration = acceleration + term
    if force_scale is not None:
        return acceleration, force_scale
    return acceleration


def _cross_near_layout(cross_near_sink: dict) -> str:
    """The cross near term's layout: ``"direct"`` or ``"table"``.

    The local near field's choice (``nearfield._fast_lane._csr_near_layout``:
    ``JACCPOT_NEARFIELD_LAYOUT``, default ``direct``; the table under
    ``JACCPOT_NEARFIELD_ACCUM=wide``, which the direct kernel does not accumulate),
    so the two near terms change together. The control exchanges' tiles
    (``JACCPOT_CROSS_SYMMETRIC=0`` and the like) have no flat import: the table.

    Parameters
    ----------
    cross_near_sink : dict
        The near sink of this trace.

    Returns
    -------
    str
        ``"direct"`` or ``"table"``.
    """
    from jaccpot.nearfield._fast_lane import _csr_near_layout

    if "particles" not in cross_near_sink:
        return "table"
    # any non-None leaf ranges: the local leaves' ranges always exist here
    return _csr_near_layout(leaf_ranges=())


def _cross_near_lanes(
    engine: Any,
    refreshed: Any,
    cross_near_sink: dict,
    dtype: Any,
    *,
    fourth: Optional[str],
    cross_record: Optional[dict] = None,
    name: str,
) -> Union[Array, tuple[Array, Array]]:
    """The cross near term's lanes in input row order, on its layout.

    ``"direct"`` (:func:`_cross_near_layout`'s default):
    :func:`~jaccpot.distributed.cross.cross_near_acceleration_direct` on the
    local sorted particles and the leaves' ranges of the refreshed tree.
    ``"table"``: :func:`~jaccpot.distributed.cross.cross_near_acceleration` on
    the leaf-major pool (:func:`_cross_near_pool`).

    Parameters
    ----------
    engine : Any
        The runtime engine (its softening, kernel and ``G``).
    refreshed : Any
        The refreshed ``LargeNPreparedState`` of this trace.
    cross_near_sink : dict
        The near sink the hook filled in this trace (not empty).
    dtype : Any
        Dtype of the softening and ``G`` scalars (the local term's).
    fourth : Optional[str]
        ``None`` (the acceleration only), ``"force_scale"`` or ``"potential"``: the
        kernel's fourth lane, returned after the acceleration. Static.
    cross_record : Optional[dict]
        Diagnostics record; given, the layout's invariants are checked into it.
    name : str
        The named call (profiles).

    Returns
    -------
    Union[Array, tuple[Array, Array]]
        ``(cap, 3)`` acceleration, or with ``fourth`` ``(acceleration, lane)``.
    """
    from jaccpot._env import env_flag
    from jaccpot.distributed.cross import (
        cross_near_acceleration,
        cross_near_acceleration_direct,
    )
    from jaccpot.softening import is_per_particle_softening

    if is_per_particle_softening(getattr(engine, "softening", 0.0)):
        raise NotImplementedError(
            "Distributed fused FMM does not yet support per-particle softening "
            "(halo softening exchange is deferred to a follow-up PR)."
        )

    tree = refreshed.tree
    num_internal = int(jnp.asarray(tree.left_child).shape[0])
    lane = {} if fourth is None else {f"with_{fourth}": True}
    common = dict(
        softening_sq=jnp.asarray(engine.softening, dtype) ** 2,
        softening_kernel=getattr(engine, "softening_kernel", None),
        G=jnp.asarray(engine.G, dtype),
        # the local near field's interpret switch: this term is Pallas only,
        # so off a GPU (the CPU end-to-end test) it needs interpret mode
        interpret=env_flag("JACCPOT_NEARFIELD_PALLAS_INTERPRET", False),
        **lane,
    )
    if cross_record is not None:
        # if this permutation were the identity the remap would be a no-op
        orig = jnp.asarray(tree.particle_indices)
        cross_record["perm_nonidentity"] = jnp.sum(
            orig != jnp.arange(orig.shape[0], dtype=orig.dtype)
        )
    if _cross_near_layout(cross_near_sink) == "direct":
        # leaf row r IS leaf node (num_internal + r): its range is the tree's
        node_ranges = jnp.asarray(tree.node_ranges)
        return jax.named_call(cross_near_acceleration_direct, name=name)(
            cross_near_sink,
            jnp.asarray(refreshed.positions_sorted),
            jnp.asarray(refreshed.masses_sorted),
            node_ranges[num_internal:],
            jnp.asarray(tree.particle_indices),
            num_internal,
            # the local leaves' slot width: a static shape, not a read of the pool
            leaf_width=int(
                jnp.asarray(refreshed.nearfield_leaf_particle_indices).shape[1]
            ),
            **common,
        )
    # The table layout assumes pool row r IS leaf node (num_internal + r). That held
    # in the unit test because the test BUILT the pool that way; here the pool comes
    # from the lane and the assumption is unverified. If it is wrong the
    # contribution lands on the wrong particles, which adds noise rather than
    # signal -- exactly what a rising error looks like.
    if cross_record is not None:
        idx = jnp.asarray(refreshed.nearfield_leaf_particle_indices)
        msk = jnp.asarray(refreshed.nearfield_leaf_particle_mask)
        _nr = jnp.asarray(tree.node_ranges)
        _L = int(idx.shape[0])
        _rows = jnp.arange(_L)
        _first = jnp.where(msk[:, 0], idx[:, 0], -1)
        _want = jnp.where(
            num_internal + _rows < _nr.shape[0],
            _nr[jnp.clip(num_internal + _rows, 0, _nr.shape[0] - 1), 0],
            -1,
        )
        _has = msk.any(axis=1)
        cross_record["leaf_pool_mismatch"] = jnp.sum(_has & (_first != _want))
        cross_record["leaf_pool_rows"] = jnp.sum(_has)
    leaf_pos, leaf_mass, msk, idx_orig = _cross_near_pool(refreshed)
    return jax.named_call(cross_near_acceleration, name=name)(
        cross_near_sink,
        leaf_pos,
        leaf_mass,
        msk,
        idx_orig,
        int(refreshed.positions_sorted.shape[0]),
        num_internal,
        **common,
    )


def _cross_near_pool(refreshed: Any) -> tuple[Array, Array, Array, Array]:
    """This device's leaf-major near-field pool, as the table layout reads it.

    The local leaves' particles (the targets of the cross near pairs and the first
    ``L`` rows of the kernel's pool) and, per slot, the particle's INPUT row for
    the scatter back.

    Parameters
    ----------
    refreshed : Any
        The refreshed ``LargeNPreparedState`` of this trace.

    Returns
    -------
    tuple[Array, Array, Array, Array]
        ``(positions (L, W, 3), masses (L, W), mask (L, W), input_rows (L, W))``,
        zero on dead slots.
    """
    tree = refreshed.tree
    idx = jnp.asarray(refreshed.nearfield_leaf_particle_indices)
    msk = jnp.asarray(refreshed.nearfield_leaf_particle_mask)
    psort = jnp.asarray(refreshed.positions_sorted)
    msort = jnp.asarray(refreshed.masses_sorted)
    safe = jnp.clip(idx, 0, psort.shape[0] - 1)
    leaf_pos = jnp.where(msk[..., None], psort[safe], 0.0)
    leaf_mass = jnp.where(msk, msort[safe], 0.0)
    # `leaf_particle_indices` indexes the MORTON-SORTED array -- that is what
    # `_cross_near_lanes`'s leaf_pool_mismatch check establishes, since
    # `node_ranges` is defined in sorted order. The lane's acceleration is in the
    # caller's original order. Scattering the near term by the sorted index would
    # add it to the wrong particles: right magnitudes, wrong rows, which shows up
    # as a RISE in the error rather than as anything obviously broken.
    orig = jnp.asarray(tree.particle_indices)
    idx_orig = jnp.where(msk, orig[jnp.clip(idx, 0, orig.shape[0] - 1)], 0)
    return leaf_pos, leaf_mass, msk, idx_orig


def _add_cross_near_potential(
    engine: Any,
    refreshed: Any,
    potential: Array,
    cross_near_sink: Optional[dict],
) -> Array:
    """Add the cross-domain NEAR field's potential the hook left in ``cross_near_sink``.

    The potential twin of :func:`_add_cross_near_term`, for the mesh potential's
    program (:func:`~jaccpot.distributed.template_force.mesh_potential_shard`): the
    same layout, pairs and kernel launch (:func:`_cross_near_lanes`), with the
    leaf-pair kernel's fourth lane in its default meaning, ``-G m psi`` over the
    imported leaves (``with_potential``); its acceleration lanes are not read. No
    force program calls it.

    Parameters
    ----------
    engine : Any
        The runtime engine (its softening, kernel and ``G``).
    refreshed : Any
        The refreshed ``LargeNPreparedState`` of this trace.
    potential : Array
        ``(cap,)`` local potential in input row order.
    cross_near_sink : Optional[dict]
        The near sink the hook filled in this trace; empty or ``None`` adds nothing.

    Returns
    -------
    Array
        ``potential`` plus the cross near term, in ``potential``'s dtype.
    """
    if not cross_near_sink:
        return potential
    _, term = _cross_near_lanes(
        engine,
        refreshed,
        cross_near_sink,
        potential.dtype,
        fourth="potential",
        name="cross_near_potential",
    )
    return potential + jnp.asarray(term, potential.dtype)


def stack_prepared_states(states: "list[Any]") -> Any:
    """Stack per-device prepared states into one pytree with a leading device axis.

    Each device needs its OWN prepared state -- its own tree, multipoles and
    interaction lists -- so beyond a single device the state cannot ride as a
    closure constant. It becomes a ``shard_map`` input, which requires every leaf
    to share a shape across devices.

    Measured at N = 2x10^5 on two Morton domains: the states already stack, with
    an identical treedef, 55 leaves each and no shape disagreement, because the
    interaction-list capacities are fixed by configuration rather than measured
    per shard. What *does* differ per shard is the level-shape plan (widths 3205
    and 3460, depths 44 and 50 on those two domains), which is why
    :func:`~jaccpot.runtime.capacity_plan.merge_plans` exists and why it is not
    optional.

    Parameters
    ----------
    states : list[Any]
        One prepared state per device, in mesh order.

    Returns
    -------
    Any
        The same pytree with every leaf gaining a leading axis of ``len(states)``.

    Raises
    ------
    ValueError
        If ``states`` is empty, the structures differ, or any leaf's shape or
        dtype disagrees -- naming the offending leaf, because "cannot stack" with
        55 anonymous leaves is not an actionable message.
    """
    flats, reference = _check_stackable(states)
    stacked = [
        jnp.stack([jnp.asarray(f[i]) for f in flats]) for i in range(len(flats[0]))
    ]
    return jax.tree_util.tree_unflatten(reference, stacked)


def assemble_prepared_states(
    states: "list[Any]", mesh: Any, *, axis_name: str = AXIS_NAME
) -> Any:
    """Per-device prepared states as ONE pytree of mesh-sharded arrays.

    The same result as :func:`stack_prepared_states` followed by a ``device_put``
    with ``P(axis_name)``, but built from per-device pieces with
    ``jax.make_array_from_single_device_arrays``: no device ever holds the other
    devices' states, and nothing is re-sharded on each call (an unsharded stacked
    state lives on the default device and the jitted ``shard_map`` would split it
    every time). The same construction works when each process only holds its own
    devices' states, which is the one-process-per-GPU form.

    Parameters
    ----------
    states : list[Any]
        One prepared state per mesh device, in mesh order.
    mesh : Any
        The 1-D ``jax.sharding.Mesh`` the evaluator runs on.
    axis_name : str
        The mesh axis.

    Returns
    -------
    Any
        The pytree with every leaf a ``(ndev, ...)`` array sharded over the mesh.

    Raises
    ------
    ValueError
        If ``states`` does not hold one state per mesh device, or the states
        cannot be stacked (see :func:`stack_prepared_states`).
    """
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    devices = list(np.asarray(mesh.devices).reshape(-1))
    if len(states) != len(devices):
        raise ValueError(
            f"assemble_prepared_states got {len(states)} states for a mesh of "
            f"{len(devices)} devices"
        )
    flats, reference = _check_stackable(states)
    sharding = NamedSharding(mesh, P(axis_name))
    leaves = []
    for i in range(len(flats[0])):
        parts = [
            jax.device_put(jnp.asarray(flats[d][i])[None], devices[d])
            for d in range(len(devices))
        ]
        shape = (len(devices),) + tuple(parts[0].shape[1:])
        leaves.append(jax.make_array_from_single_device_arrays(shape, sharding, parts))
    return jax.tree_util.tree_unflatten(reference, leaves)


def _check_stackable(states: "list[Any]") -> tuple:
    """Flatten per-device states and check they stack; see :func:`stack_prepared_states`.

    Parameters
    ----------
    states : list[Any]
        One prepared state per device.

    Returns
    -------
    tuple
        ``(flats, treedef)``: the flattened leaves per device and the shared treedef.

    Raises
    ------
    ValueError
        If ``states`` is empty, the structures differ, or a leaf's shape disagrees.
    """
    if not states:
        raise ValueError("stack_prepared_states needs at least one state")
    flats, treedefs = zip(*(jax.tree_util.tree_flatten(s) for s in states))
    reference = treedefs[0]
    for device, treedef in enumerate(treedefs[1:], start=1):
        if treedef != reference:
            raise ValueError(
                f"prepared state {device} has a different pytree structure from "
                "device 0; every device must be prepared with the same "
                "configuration (leaf_capacity, order, caps)."
            )
    paths = [
        jax.tree_util.keystr(path)
        for path, _ in jax.tree_util.tree_flatten_with_path(states[0])[0]
    ]
    for device, flat in enumerate(flats[1:], start=1):
        for index, (a, b) in enumerate(zip(flats[0], flat)):
            shape_a = getattr(a, "shape", ())
            shape_b = getattr(b, "shape", ())
            if shape_a != shape_b:
                name = paths[index] if index < len(paths) else f"leaf #{index}"
                raise ValueError(
                    f"prepared states disagree on {name}: device 0 has "
                    f"{shape_a}, device {device} has {shape_b}. Every static "
                    "shape must cover the worst device -- size it from the "
                    "capacity plan rather than from each shard's own measurement."
                )
    return flats, reference


def make_fused_force_evaluator(
    solver: Any,
    prepared_stacked: Any,
    *,
    mesh: Any,
    plan: Any,
    leaf_size: int,
    max_order: int,
    theta: Optional[float] = None,
    axis_name: str = AXIS_NAME,
    cross_hook: Optional[Any] = None,
    cross_near_sink: Optional[dict] = None,
    cross_record: Optional[dict] = None,
    cross_record_keys: tuple = (),
    cross_needs: bool = False,
) -> Callable[[Array, Array, Array], tuple]:
    """A jitted ``shard_map`` force: the fused lane per device, one program.

    The capacity plan is installed around the BUILD, not around the call: the
    static shapes are read at trace time. Its fingerprint belongs in whatever
    caches the returned callable, since a ContextVar does not retrace by itself.

    Parameters
    ----------
    solver : Any
        The fused-lane solver (or its runtime impl).
    prepared_stacked : Any
        Per-device prepared states from :func:`stack_prepared_states`.
    mesh : Any
        A 1-D device mesh whose axis is ``axis_name``.
    plan : Any
        The merged :class:`~jaccpot.runtime.capacity_plan.FusedCapacityPlan`.
    leaf_size : int
        Leaf width the templates were built with.
    max_order : int
        Expansion order.
    theta : Optional[float]
        Opening-angle override.
    axis_name : str
        Mesh axis name.
    cross_hook : Optional[Any]
        The cross-domain hook (:func:`~jaccpot.distributed.cross.make_cross_hook`);
        ``None``: each device's own shard only.
    cross_near_sink : Optional[dict]
        The hook's near sink; its term is added after the evaluation.
    cross_record : Optional[dict]
        The hook's diagnostics record.
    cross_record_keys : tuple
        Record entries to return, per device, as a third output.
    cross_needs : bool
        Also return what every cross capacity needed
        (:func:`~jaccpot.distributed.cross.cross_needs`), reduced over the mesh with
        ``pmax``: the input of :meth:`CrossCapacities.replanned
        <jaccpot.distributed.cross.CrossCapacities.replanned>`. Without a hook it is
        all zeros.

    Returns
    -------
    Callable
        ``(positions, masses, num_valid) -> (acceleration, overflow)``. Positions
        are ``(ndev * cap, 3)`` and masses ``(ndev * cap,)`` -- FLAT, see the
        module docstring on why not ``(ndev, cap, ...)``; ``num_valid`` is
        ``(ndev,)``. The acceleration comes back flat too, dead rows included and
        meaningless. ``overflow`` is one replicated boolean: a capacity that
        saturated on ANY device. With ``cross_needs`` the replicated
        ``int32[len(CROSS_NEEDS_FIELDS)]`` follows it, and with
        ``cross_record_keys`` the per-device diagnostics come last.

    Raises
    ------
    NotImplementedError
        If the solver asks for Dehnen's error criterion
        (:func:`_refuse_error_criterion`).
    """
    from jax.sharding import PartitionSpec as P

    from jaccpot.runtime.capacity_plan import fused_capacity_plan_overrides

    _refuse_error_criterion(solver, entry="make_fused_force_evaluator")
    _warn_if_slow_ragged_exchange(mesh)

    def body(prepared: Any, positions: Array, masses: Array, num_valid: Array) -> tuple:
        # shard_map keeps the mapped axis at size 1; strip it so the rest of the
        # body sees exactly what the single-device lane sees.
        prepared_local = jax.tree_util.tree_map(lambda leaf: leaf[0], prepared)
        # A count above the shard's capacity cannot be real particles; clamp so a
        # bad count cannot index past the arrays, and report it as an overflow.
        cap_rows = int(positions.shape[0])
        count_over_cap = num_valid[0] > cap_rows
        live = jnp.minimum(num_valid[0], cap_rows)
        bounds = global_mesh_bounds(positions, num_valid=live, axis_name=axis_name)
        refreshed, acceleration = fused_force_step(
            solver,
            prepared_local,
            positions,
            masses,
            cross_hook=cross_hook,
            cross_near_sink=cross_near_sink,
            cross_record=cross_record,
            bounds=bounds,
            leaf_size=int(leaf_size),
            max_order=int(max_order),
            theta=theta,
            num_valid=live,
        )
        local = _local_overflow(refreshed, getattr(solver, "_impl", solver))
        local = _fold_cross_flags(
            local | count_over_cap, cross_hook, cross_near_sink, cross_record
        )
        flag = reduce_flag_across_mesh(local, axis_name=axis_name)
        outputs: tuple = (acceleration, flag)
        if cross_needs:
            outputs = outputs + (_mesh_cross_needs(cross_hook, axis_name),)
        if not cross_record_keys:
            return outputs
        # The record holds TRACERS under jit, so a count can only be read by
        # leaving the mapped region as an OUTPUT. The key ORDER is fixed by the
        # caller so `out_specs` stays static.
        diag = tuple(
            # float64, not int: counts up to 2^53 are exact in it, and a
            # diagnostic that is a DISTANCE would be truncated to 0 by an int
            # cast -- which would make a real effect look like a no-op.
            # a key this hook mode does not record reads as NaN, not as a KeyError:
            # the symmetric exchange has no CSR, receiver walk or MAC re-check
            jnp.asarray(cross_record.get(k, jnp.nan)).reshape(1).astype(jnp.float64)
            for k in cross_record_keys
        )
        return outputs + (diag,)

    out_specs = (P(axis_name), P())
    if cross_needs:
        out_specs = out_specs + (P(),)
    if cross_record_keys:
        out_specs = out_specs + (tuple(P(axis_name) for _ in cross_record_keys),)
    with fused_capacity_plan_overrides(plan):
        mapped = jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P(axis_name), P(axis_name), P(axis_name), P(axis_name)),
            out_specs=out_specs,
            check_vma=False,
        )
        compiled = jax.jit(mapped)

    def force(positions: Array, masses: Array, num_valid: Array) -> tuple:
        with fused_capacity_plan_overrides(plan):
            return compiled(prepared_stacked, positions, masses, num_valid)

    return force


def _mesh_cross_needs(cross_hook: Any, axis_name: str) -> Array:
    """The hook's needs vector of this trace, reduced over the mesh.

    Parameters
    ----------
    cross_hook : Any
        The hook, or ``None`` (one device's own shard: nothing was needed).
    axis_name : str
        Mesh axis.

    Returns
    -------
    Array
        ``int32[len(CROSS_NEEDS_FIELDS)]``, identical on every device: each capacity's
        largest need over the devices, and each bit OR-ed.
    """
    from jaccpot.distributed.cross import CROSS_NEEDS_FIELDS, cross_needs

    if cross_hook is None:
        return jnp.zeros((len(CROSS_NEEDS_FIELDS),), jnp.int32)
    return jax.lax.pmax(cross_needs(cross_hook), axis_name)


def _fold_cross_flags(
    local: Array,
    cross_hook: Any,
    cross_near_sink: Optional[dict],
    cross_record: Optional[dict],
) -> Array:
    """OR every cross-domain overflow flag of this trace into the local flag.

    The cross buffers saturate independently of the local lane's, and their flags
    are tracers the caller cannot read host-side, so folding them in here is the
    only way they reach the caller. ``cross_hook.flag_sink`` is the hook's
    ALWAYS-ON channel and does not depend on a diagnostics record, which the
    production and timing paths do not pass; the near sink and the record are
    read as well, for hooks that predate the sink.

    Parameters
    ----------
    local : Array
        This device's flag so far.
    cross_hook : Any
        The hook, or ``None``.
    cross_near_sink : Optional[dict]
        The near-half sink, or ``None``.
    cross_record : Optional[dict]
        The diagnostics record, or ``None``.

    Returns
    -------
    Array
        Boolean scalar, ``True`` when anything saturated.
    """
    flag = jnp.asarray(local, jnp.bool_)
    sink = getattr(cross_hook, "flag_sink", None)
    if sink:
        for value in sink.values():
            flag = flag | jnp.asarray(value, jnp.bool_).any()
    if cross_near_sink and "overflow" in cross_near_sink:
        flag = flag | jnp.asarray(cross_near_sink["overflow"], jnp.bool_).any()
    if cross_record and "overflow" in cross_record:
        flag = flag | jnp.asarray(cross_record["overflow"], jnp.bool_).any()
    return flag


def _local_overflow(refreshed: Any, engine: Any = None) -> Array:
    """This device's saturation flag for the local (single-device) half of the force.

    Delegates to :func:`jaccpot.runtime.capacity_guard.fused_state_capacity_ok`, the
    same guard ``strict_run_v2`` uses. This function used to read
    ``leaf_capacity_overflow`` / ``walk_overflow`` / ``capacity_overflow``, none of
    which ``LargeNPreparedState`` has, so the flag was the constant ``False`` and a
    saturated walk or leaf partition on a mesh device went unreported.

    Parameters
    ----------
    refreshed : Any
        The refreshed prepared state.
    engine : Any
        The runtime engine whose recorded traced caps refine the check; ``None``
        uses the structural checks only.

    Returns
    -------
    Array
        Boolean scalar for this device, ``True`` when something saturated.
    """
    from jaccpot.nearfield._fast_lane import _nearfield_csr_lane_active
    from jaccpot.runtime.capacity_guard import (
        fused_state_capacity_ok,
        last_refresh_capacity_ok,
    )

    ok = fused_state_capacity_ok(
        refreshed,
        traced_caps=getattr(engine, "_strict_fused_traced_caps", None),
        # without an engine the solver's use_pallas is unknown: keep the switch's
        # verdict, as before
        rectangle_guard_active=not _nearfield_csr_lane_active(
            True if engine is None else bool(getattr(engine, "use_pallas", False))
        ),
    )
    # the RETURNED state carries the cached far-pair placeholder in the fresh-rebuild
    # mode, so the verdict on the lists this refresh built comes from the engine
    if engine is not None:
        ok = ok & last_refresh_capacity_ok(engine)
    # a tree wider or deeper than the installed plan's level loops loses nodes from
    # both cascades with no other trace (capacity_plan.plan_level_overflow)
    tree = getattr(refreshed, "tree", None)
    if tree is not None and getattr(tree, "level_offsets", None) is not None:
        from jaccpot.runtime.capacity_plan import plan_level_overflow

        ok = ok & jnp.logical_not(plan_level_overflow(tree))
    return jnp.logical_not(ok)
