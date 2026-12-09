"""The production runner's gradient mode (S9 session 2).

:meth:`ProductionRunner.gradient_plan <jaccpot.production.ProductionRunner.gradient_plan>`
differentiates a multi-segment production rollout in two passes:

1. **The forward pre-pass** is :meth:`ProductionRunner.run
   <jaccpot.production.ProductionRunner.run>` itself -- its segments, its segment
   retries and re-plans, its callbacks and restart files -- with a recorder that
   keeps, per segment, what the segment's scan ran with: the plan (leaf capacity,
   walk caps, level registry, depth bound), the provider (its shape template), and
   how its start acceleration and first f_b were made (``strict_run_v2``'s
   ``_strict_particle_last_start``: carried over from the previous segment, or
   evaluated again after a re-plan, from which seed). Each segment's provider gets
   the gradient plan's statics frozen (:meth:`FusedForceProvider.with_grad_plan
   <jaccpot.FusedForceProvider.with_grad_plan>`) on a rebuild at the segment's start
   under that segment's plan. The result is a :class:`GradientPlan`: one
   :class:`GradSegment` per segment.
2. **The gradient run** (:meth:`GradientPlan.rollout`) is a chain of
   :func:`~jaccpot.runtime.grad_rollout.differentiable_rollout` calls over each
   segment's ``differentiable_step``. Between segments only STATICS change -- the
   provider, and the engine's trace-time plan, installed while that segment traces
   -- so the chain is one pure function of ``(positions, velocities, masses, dt,
   force_params, external_params)``, and :meth:`GradientPlan.value_and_grad`
   differentiates it in ONE jitted program.

THE BOUNDARIES are the runner's, so the gradient run's forward is the runner's
trajectory bit for bit (``tests/integration/strict/test_runner_gradient_mode.py``):

* ``"carried"`` (no retry): the previous segment's total acceleration and aux
  (``carry_total_acceleration``; the rollout's ``acceleration=`` / ``aux=``);
* ``"start"`` (a fresh run's first segment, or a retry whose start overflowed): the
  start force at the start positions from the recorded seed, its f_b feeding the
  first step;
* ``"seed_kept"`` (a retry of a segment with a handle, no field; the caps-only
  re-prepare): the start force from the re-prepare's seed, and the SAME seed for
  the first step's thresholds (the runner discards the start force's f_b);
* ``"self"`` (a retry with a field): the previous segment's last SELF-gravity -- the
  chain carries it out of that segment in the aux -- plus the field at the start
  state, and the re-prepare's seed for the first step.
* ``"eager_self"`` (``JACCPOT_STRICT_CAPS_ONLY_PREPARE=0``: a full re-prepare's
  evaluation) is chained as ``"seed_kept"`` and not gated bitwise.

The chain evaluates every start force itself (by default under ``jax.checkpoint``,
outside the rollouts' hand-written reverse) and adds the field as the runner does, EAGERLY: behind an
``optimization_barrier``, so XLA cannot contract the field's last multiply into the
add (an FMA). That makes a one-multiply field (the tests' harmonic pull) bitwise at
a ``"self"`` boundary. A field with more arithmetic is not always bitwise there or
at step 0: XLA contracts multiply-adds INSIDE the field in a program and not op by
op, so the runner's eager field and any jitted one differ by an ulp (the NFW halo,
CPU float64, N = 512: 264 of 1536 components at step 0; after 4-6 steps 9-26 of
3072 state elements, 5.6e-17). Inside the scans the field is jitted on both sides.

THE START FORCE (``rollout(start_force=...)``). ``"outside"`` (the default) is the
above: a seeded segment's start force -- ``"start"``, ``"seed_kept"``,
``"eager_self"`` -- runs under ``jax.checkpoint`` BESIDE the rollout, its field
added eagerly, and the rollout gets it as ``acceleration=``. Its forward and its
recompute then sit in one computation, which shares their operand-free fills (the
zero tables, the walk's iotas) from the forward to the end of the reverse pass:
S9 session 2's mechanism, which ``differentiable_rollout`` avoids for its OWN start
force by running that force's reverse as unit 0 of its one reverse loop.
``"adjoint"`` (opt-in, S10 follow-ups) hands those segments' start force to the
rollout (``acceleration=None``, the seed as the start force's aux; a
``"seed_kept"`` segment's first step gets the seed again through ``start_aux``),
so it takes that lever: W at the S9 2e6 Plummer calibration 883 -> ~406 B/p
(``docs/production_2026-10.md``, "S10 follow-ups"). The cost: the start total's
field is then added INSIDE the program (jitted), so with a field of more than one
multiply step 0 is no longer guaranteed bitwise to the runner (an ulp; the NFW
note above); the gradient is the same function's. ``"carried"`` and ``"self"``
segments are the same in both modes.

A failed verdict inside the gradient run -- the pre-pass's caps did not hold, e.g.
for inputs moved away from the pre-pass's -- is refused
(:class:`~jaccpot.runtime.grad_rollout.RolloutVerdictError`), never returned.

RESTARTS. A plan made with ``restart_from`` (a restart file or a
:class:`~jaccpot.production.RunResult`) starts from that state, and its first
segment from the restored handle's total acceleration, self-gravity and f_b. Those
are data, not functions of the restart state, so the start acceleration's VALUE is
the file's (the forward stays the runner's) while its TANGENT is the force
recomputed at the restart positions (:func:`_keep_value`; one more force in the
program, checkpointed). The gradient with respect to the restart state is
therefore the physical one -- what the uninterrupted run's reverse pass carries
across that edge. Measured (CPU, N = 512, float64, a restart after the first of two
2-step segments, pulled back through the first segment): with the geometric MAC
1.8e-16 of the largest component (round-off: the reverse sums are grouped
otherwise); under ``dehnen_error`` 3.2e-8 (positions), 6.1e-8 (masses), 1.8e-10
(velocities), because the recompute's thresholds come from the f_b the restart
carries -- the force's own output at that state -- not from the step before's,
which no restart file holds: at the restart positions the two pick other pairs
(the near list, and 2944 against 2946 far pairs), so the edge's force is
linearised on neighbouring lists (an FMM-accuracy difference, not round-off).

THE ENGINE'S TRACE-TIME STATE. The traced rebuild reads the walk caps, the leaf
capacity, the depth bound and the level registry when it TRACES. The chain installs
each segment's plan before that segment's trace and leaves the engine as it found
it (:func:`jaccpot.production._trace_state_kept`). Reverse rules are traced after the
forward, with the LAST segment's plan installed (:meth:`GradientPlan.value_and_grad`):
the plans only grow over a run, and no reverse kernel reads the walk caps.

Single card only (``mesh=None``). The module imports jax at import time; the
runner imports it lazily.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
from dataclasses import dataclass
from typing import Any, NamedTuple, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from beartype.typing import Callable

from jaccpot.runtime.external_time import field_time
from jaccpot.runtime.fused_topology import NEEDS_FIELDS
from jaccpot.runtime.grad_rollout import (
    RolloutResult,
    check_rollout,
    differentiable_rollout,
)

__all__ = [
    "GRADIENT_INPUTS",
    "START_FORCE_MODES",
    "START_KINDS",
    "ForwardResult",
    "GradSegment",
    "GradientPlan",
    "GradientResult",
    "LinearMap",
]

#: what :meth:`GradientPlan.value_and_grad` can differentiate, by name
GRADIENT_INPUTS = (
    "positions",
    "velocities",
    "masses",
    "dt",
    "force_params",
    "external_params",
)

#: how a segment's start acceleration and first f_b are made (module docstring)
START_KINDS = ("start", "carried", "seed_kept", "self", "eager_self")

#: where :meth:`GradientPlan.rollout` evaluates the start force of a segment that
#: starts from a seed (module docstring, "THE START FORCE")
START_FORCE_MODES = ("outside", "adjoint")

#: the start kinds whose start force ``start_force="adjoint"`` moves into the rollout
_SEEDED_KINDS = ("start", "seed_kept", "eager_self")


# --------------------------------------------------------------------------
# The plan a segment traced with.
# --------------------------------------------------------------------------


def _plan_snapshot(engine: Any) -> dict:
    """The engine's trace-time plan now, as objects (not JSON).

    What :func:`jaccpot.production._plan_record` records for a restart file, kept
    exactly: the leaf capacity, a copy of the validated walk caps, the level
    registry and the depth bound.

    Parameters
    ----------
    engine : Any
        The runtime engine.

    Returns
    -------
    dict
        ``leaf_capacity``, ``walk_caps``, ``level_widths``, ``level_counts``,
        ``upward_num_levels``.
    """
    from jaccpot.runtime import _level_shapes

    caps = getattr(engine, "_strict_fused_validated_caps", None)
    return {
        "leaf_capacity": getattr(engine, "_tree_leaf_capacity", None),
        "walk_caps": None if caps is None else copy.deepcopy(dict(caps)),
        "level_widths": dict(_level_shapes._WIDTHS),
        "level_counts": dict(_level_shapes._LEVELS),
        "upward_num_levels": getattr(engine, "_cells_upward_num_levels", None),
    }


def _install_plan(engine: Any, plan: dict) -> None:
    """Make ``plan`` (:func:`_plan_snapshot`) the engine's trace-time plan.

    The level registry's entries for the plan's shapes are set to the plan's
    values; entries of other shapes stay (no rebuild of this plan reads them).

    Parameters
    ----------
    engine : Any
        The runtime engine.
    plan : dict
        A snapshot.
    """
    from jaccpot.runtime import _level_shapes

    if plan["leaf_capacity"] is not None:
        engine._tree_leaf_capacity = int(plan["leaf_capacity"])
    if plan["walk_caps"] is not None:
        engine._strict_fused_validated_caps = copy.deepcopy(plan["walk_caps"])
    _level_shapes._WIDTHS.update(plan["level_widths"])
    _level_shapes._LEVELS.update(plan["level_counts"])
    if plan["upward_num_levels"] is not None:
        engine._cells_upward_num_levels = int(plan["upward_num_levels"])


def _host(array: Any) -> Optional[np.ndarray]:
    """A host copy of a device array (``None`` stays ``None``).

    Parameters
    ----------
    array : Any
        A device array or ``None``.

    Returns
    -------
    Optional[np.ndarray]
        The copy.
    """
    return None if array is None else np.array(jax.device_get(array))


# --------------------------------------------------------------------------
# The plan's parts.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class GradSegment:
    """One segment of a :class:`GradientPlan`: what its scan ran with.

    Attributes
    ----------
    step : int
        The step the segment starts at (counted from the run's ``t0``).
    steps : int
        Its length.
    kind : str
        How its start acceleration and first f_b were made, one of
        :data:`START_KINDS` (module docstring).
    seed : Optional[np.ndarray]
        ``[N]`` f_b (input order, host) the segment's start force or first step
        used, for every kind but ``"carried"``; ``None`` without
        ``mac_type='dehnen_error'``.
    retries : int
        The segment retries the pre-pass needed for it (``0``: its plan is the
        previous segment's).
    provider : Any
        The :class:`~jaccpot.FusedForceProvider` its scan used, with the gradient
        plan's statics frozen.
    plan : dict
        The engine's trace-time plan its scan traced with (:func:`_plan_snapshot`).
    """

    step: int
    steps: int
    kind: str
    seed: Optional[np.ndarray]
    retries: int
    provider: Any
    plan: dict


class GradientResult(NamedTuple):
    """What :meth:`GradientPlan.value_and_grad` returns.

    Attributes
    ----------
    value : Any
        The loss.
    grads : dict
        Its gradient with respect to each input named in ``wrt``, by name
        (:data:`GRADIENT_INPUTS`); a pytree input (``force_params``,
        ``external_params``) gets a gradient of its structure.
    result : RolloutResult
        The gradient run's final state; ``aux`` is ``(f_b, bits, needs)`` with the
        bits OR-ed and the needs max-ed over every segment.
    plan : Any
        The :class:`GradientPlan` it ran (reuse it: its programs are compiled).
    """

    value: Any
    grads: dict
    result: RolloutResult
    plan: Any


# --------------------------------------------------------------------------
# The chain's pieces.
# --------------------------------------------------------------------------


@jax.custom_vjp
def _keep_value(value: Any, recomputed: Any) -> Any:
    """``value``, differentiated as if it were ``recomputed``.

    A restart's start acceleration: the file's VALUE (so the forward is the
    runner's), with the TANGENT of the force recomputed at the restart positions
    (so the gradient reaches the restart state through it). ``value`` gets no
    cotangent.

    Parameters
    ----------
    value : Any
        What the forward returns.
    recomputed : Any
        Same shape and dtype; what the reverse pass differentiates.

    Returns
    -------
    Any
        ``value``.
    """
    del recomputed
    return value


def _keep_value_fwd(value: Any, recomputed: Any) -> tuple:
    """Forward of :func:`_keep_value`.

    Parameters
    ----------
    value : Any
        Returned.
    recomputed : Any
        Unused.

    Returns
    -------
    tuple
        ``(value, None)``.
    """
    del recomputed
    return value, None


def _keep_value_bwd(residual: Any, cotangent: Any) -> tuple:
    """Reverse of :func:`_keep_value`: the cotangent goes to ``recomputed``.

    Parameters
    ----------
    residual : Any
        ``None``: nothing is saved.
    cotangent : Any
        The output's cotangent.

    Returns
    -------
    tuple
        ``(None, cotangent)``: a SYMBOLIC zero for ``value``, so a value read
        from a rollout's aux (a carried self-gravity) gives that rollout's aux no
        cotangent and its guard (``grad_rollout._refuse_aux_cotangent``) stays
        quiet; zeros as an array would read as a gradient through the aux.
    """
    del residual
    return None, cotangent


_keep_value.defvjp(_keep_value_fwd, _keep_value_bwd)


def _carrying_self(step_fn: Callable[..., tuple]) -> Callable[..., tuple]:
    """``step_fn`` with its acceleration and its input aux also carried in the aux.

    For the segment BEFORE a ``"self"`` boundary: the runner's retry there starts
    from the handle's self-gravity, the last step's, which the rollout's result
    (the total acceleration) does not hold. The aux becomes ``(aux, acc,
    aux_in)``; the values are ``step_fn``'s. The rollout does not differentiate
    its aux under ``"step"`` / ``"nested"`` (``grad_rollout._adjoint_rollout``),
    so there the carried acceleration is a VALUE only: its tangent is the force
    recomputed from the last step's inputs, the end positions and ``aux_in``
    (:meth:`GradientPlan.rollout`).

    Parameters
    ----------
    step_fn : Callable[..., tuple]
        A provider's ``differentiable_step``.

    Returns
    -------
    Callable[..., tuple]
        ``step(x, m, params, (aux, acc_prev, aux_prev)) -> (acc, (aux_out, acc,
        aux))``.
    """

    def step(x: Any, m: Any, params: Any, aux: Any) -> tuple:
        acc, inner = step_fn(x, m, params, aux[0])
        return acc, (inner, acc, aux[0])

    return step


def _seed_for_first_step(aux_in: Any, aux_out: Any, *, wrapped: bool) -> Any:
    """A ``"seed_kept"`` segment's first-step aux under ``start_force="adjoint"``.

    The runner's caps-only retry discards its start force's f_b and starts the
    first step from the re-prepare's seed again, with the start force's verdict:
    ``differentiable_rollout(start_aux=...)``.

    Parameters
    ----------
    aux_in : Any
        The start force's input aux: ``(seed, bits, needs)``, or with ``wrapped``
        :func:`_carrying_self`'s ``((seed, bits, needs), acc, aux)``.
    aux_out : Any
        The aux the start force returned, in the same structure.
    wrapped : bool
        The step is :func:`_carrying_self`'s.

    Returns
    -------
    Any
        ``aux_out`` with its f_b replaced by the seed.
    """
    if wrapped:
        return ((aux_in[0][0], *aux_out[0][1:]), *aux_out[1:])
    return (aux_in[0], *aux_out[1:])


def _start_aux_kw(start_aux: Optional[Callable[[Any, Any], Any]]) -> dict[str, Any]:
    """``differentiable_rollout``'s ``start_aux`` keyword, only when it is given.

    Parameters
    ----------
    start_aux : Optional[Callable[[Any, Any], Any]]
        The first step's aux map, or ``None`` (the program without the argument).

    Returns
    -------
    dict[str, Any]
        ``{}`` or ``{"start_aux": start_aux}``.
    """
    return {} if start_aux is None else {"start_aux": start_aux}


def _under_plan(
    engine: Any, plan: dict, step_fn: Callable[..., tuple], in_chain: list
) -> Callable[..., tuple]:
    """``step_fn`` that traces under its segment's ``plan`` wherever it is traced.

    The chain traces each segment's forward with that segment's plan installed
    (:meth:`GradientPlan.rollout`). The rollout's reverse under ``"step"`` /
    ``"nested"`` is hand-written (``grad_rollout._adjoint_rollout``, a
    ``custom_vjp``) and traces the step AGAIN when the reverse pass is built: after
    the chain's loop, when the last segment's plan -- or, past the loop's
    ``_trace_state_kept``, the caller's -- is the engine's. A rebuild traced there
    takes another plan's caps and the step's frozen grad-plan statics refuse it.
    Outside the loop (``in_chain[0]`` false) the step therefore installs its plan
    for the call and leaves the engine as it found it; inside, it traces exactly
    as before.

    Parameters
    ----------
    engine : Any
        The runtime engine.
    plan : dict
        The segment's plan (:func:`_plan_snapshot`).
    step_fn : Callable[..., tuple]
        The segment's step.
    in_chain : list
        One flag: ``True`` while the chain's forward loop traces.

    Returns
    -------
    Callable[..., tuple]
        ``step_fn`` with the same signature.
    """

    def step(x: Any, m: Any, params: Any, aux: Any) -> tuple:
        if in_chain[0]:
            return step_fn(x, m, params, aux)
        from jaccpot.production import _trace_state_kept

        with _trace_state_kept(engine):
            _install_plan(engine, plan)
            return step_fn(x, m, params, aux)

    return step


def _field_at(
    field: Optional[Callable[..., Any]],
    args: Any,
    x: Any,
    v: Any,
    t: Any = None,
    timed: bool = False,
) -> Optional[Any]:
    """The external field at ``(x, v)``, as ``strict_run_v2``'s start total adds it.

    Parameters
    ----------
    field : Optional[Callable[..., Any]]
        ``field(rows)``, ``field(rows, args)``, or with ``timed``
        ``field(rows, args, t)``.
    args : Any
        Its parameters, or ``None``.
    x : Any
        ``[N, 3]``.
    v : Any
        ``[N, 3]``.
    t : Any
        The time (``timed`` only).
    timed : bool
        The time-dependent form (:mod:`jaccpot.runtime.external_time`).

    Returns
    -------
    Optional[Any]
        ``[N, 3]`` in ``x``'s dtype, or ``None``.
    """
    from jaccpot.runtime.external_time import call_field

    if field is None:
        return None
    rows = jnp.stack([x, v], axis=1)
    out = call_field(field, rows, args, t, timed)
    return jnp.asarray(out, dtype=x.dtype)


# --------------------------------------------------------------------------
# The plan.
# --------------------------------------------------------------------------


@dataclass
class GradientPlan:
    """A production rollout's settled segments, and its gradient run.

    Made by :meth:`ProductionRunner.gradient_plan
    <jaccpot.production.ProductionRunner.gradient_plan>` (the forward pre-pass);
    module docstring for the design.

    Attributes
    ----------
    engine : Any
        The runtime engine.
    segments : tuple
        One :class:`GradSegment` per segment of the pre-pass, in order.
    start : dict
        The pre-pass's inputs, host copies: ``positions``, ``velocities``,
        ``masses``.
    params : dict
        ``dt``, ``force_params``, ``external_params`` as the runner passed them to
        its segments (arrays with ``SegmentConfig.traced_params``).
    boundary : Optional[dict]
        For a plan from ``restart_from``: the restored handle's ``acceleration``
        (total), ``self_acceleration`` and ``force_scale`` (host); ``None`` for a
        fresh run.
    external_fn : Optional[Callable[..., Any]]
        The runner's external field.
    forward : Any
        The pre-pass's :class:`~jaccpot.production.RunResult`.
    drift_order : str
        The runner's ``GalaxySettings.drift_order``: the rollout drifts as the
        pre-pass did (``"summed"``, the default since A3, or ``"legacy"``).
    clock : Optional[tuple]
        A time-dependent field (the runner's ``external_time_dependent``): the
        run's time anchor ``(t_anchor, step_anchor)``; segment ``k`` rolls out
        with ``external_time=(t_anchor, step_k - step_anchor)``, the times its
        pre-pass scan used. ``None``: a steady field (or none).
    """

    engine: Any
    segments: tuple
    start: dict
    params: dict
    boundary: Optional[dict]
    external_fn: Optional[Callable[..., Any]]
    forward: Any
    drift_order: str = "summed"
    clock: Optional[tuple] = None
    _programs: dict = dataclasses.field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        """Apply the opt-in persistent compilation cache.

        ``JACCPOT_COMPILATION_CACHE_DIR`` (:mod:`jaccpot.runtime.compile_cache`):
        the plan's programs compile for minutes; a no-op when unset or applied.
        """
        from jaccpot.runtime.compile_cache import maybe_enable_compilation_cache

        maybe_enable_compilation_cache()

    def inputs(self) -> dict:
        """The pre-pass's inputs, on device: what the gradient run starts from.

        Returns
        -------
        dict
            :data:`GRADIENT_INPUTS` -> value.
        """
        return {
            "positions": jnp.asarray(self.start["positions"]),
            "velocities": jnp.asarray(self.start["velocities"]),
            "masses": jnp.asarray(self.start["masses"]),
            **self.params,
        }

    def arrays(self, device: Any = None) -> dict:
        """The plan's array data, placed once, for a program to take as ARGUMENTS.

        :meth:`rollout` otherwise reads the plan's own arrays -- the f_b seed of
        every seeded segment, a restart's restored handle -- and the caller's
        ``dt`` / force parameters from ``inputs``; inside ``jax.jit`` the plan's
        arrays are then CONSTANTS of the program (copied into it, its size and
        compile time growing with N). Pass ``rollout(inputs, arrays=plan.arrays())``
        (or tracers of it: a jitted function's argument) and they are arguments.
        The values are the plan's, so the program computes the same numbers.

        Parameters
        ----------
        device : Any
            Where to place them (``jax.device_put``); ``None``: the default
            device.

        Returns
        -------
        dict
            ``{"params": tuple, "seeds": tuple, "boundary": Optional[dict]}``:
            ``params`` the leaves of ``(dt, force_params)`` as the runner passed
            them, each an array or ``None`` where the leaf is a Python number (a
            literal of the program, which stays the plan's); ``seeds`` one
            ``[N]`` f_b (or ``None``) per segment, :attr:`GradSegment.seed`;
            ``boundary`` the restored handle's arrays (:attr:`boundary`) or
            ``None``.
        """
        leaves = jax.tree_util.tree_leaves(self._array_params())
        host = {
            "params": tuple(
                leaf if isinstance(leaf, (jax.Array, np.ndarray)) else None
                for leaf in leaves
            ),
            "seeds": tuple(seg.seed for seg in self.segments),
            "boundary": self.boundary,
        }
        if device is None:
            return jax.tree_util.tree_map(jnp.asarray, host)
        return jax.device_put(host, device)

    def _array_params(self) -> dict:
        """``{"dt", "force_params"}`` as the runner passed them (:meth:`arrays`).

        Returns
        -------
        dict
            The two entries of :attr:`params`.
        """
        return {"dt": self.params["dt"], "force_params": self.params["force_params"]}

    def _bound(self, inputs: dict, arrays: dict) -> tuple:
        """``inputs`` completed from ``arrays``, and the seeds and boundary to read.

        Parameters
        ----------
        inputs : dict
            The caller's inputs; a ``dt`` or ``force_params`` they name wins.
        arrays : dict
            What :meth:`arrays` returned (or tracers of it).

        Returns
        -------
        tuple
            ``(inputs, seeds, boundary)``.

        Raises
        ------
        ValueError
            If ``arrays`` do not match this plan (another plan's).
        """
        own = self._array_params()
        leaves, treedef = jax.tree_util.tree_flatten(own)
        given = tuple(arrays["params"])
        seeds = tuple(arrays["seeds"])
        boundary = arrays["boundary"]
        if (
            len(given) != len(leaves)
            or len(seeds) != len(self.segments)
            or (boundary is None) != (self.boundary is None)
        ):
            raise ValueError(
                "arrays do not match this plan: take them from its arrays()"
            )
        params = jax.tree_util.tree_unflatten(
            treedef, [leaf if new is None else new for leaf, new in zip(leaves, given)]
        )
        return {**params, **inputs}, seeds, boundary

    def rollout(
        self,
        inputs: dict,
        *,
        checkpoint: Optional[str] = "step",
        inner_steps: Optional[int] = None,
        start_force: str = "outside",
        arrays: Optional[dict] = None,
    ) -> RolloutResult:
        """The gradient run: the segments chained, each on its settled plan. Traced.

        Pure in ``inputs``; call it inside ``jax.jit`` (with the masses an
        argument, as :func:`~jaccpot.runtime.grad_rollout.differentiable_rollout`
        asks). Its forward is the pre-pass's trajectory, bitwise, at the
        pre-pass's inputs (module docstring).

        Parameters
        ----------
        inputs : dict
            :data:`GRADIENT_INPUTS` -> value (:meth:`inputs` for the pre-pass's).
            With ``arrays``, ``dt`` and ``force_params`` may be left out (they
            come from ``arrays``, the plan's Python numbers kept).
        checkpoint : Optional[str]
            Each segment's ``differentiable_rollout(checkpoint=...)``.
        inner_steps : Optional[int]
            Each segment's ``inner_steps`` (``"nested"`` only).
        start_force : str
            Where a seeded segment's start force runs, one of
            :data:`START_FORCE_MODES`: ``"outside"`` (default) beside the rollout,
            the forward the runner's bitwise; ``"adjoint"`` inside the rollout's
            hand-written reverse, for less memory (module docstring, "THE START
            FORCE").
        arrays : Optional[dict]
            The plan's array data as :meth:`arrays` returned it, or tracers of it
            (a program's arguments): read in place of the plan's own seeds and
            restored handle. ``None``: the plan's (constants of a jitted caller).

        Returns
        -------
        RolloutResult
            The final positions, velocities and total acceleration; ``aux`` is
            ``(f_b, bits, needs)`` folded over every segment. Check it
            (``check_rollout(result, gradient=True)``) before using a gradient.

        Raises
        ------
        ValueError
            If the first segment continues a handle (a plan from ``restart_from``)
            and the plan holds no restored arrays, a segment's start kind is
            unknown, ``start_force`` is not one of :data:`START_FORCE_MODES`, or
            ``arrays`` come from another plan.
        """
        from jaccpot.production import _trace_state_kept
        from jaccpot.runtime.grad_options import forward_mode_enabled

        if start_force not in START_FORCE_MODES:
            raise ValueError(
                f"start_force must be one of {START_FORCE_MODES}, got {start_force!r}"
            )
        seeds = tuple(seg.seed for seg in self.segments)
        boundary = self.boundary
        if arrays is not None:
            inputs, seeds, boundary = self._bound(inputs, arrays)
        x = jnp.asarray(inputs["positions"])
        v = jnp.asarray(inputs["velocities"])
        m = jnp.asarray(inputs["masses"])
        dt = inputs["dt"]
        params = inputs["force_params"]
        field = self.external_fn
        args = inputs["external_params"] if field is not None else None
        n, dtype = int(x.shape[0]), x.dtype
        segments = self.segments
        rollout_kw = dict(
            params=params,
            external_fn=field,
            external_args=args,
            checkpoint=checkpoint,
            inner_steps=inner_steps,
            drift_order=self.drift_order,
        )

        def array(host: Any) -> Any:
            return None if host is None else jnp.asarray(host)

        def verdict(bits_in: Any, needs_in: Any) -> tuple:
            # the folded verdict so far, as arrays (a scan carries them)
            return (
                jnp.zeros((), jnp.uint32) if bits_in is None else bits_in,
                (
                    jnp.zeros((len(NEEDS_FIELDS),), jnp.int32)
                    if needs_in is None
                    else needs_in
                ),
            )

        clock = self.clock

        def seg_time(seg: Any) -> Any:
            # a time-dependent field's clock for the segment's rollout
            return (clock[0], int(seg.step) - int(clock[1]))

        def plus_field(acc: Any, x_in: Any, v_in: Any, seg: Any) -> Any:
            # A segment's start total as the runner builds it: the self-gravity
            # plus the field at the start state, added EAGERLY, one op at a time.
            # The barrier keeps XLA from contracting the field's last multiply into
            # this add (an FMA): the NFW field itself is bitwise eager or jitted,
            # but 3530 of 12288 totals moved by an ulp without it (CPU, float64)
            acc = jnp.asarray(acc, dtype)
            t = None
            if clock is not None:
                t = field_time(
                    clock[0], seg_time(seg)[1], jnp.asarray(dt, dtype), dtype
                )
            extra = _field_at(field, args, x_in, v_in, t, clock is not None)
            return acc if extra is None else acc + jax.lax.optimization_barrier(extra)

        # a restart's start values: the file's value, the recomputed force's
        # derivative (its custom_jvp sibling in forward mode)
        keep_value = _keep_value
        if forward_mode_enabled():
            from jaccpot.runtime._forward_seams import keep_value_forward

            keep_value = keep_value_forward
        prev: Optional[RolloutResult] = None
        prev_self: Any = None
        bits: Any = None
        needs: Any = None
        f_b: Any = None
        # true while the loop below traces (`_under_plan`)
        in_chain = [True]
        with _trace_state_kept(self.engine):
            for k, seg in enumerate(segments):
                _install_plan(self.engine, seg.plan)
                base = seg.provider.differentiable_step

                def self_at(
                    x_in: Any, m_in: Any, aux_in: Any, _base: Callable = base
                ) -> tuple:
                    # one force outside the rollouts (a segment's start)
                    acc, inner = _base(x_in, m_in, params, aux_in)
                    return jnp.asarray(acc, dtype), inner

                # Rematerialised in the reverse pass, so its residuals (one whole
                # force's) are not held through the chain's; outside any loop, so
                # `prevent_cse` keeps XLA from folding the recompute into the
                # forward. (The rollout's own start force is a branch of its
                # hand-written reverse loop instead, which also keeps its zero /
                # iota fills apart: `grad_rollout._adjoint_rollout`.)
                self_force = (
                    self_at
                    if checkpoint is None
                    else jax.checkpoint(self_at, prevent_cse=True)
                )
                carry_self = k + 1 < len(segments) and segments[k + 1].kind == "self"
                step_fn = _under_plan(
                    self.engine,
                    seg.plan,
                    _carrying_self(base) if carry_self else base,
                    in_chain,
                )
                seed = array(seeds[k])
                restart = boundary if k == 0 else None
                if prev is None and seg.kind in ("carried", "self"):
                    if restart is None:
                        raise ValueError(
                            f"a {seg.kind!r} first segment continues a handle: "
                            "the plan needs the restored handle's arrays "
                            "(GradientPlan.boundary)"
                        )
                    # the restored arrays' VALUES, the TANGENT of the force
                    # recomputed at the restart positions (thresholds from the f_b
                    # the restart carries)
                    f_b_r = array(restart["force_scale"])
                    acc_r, inner_r = self_force(x, m, (f_b_r, None, None))
                    bits, needs = inner_r[1], inner_r[2]
                acc0: Any
                # "adjoint": the rollout computes this segment's start force
                # (acceleration=None), its reverse unit 0 of the rollout's reverse
                # loop; the first step's aux from `start_aux`
                in_adjoint = start_force == "adjoint" and seg.kind in _SEEDED_KINDS
                start_aux: Optional[Callable[[Any, Any], Any]] = None
                if in_adjoint:
                    acc0, aux0 = None, (seed, bits, needs)
                    if carry_self and bits is None:
                        # the carried aux_in has the steps' structure from step 1 on
                        aux0 = (seed, *verdict(bits, needs))
                    if seg.kind != "start":
                        start_aux = functools.partial(
                            _seed_for_first_step, wrapped=carry_self
                        )
                elif seg.kind == "carried":
                    if prev is not None:
                        acc0, aux0 = prev.acceleration, (f_b, bits, needs)
                    else:
                        acc0 = keep_value(
                            jnp.asarray(restart["acceleration"], dtype),
                            plus_field(acc_r, x, v, seg),
                        )
                        aux0 = (f_b_r, bits, needs)
                elif seg.kind == "start":
                    # the start force's f_b feeds the first step
                    acc_self, aux0 = self_force(x, m, (seed, bits, needs))
                    acc0 = plus_field(acc_self, x, v, seg)
                elif seg.kind in ("seed_kept", "eager_self"):
                    acc_self, inner = self_force(x, m, (seed, bits, needs))
                    acc0 = plus_field(acc_self, x, v, seg)
                    # the seed again for the first step (the runner discards the
                    # start force's f_b), with the start force's verdict
                    aux0 = (seed, inner[1], inner[2])
                elif seg.kind == "self":
                    acc_self = (
                        prev_self
                        if prev is not None
                        else keep_value(
                            jnp.asarray(restart["self_acceleration"], dtype), acc_r
                        )
                    )
                    acc0 = plus_field(acc_self, x, v, seg)
                    aux0 = (seed, *verdict(bits, needs))
                else:
                    raise ValueError(f"unknown segment start kind {seg.kind!r}")
                if carry_self:
                    aux0 = (aux0, jnp.zeros((n, 3), dtype), aux0)
                out = differentiable_rollout(
                    step_fn,
                    x,
                    v,
                    m,
                    dt,
                    seg.steps,
                    aux=aux0,
                    acceleration=acc0,
                    **rollout_kw,
                    **_start_aux_kw(start_aux),
                    **({} if clock is None else {"external_time": seg_time(seg)}),
                )
                inner = out.aux
                if carry_self:
                    inner, last_self, last_in = out.aux
                    # The last step's self-gravity. A plain scan differentiates
                    # the aux; "step" / "nested" do not (their reverse is
                    # hand-written), so there its VALUE comes from the aux (the
                    # handle's, bitwise) and its TANGENT from the same force
                    # recomputed on this segment's plan at the same inputs -- the
                    # end positions are the last step's drifted ones, `last_in` its
                    # aux -- so on the same lists.
                    prev_self = (
                        last_self
                        if checkpoint is None
                        else keep_value(
                            jnp.asarray(last_self, dtype),
                            self_force(out.positions, m, last_in)[0],
                        )
                    )
                f_b, bits, needs = inner
                x, v, prev = out.positions, out.velocities, out
        in_chain[0] = False
        assert prev is not None
        return RolloutResult(x, v, prev.acceleration, (f_b, bits, needs))

    def value_and_grad(
        self,
        loss: Callable[[RolloutResult, dict], Any],
        *,
        wrt: Sequence[str] = ("positions", "velocities", "masses"),
        inputs: Optional[dict] = None,
        checkpoint: Optional[str] = "step",
        inner_steps: Optional[int] = None,
        start_force: str = "outside",
    ) -> GradientResult:
        """The loss of the gradient run and its gradient; a failed verdict raises.

        ONE jitted ``jax.value_and_grad`` of ``loss(rollout(inputs), inputs)``,
        compiled once per ``(loss, wrt, checkpoint, inner_steps)`` and the static
        inputs (a Python ``dt`` stays a literal, as in the runner's segments
        without ``traced_params``). Every array input is an argument of the
        program, the masses included.

        Parameters
        ----------
        loss : Callable[[RolloutResult, dict], Any]
            ``loss(result, inputs) -> scalar``: ``result`` the final state
            (:meth:`rollout`), ``inputs`` the (traced) inputs.
        wrt : Sequence[str]
            The inputs to differentiate, of :data:`GRADIENT_INPUTS`. ``dt`` must
            then be an array.
        inputs : Optional[dict]
            Inputs that replace the pre-pass's (:meth:`inputs`), e.g. an
            optimiser's next iterate; the pre-pass's plans must still hold there,
            or the verdict refuses the gradient.
        checkpoint : Optional[str]
            As :meth:`rollout`.
        inner_steps : Optional[int]
            As :meth:`rollout`.
        start_force : str
            As :meth:`rollout`.

        Returns
        -------
        GradientResult
            ``(value, grads, result, plan)``. A gradient run with a step that
            overflowed a capacity or whose gradient lists failed is REFUSED:
            ``check_rollout(result, gradient=True)`` raises
            :class:`~jaccpot.runtime.grad_rollout.RolloutVerdictError` (re-plan
            with a new pre-pass at these inputs).

        Raises
        ------
        ValueError
            For an unknown input name in ``wrt`` or ``inputs``.
        """
        from jaccpot.production import _trace_state_kept

        wrt = tuple(wrt)
        given = {} if inputs is None else dict(inputs)
        unknown = sorted((set(wrt) | set(given)) - set(GRADIENT_INPUTS))
        if unknown:
            raise ValueError(
                f"unknown gradient inputs {unknown}; known: {list(GRADIENT_INPUTS)}"
            )
        merged = {**self.inputs(), **given}
        diff = {name: merged[name] for name in wrt}

        def is_static(value: Any) -> bool:
            leaves = jax.tree_util.tree_leaves(value)
            return all(isinstance(leaf, (bool, int, float)) for leaf in leaves)

        rest = {k: val for k, val in merged.items() if k not in diff}
        static = {k: val for k, val in rest.items() if is_static(val)}
        dynamic = {k: val for k, val in rest.items() if k not in static}
        key = (loss, wrt, checkpoint, inner_steps, repr(sorted(static.items())))
        if start_force != "outside":
            key += (start_force,)
        program = self._programs.get(key)
        if program is None:

            def objective(diff_in: dict, dynamic_in: dict) -> tuple:
                every = {**static, **dynamic_in, **diff_in}
                result = self.rollout(
                    every,
                    checkpoint=checkpoint,
                    inner_steps=inner_steps,
                    start_force=start_force,
                )
                return loss(result, every), result

            program = jax.jit(jax.value_and_grad(objective, has_aux=True))
            self._programs[key] = program
        # the reverse rules trace after the forward: under the last plan
        with _trace_state_kept(self.engine):
            _install_plan(self.engine, self.segments[-1].plan)
            (value, result), grads = program(diff, dynamic)
        check_rollout(result, gradient=True)
        return GradientResult(value, grads, result, self)

    # ------------------------------------------------------------------
    # Forward mode (ad_mode="forward"): jvp, linearize, jacfwd.
    # ------------------------------------------------------------------

    def _forward_split(self, inputs: Optional[dict], wrt: Sequence[str]) -> tuple:
        """``(diff, static, dynamic)``: the inputs as :meth:`value_and_grad` splits them.

        Parameters
        ----------
        inputs : Optional[dict]
            Inputs replacing the pre-pass's, or ``None``.
        wrt : Sequence[str]
            The inputs to differentiate.

        Returns
        -------
        tuple
            ``(diff, static, dynamic)`` dicts: the differentiated inputs, the
            Python-number ones (literals of the program) and the array ones.

        Raises
        ------
        ValueError
            For an unknown input name.
        """
        given = {} if inputs is None else dict(inputs)
        unknown = sorted((set(wrt) | set(given)) - set(GRADIENT_INPUTS))
        if unknown:
            raise ValueError(
                f"unknown gradient inputs {unknown}; known: {list(GRADIENT_INPUTS)}"
            )
        merged = {**self.inputs(), **given}
        diff = {name: merged[name] for name in wrt}

        def is_static(value: Any) -> bool:
            leaves = jax.tree_util.tree_leaves(value)
            return all(isinstance(leaf, (bool, int, float)) for leaf in leaves)

        rest = {k: val for k, val in merged.items() if k not in diff}
        static = {k: val for k, val in rest.items() if is_static(val)}
        dynamic = {k: val for k, val in rest.items() if k not in static}
        return diff, static, dynamic

    def _forward_objective(
        self,
        fn: Optional[Callable[[RolloutResult, dict], Any]],
        static: dict,
        start_force: str,
    ) -> Callable[[dict, dict], tuple]:
        """``objective(diff, dynamic) -> (output, result)`` in forward mode.

        The gradient run on the ``checkpoint=None`` branches (a plain scan per
        segment, the start forces beside it), traced with the forward-mode seams
        installed.

        Parameters
        ----------
        fn : Optional[Callable[[RolloutResult, dict], Any]]
            ``fn(result, inputs)``: the output; ``None``, the final state
            ``(positions, velocities, acceleration)``.
        static : dict
            The static inputs.
        start_force : str
            As :meth:`rollout`.

        Returns
        -------
        Callable[[dict, dict], tuple]
            The objective.
        """
        from jaccpot.runtime.grad_options import ad_mode_override

        def objective(diff_in: dict, dynamic_in: dict) -> tuple:
            every = {**static, **dynamic_in, **diff_in}
            with ad_mode_override("forward"):
                result = self.rollout(every, checkpoint=None, start_force=start_force)
            if fn is None:
                out = (result.positions, result.velocities, result.acceleration)
            else:
                out = fn(result, every)
            return out, result

        return objective

    def _forward_program(
        self,
        kind: str,
        fn: Optional[Callable[[RolloutResult, dict], Any]],
        wrt: tuple,
        static: dict,
        start_force: str,
        directions_per_pass: Optional[int] = None,
    ) -> Callable[..., Any]:
        """The jitted forward-mode program of ``kind``, compiled once per key.

        Parameters
        ----------
        kind : str
            ``"jvp"`` or ``"jacfwd"``.
        fn : Optional[Callable[[RolloutResult, dict], Any]]
            As :meth:`_forward_objective`.
        wrt : tuple
            The differentiated inputs.
        static : dict
            The static inputs.
        start_force : str
            As :meth:`rollout`.
        directions_per_pass : Optional[int]
            ``jacfwd`` only: as :meth:`jacfwd`.

        Returns
        -------
        Callable[..., Any]
            ``jvp``: ``program(diff, dynamic, tangents) -> (out, t_out,
            result)``; ``jacfwd``: ``program(diff, dynamic) -> (jacobian,
            (out, result))``.
        """
        key = (kind, fn, wrt, repr(sorted(static.items())), start_force)
        if directions_per_pass is not None:
            key = key + (("directions_per_pass", int(directions_per_pass)),)
        program = self._programs.get(key)
        if program is None:
            objective = self._forward_objective(fn, static, start_force)
            if kind == "jvp":

                def run(diff: dict, dynamic: dict, tangents: dict) -> tuple:
                    out, t_out, result = jax.jvp(
                        lambda d: objective(d, dynamic),
                        (diff,),
                        (tangents,),
                        has_aux=True,
                    )
                    return out, t_out, result

                program = jax.jit(run)
            elif directions_per_pass is not None:
                program = jax.jit(
                    _batched_jacfwd_program(objective, int(directions_per_pass))
                )
            else:

                def jac(diff: dict, dynamic: dict) -> tuple:
                    def with_value(d: dict) -> tuple:
                        out, result = objective(d, dynamic)
                        return out, (out, result)

                    return jax.jacfwd(with_value, has_aux=True)(diff)

                program = jax.jit(jac)
            self._programs[key] = program
        return program

    def jvp(
        self,
        inputs: Optional[dict],
        tangents: dict,
        *,
        wrt: Optional[Sequence[str]] = None,
        fn: Optional[Callable[[RolloutResult, dict], Any]] = None,
        start_force: str = "outside",
    ) -> "ForwardResult":
        """The gradient run's output and its directional derivative (forward mode).

        The forward twin of :meth:`value_and_grad`: ONE jitted ``jax.jvp`` of
        ``fn(rollout(inputs), inputs)`` under ``ad_mode="forward"`` -- every
        segment a plain scan (``checkpoint=None``) whose forces run the
        production kernels' ``custom_jvp`` siblings, so the output is the
        pre-pass's trajectory bitwise and the device memory is flat in the
        number of steps (nothing is stored for a reverse pass). First order
        only. Compiled once per ``(fn, wrt, start_force)`` and the static
        inputs.

        Parameters
        ----------
        inputs : Optional[dict]
            Inputs replacing the pre-pass's (:meth:`inputs`), or ``None``.
        tangents : dict
            One tangent per differentiated input, by name, each the input's
            structure (a ``force_params`` / ``external_params`` pytree gets a
            pytree tangent).
        wrt : Optional[Sequence[str]]
            The differentiated inputs (:data:`GRADIENT_INPUTS`); ``None``: the
            keys of ``tangents``. A differentiated ``dt`` must be an array.
        fn : Optional[Callable[[RolloutResult, dict], Any]]
            ``fn(result, inputs)``, the output whose tangent is returned;
            ``None``: the final ``(positions, velocities, acceleration)``.
        start_force : str
            As :meth:`rollout`.

        Returns
        -------
        ForwardResult
            ``(value, tangent, result, plan)``. A run whose verdict failed is
            REFUSED (``check_rollout(result, gradient=True)`` raises
            :class:`~jaccpot.runtime.grad_rollout.RolloutVerdictError`); its
            tangent would be NaN anyway.

        Raises
        ------
        ValueError
            For unknown input names, or tangents that do not match ``wrt``.
        """
        from jaccpot.production import _trace_state_kept

        wrt = tuple(tangents) if wrt is None else tuple(wrt)
        if set(wrt) != set(tangents):
            raise ValueError(
                f"tangents {sorted(tangents)} do not match wrt {sorted(wrt)}"
            )
        diff, static, dynamic = self._forward_split(inputs, wrt)
        program = self._forward_program("jvp", fn, wrt, static, start_force)
        tangent_in = {name: tangents[name] for name in wrt}
        with _trace_state_kept(self.engine):
            _install_plan(self.engine, self.segments[-1].plan)
            value, tangent, result = program(diff, dynamic, tangent_in)
        check_rollout(result, gradient=True)
        return ForwardResult(value, tangent, result, self)

    def jacfwd(
        self,
        fn: Optional[Callable[[RolloutResult, dict], Any]] = None,
        *,
        wrt: Sequence[str] = ("dt", "force_params", "external_params"),
        inputs: Optional[dict] = None,
        start_force: str = "outside",
        directions_per_pass: Optional[int] = None,
    ) -> "ForwardResult":
        """The Jacobian of ``fn(rollout(inputs), inputs)`` by forward mode.

        ``jax.jacfwd`` of :meth:`jvp`'s function: one tangent per element of the
        differentiated inputs, batched (the tangent kernels carry them on a
        tangent axis, up to 8 per launch), in ONE jitted program. For a few
        parameters (an orbit, a halo, a mass scale) through a long rollout:
        the memory is :meth:`jvp`'s times the tangent count, flat in the steps.

        ``directions_per_pass=k`` bounds that: still one jitted program, now a
        ``lax.map`` over chunks of ``k`` directions, each a ``jax.jvp`` vmapped
        over its ``k`` columns (the tangent kernels see ``K = k``) with the
        primal recomputed per chunk, plus one primal after the loop for the
        returned value (:func:`~jaccpot.runtime.forward_batching.jacfwd_batched`).
        Memory is ``W(k)`` instead of ``W(K)``; compute is ``ceil(K / k) + 1``
        primals instead of one. At ``N = 1e8`` on an A100-40 use ``k = 1``
        (:func:`~jaccpot.runtime.forward_batching.forward_memory_estimate`).

        Parameters
        ----------
        fn : Optional[Callable[[RolloutResult, dict], Any]]
            As :meth:`jvp`.
        wrt : Sequence[str]
            The differentiated inputs; default the parameters (``dt`` must then be
            an array, the parameters array leaves).
        inputs : Optional[dict]
            As :meth:`jvp`.
        start_force : str
            As :meth:`rollout`.
        directions_per_pass : Optional[int]
            Jacobian columns per pass; ``None`` (default): all in one pass, the
            program ``jax.jacfwd`` builds.

        Returns
        -------
        ForwardResult
            ``(value, jacobian, result, plan)``: the jacobian is
            ``jax.jacfwd``'s, the output's structure over each input's (a dict by
            name); with ``directions_per_pass`` equal to the single pass's to
            round-off. Refused on a failed verdict, as :meth:`jvp`; a
            ``directions_per_pass`` that is not ``None`` or a positive int raises
            ``ValueError``.
        """
        from jaccpot.production import _trace_state_kept
        from jaccpot.runtime.forward_batching import _check_directions

        wrt = tuple(wrt)
        k = _check_directions(directions_per_pass)
        diff, static, dynamic = self._forward_split(inputs, wrt)
        program = self._forward_program(
            "jacfwd", fn, wrt, static, start_force, directions_per_pass=k
        )
        with _trace_state_kept(self.engine):
            _install_plan(self.engine, self.segments[-1].plan)
            jacobian, (value, result) = program(diff, dynamic)
        check_rollout(result, gradient=True)
        return ForwardResult(value, jacobian, result, self)

    def linearize(
        self,
        inputs: Optional[dict] = None,
        *,
        wrt: Sequence[str] = ("positions", "velocities", "masses"),
        fn: Optional[Callable[[RolloutResult, dict], Any]] = None,
        start_force: str = "outside",
    ) -> "ForwardResult":
        """The gradient run's output and its linear map (``jax.linearize``).

        The primal runs once (jitted) and the returned map applies only the
        tangent part to each direction -- for a Gauss-Newton solver or several
        directions at one point. Unlike :meth:`jvp` it KEEPS the linearization
        point's intermediates (every step's), so its memory grows with the
        number of steps like a reverse pass's without checkpoints.

        Parameters
        ----------
        inputs : Optional[dict]
            As :meth:`jvp`.
        wrt : Sequence[str]
            The differentiated inputs.
        fn : Optional[Callable[[RolloutResult, dict], Any]]
            As :meth:`jvp`.
        start_force : str
            As :meth:`rollout`.

        Returns
        -------
        ForwardResult
            ``(value, linear, result, plan)``: ``linear(tangents: dict) ->
            output tangent``, the tangents by name over ``wrt`` (a
            :class:`LinearMap`; ``linear.apply(directions,
            directions_per_pass=k)`` applies it to a leading axis of
            directions, ``k`` per pass). Refused on a failed verdict, as
            :meth:`jvp`.
        """
        from jaccpot.production import _trace_state_kept

        wrt = tuple(wrt)
        diff, static, dynamic = self._forward_split(inputs, wrt)
        objective = jax.jit(self._forward_objective(fn, static, start_force))
        with _trace_state_kept(self.engine):
            _install_plan(self.engine, self.segments[-1].plan)
            (value, result), f_lin = jax.linearize(
                lambda d: objective(d, dynamic), diff
            )
        check_rollout(result, gradient=True)
        return ForwardResult(value, LinearMap(f_lin, wrt), result, self)


def _batched_jacfwd_program(
    objective: Callable[[dict, dict], tuple], directions_per_pass: int
) -> Callable[[dict, dict], tuple]:
    """``jac(diff, dynamic) -> (jacobian, (out, result))``, ``k`` columns per pass.

    :meth:`GradientPlan.jacfwd`'s program with ``directions_per_pass``: the
    columns by :func:`~jaccpot.runtime.forward_batching.jacfwd_columns` (a
    ``lax.map`` over chunks, each a vmapped ``jax.jvp``), then the value and the
    rollout result from one primal run ordered AFTER the loop by an
    ``optimization_barrier`` over the columns and every input -- so nothing
    ``N``-sized is alive across the loop beyond the inputs.

    Parameters
    ----------
    objective : Callable[[dict, dict], tuple]
        :meth:`GradientPlan._forward_objective`'s.
    directions_per_pass : int
        Columns per pass.

    Returns
    -------
    Callable[[dict, dict], tuple]
        The (unjitted) program, the single pass's output structure.
    """
    from jaccpot.runtime.forward_batching import jacfwd_columns, jacfwd_unravel

    def jac(diff: dict, dynamic: dict) -> tuple:
        def push(t: dict) -> Any:
            return jax.jvp(
                lambda d: objective(d, dynamic), (diff,), (t,), has_aux=True
            )[1]

        columns, _ = jacfwd_columns(push, diff, directions_per_pass)
        columns, diff_after, dynamic_after = jax.lax.optimization_barrier(
            (columns, diff, dynamic)
        )
        out, result = objective(diff_after, dynamic_after)
        return jacfwd_unravel(diff, out, columns), (out, result)

    return jac


class LinearMap:
    """:meth:`GradientPlan.linearize`'s linear map: one direction, or many in chunks.

    Parameters
    ----------
    f_lin : Callable[[dict], Any]
        ``jax.linearize``'s map of the gradient run, on the tangents by name.
    wrt : tuple
        The differentiated inputs.
    """

    def __init__(self, f_lin: Callable[[dict], Any], wrt: tuple) -> None:
        self._f_lin = f_lin
        self.wrt = tuple(wrt)

    def _check(self, tangents: dict) -> dict:
        if set(tangents) != set(self.wrt):
            raise ValueError(
                f"tangents {sorted(tangents)} do not match wrt {sorted(self.wrt)}"
            )
        return {name: tangents[name] for name in self.wrt}

    def __call__(self, tangents: dict) -> Any:
        """The output tangent along one direction.

        Parameters
        ----------
        tangents : dict
            One tangent per differentiated input, by name.

        Returns
        -------
        Any
            The output tangent (``ValueError`` if the names do not match
            ``wrt``).
        """
        return self._f_lin(self._check(tangents))[0]

    def apply(
        self, directions: dict, *, directions_per_pass: Optional[int] = None
    ) -> Any:
        """The output tangents along many directions (a matrix product).

        Parameters
        ----------
        directions : dict
            One entry per differentiated input, by name, each with a leading
            axis ``D`` of directions.
        directions_per_pass : Optional[int]
            Directions per pass ``k``: a ``lax.map`` over chunks of ``k``, each
            a ``vmap`` (the tangent kernels see ``K = k``); ``None``: one
            ``vmap`` over all ``D``
            (:func:`~jaccpot.runtime.forward_batching.apply_in_chunks`).

        Returns
        -------
        Any
            The output tangents, every leaf with the leading axis ``D``
            (``ValueError`` if the names do not match ``wrt``).
        """
        from jaccpot.runtime.forward_batching import apply_in_chunks

        checked = self._check(directions)
        return apply_in_chunks(
            lambda t: self._f_lin(t)[0], checked, directions_per_pass
        )


class ForwardResult(NamedTuple):
    """What :meth:`GradientPlan.jvp`, ``jacfwd`` and ``linearize`` return.

    Attributes
    ----------
    value : Any
        The output (``fn``'s, or the final ``(positions, velocities,
        acceleration)``), the pre-pass's bitwise at its inputs.
    tangent : Any
        :meth:`~GradientPlan.jvp`: the output's tangent;
        :meth:`~GradientPlan.jacfwd`: the Jacobian, a dict by input name;
        :meth:`~GradientPlan.linearize`: the linear map ``tangents -> output
        tangent``.
    result : RolloutResult
        The gradient run's final state; ``aux`` is ``(f_b, bits, needs)``.
    plan : Any
        The :class:`GradientPlan` (reuse it: its programs are compiled).
    """

    value: Any
    tangent: Any
    result: RolloutResult
    plan: Any


# --------------------------------------------------------------------------
# The recorder: the runner's forward pre-pass.
# --------------------------------------------------------------------------


class _Recorder:
    """What :meth:`ProductionRunner.run` hands its segments, kept per segment.

    Installed on the runner by :meth:`ProductionRunner.gradient_plan` for the
    pre-pass only (``runner._grad_recorder``); every hook is host-side.

    Parameters
    ----------
    runner : Any
        The :class:`~jaccpot.production.ProductionRunner`.
    freeze_cache : Optional[dict]
        The freeze step's compiled rebuild programs, by the provider's compile key,
        shared with other pre-passes of this runner (``gradient_plan(...,
        freeze_cache=)``); ``None``: this pre-pass's own (compiled again per call).
    """

    def __init__(self, runner: Any, freeze_cache: Optional[dict] = None) -> None:
        self.runner = runner
        self.engine = runner.engine
        self.segments: list = []
        self.start: Optional[dict] = None
        self.params: Optional[dict] = None
        self.boundary: Optional[dict] = None
        self._masses: Any = None
        self._step = 0
        self._start_state: Optional[np.ndarray] = None
        self._start_f_b: Optional[np.ndarray] = None
        #: the gradient statics frozen so far, by provider compile key
        self._frozen: dict = {}
        #: the freeze step's rebuild programs, by provider compile key
        self._rebuild_programs: dict = {} if freeze_cache is None else freeze_cache

    def begin(
        self,
        state: Any,
        masses: Any,
        handle: Any,
        step: int,
        dt: Any,
        force_params: Any,
        external_params: Any,
    ) -> None:
        """Before the first segment: the inputs, and a restored handle's arrays.

        Parameters
        ----------
        state : Any
            ``[N, 2, 3]`` the run starts from.
        masses : Any
            ``[N]``.
        handle : Any
            The handle it continues (``None``: a fresh run).
        step : int
            Its step.
        dt : Any
            The segments' ``dt``.
        force_params : Any
            The segments' force parameters.
        external_params : Any
            The segments' field parameters.
        """
        host = _host(state)
        assert host is not None
        self.start = {
            "positions": host[:, 0].copy(),
            "velocities": host[:, 1].copy(),
            "masses": _host(masses),
        }
        self.params = {
            "dt": dt,
            "force_params": force_params,
            "external_params": external_params,
        }
        self._masses = masses
        self._step = int(step)
        if handle is not None:
            total = handle.acceleration
            self.boundary = {
                "acceleration": _host(
                    handle.self_acceleration if total is None else total
                ),
                "self_acceleration": _host(handle.self_acceleration),
                "force_scale": _host(handle.force_scale),
            }

    def before_segment(self, state: Any, handle: Any) -> None:
        """Keep the segment's start (it is donated to the segment).

        Parameters
        ----------
        state : Any
            ``[N, 2, 3]`` the segment starts from.
        handle : Any
            The handle it continues, or ``None``.
        """
        self._start_state = _host(state)
        self._start_f_b = None if handle is None else _host(handle.force_scale)

    def after_segment(self, steps: int, handle: Any, retries: int) -> None:
        """Record the segment that just ran, with its plan still installed.

        Parameters
        ----------
        steps : int
            Its length.
        handle : Any
            Its returned handle (its provider is the scan's).
        retries : int
            The retries it needed.

        Raises
        ------
        RuntimeError
            If ``strict_run_v2`` recorded no start for the segment.
        """
        record = self.engine.__dict__.pop("_strict_particle_last_start", None)
        if record is None:
            raise RuntimeError(
                "the pre-pass's segment left no start record: the runner's "
                "strict_run_v2 is not the particle carry this mode reads"
            )
        kind = str(record["kind"])
        seed = None if kind == "carried" else _host(record["seed"])
        provider = self._freeze(
            handle.provider, self._start_f_b if kind == "carried" else seed
        )
        self.segments.append(
            GradSegment(
                step=self._step,
                steps=int(steps),
                kind=kind,
                seed=seed,
                retries=int(retries),
                provider=provider,
                plan=_plan_snapshot(self.engine),
            )
        )
        self._step += int(steps)

    def _freeze(self, provider: Any, f_b: Optional[np.ndarray]) -> Any:
        """``provider`` with its gradient statics, frozen on a rebuild at the start.

        The rebuild runs under the segment's plan (still installed) at the
        segment's start positions, with its start thresholds; its trace leaves the
        engine as it found it. ``strict_run_v2`` makes a new provider object every
        call, so the statics are kept by the provider's compile key (the template,
        the walk caps, the depth bound: what they depend on), and a segment whose
        key an earlier one froze rebuilds and compiles nothing. The rebuild's
        program is kept by the same key and engine (``freeze_cache``: across
        pre-passes too), so a pre-pass whose key an earlier one compiled freezes
        the statics on this start's own eager topology without compiling (the
        freeze's trace and compile were 35 s, most of a warm pre-pass; its run
        0.1 s: CPU interpret, N = 512, ``dehnen_error``, 2026-11-01).

        Parameters
        ----------
        provider : Any
            The segment's forward provider.
        f_b : Optional[np.ndarray]
            The thresholds' f_b (``None`` without ``dehnen_error``).

        Returns
        -------
        Any
            The provider with ``grad_statics`` (:meth:`FusedForceProvider.with_grad_plan
            <jaccpot.FusedForceProvider.with_grad_plan>`).
        """
        from jaccpot.production import _trace_state_kept

        key = provider.key()
        statics = self._frozen.get(key)
        if statics is None:
            assert self._start_state is not None
            state = jnp.asarray(self._start_state)
            f_b_in = None if f_b is None else jnp.asarray(f_b)
            with _trace_state_kept(self.engine):
                topology = self._rebuild_program(key, provider)(
                    state[:, 0], self._masses, f_b_in
                )
                statics = provider.with_grad_plan(topology).grad_statics
            self._frozen[key] = statics
        return type(provider)(
            provider.engine,
            leaf_size=provider.leaf_size,
            max_order=provider.max_order,
            theta=provider.theta,
            runtime_overrides=provider.runtime_overrides,
            template=provider.template,
            grad_statics=statics,
        )

    def _rebuild_program(self, key: tuple, provider: Any) -> Callable[..., Any]:
        """The jitted ``provider.rebuild(..., keep_far_list=True)`` of ``key``.

        Cached by the provider's compile key, which holds everything the traced
        rebuild reads at trace time apart from the engine (``provider.key()``), and
        by the engine itself: an entry of another engine is not reused.

        Parameters
        ----------
        key : tuple
            ``provider.key()``.
        provider : Any
            The provider to trace it with when no program is cached.

        Returns
        -------
        Callable[..., Any]
            ``program(positions, masses, force_scale) -> FusedTopology``.
        """
        entry = self._rebuild_programs.get(key)
        if entry is not None and entry[0] is self.engine:
            return entry[1]
        program = jax.jit(
            lambda x, m, s: provider.rebuild(x, m, force_scale=s, keep_far_list=True)
        )
        self._rebuild_programs[key] = (self.engine, program)
        return program

    def plan(self, forward: Any) -> GradientPlan:
        """The :class:`GradientPlan` of the pre-pass.

        Parameters
        ----------
        forward : Any
            The pre-pass's :class:`~jaccpot.production.RunResult`.

        Returns
        -------
        GradientPlan
            Its segments.

        Raises
        ------
        ValueError
            If the pre-pass ran no segment.
        """
        if not self.segments:
            raise ValueError(
                "the pre-pass ran no segment (num_steps reached, or a callback "
                "stopped it at step 0): nothing to differentiate"
            )
        assert self.start is not None and self.params is not None
        return GradientPlan(
            engine=self.engine,
            segments=tuple(self.segments),
            start=self.start,
            params=self.params,
            boundary=self.boundary,
            external_fn=self.runner.external_acceleration_fn,
            forward=forward,
            drift_order=str(getattr(self.runner.settings, "drift_order", "summed")),
            clock=(
                (float(forward.time_anchor[0]), int(forward.time_anchor[1]))
                if getattr(self.runner, "external_time_dependent", False)
                else None
            ),
        )
