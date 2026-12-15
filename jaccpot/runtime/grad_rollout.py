"""Differentiable, checkpointed velocity-Verlet rollouts over a force step (S9).

:func:`differentiable_rollout` runs ``num_steps`` steps of the PRODUCTION velocity
Verlet -- the expressions and their association exactly as
``strict_run_v2(carry="particles")`` writes them -- over any force with the
contract of :meth:`FusedForceProvider.step <jaccpot.FusedForceProvider.step>`::

    step_fn(positions, masses, params, aux) -> (acceleration, aux)

and is a pure function of its arrays, so ``jax.grad`` goes through it. The force
is a protocol, not a provider: the fused lane's step, its differentiable twin, or a
direct sum (:func:`direct_sum_step_fn`, the oracle the tests develop on) run in the
same scan. The step's ``aux`` is opaque here: it is threaded from one step to the
next and returned, so a step that folds a capacity verdict into it (the provider's
``(f_b, bits, needs)``) returns the verdict of the whole rollout. Only the verdict
helpers at the end of this module read it.

WHAT A REVERSE PASS STORES. ``checkpoint`` decides it, and nothing else does:

* ``None``: a plain ``lax.scan``. Reverse mode keeps every residual of every step
  -- for the direct sum the ``[N, N]`` pair arrays, for the fused lane the whole
  linearised force -- so it is for small ``N`` and short horizons (and the
  reference the other two are bitwise against).
* ``"step"``: each step's force and kick are recomputed in the reverse pass from
  the DRIFTED positions (track C's placement): the drift and the kick are linear
  in ``(x, v, a)`` at a fixed ``dt``, so their reverse needs no primal value and
  the forward saves per step only what the force's recompute reads, the drifted
  positions and the aux leaves -- 12 B per particle in float32 (24 in float64),
  plus the fused lane's f_b (4 B under ``dehnen_error``). Measured
  (``bench/grad_rollout_memory.py``, CPU direct sum, N = 4096): 12.00 B/particle
  per step in float32, against 36.00 with the checkpoint around the whole step
  (which stored ``(x, v, a)``). A DIFFERENTIATED ``dt`` makes the drift
  bilinear (``v dt``, ``a dt^2``): its cotangent needs ``v`` and ``a`` of every
  step, 36 B/particle per step then. The masses, the force and field parameters
  and ``dt`` enter every step unchanged and are stored once
  (``tests/unit/runtime/test_grad_rollout.py`` reads the residuals off
  ``print_saved_residuals`` and the temporaries off ``memory_analysis``). The
  reverse pass recomputes each force once. The reverse is written by hand
  (:func:`_adjoint_rollout`, a ``custom_vjp``), not ``jax.checkpoint`` in a
  ``lax.scan``: reverse mode of a scan hoists every loop-invariant fill of the
  force (zeros, iotas) out of the forward loop, and on the fused lane that
  held ~650 B/particle beside the forward step (session 2, track D).
* ``"nested"``: two levels. The forward stores one carry ``(x, v, a, aux)`` per
  segment of ``inner_steps`` steps; the reverse pass recomputes one segment,
  storing the per-step residual above, and reverses it. About
  ``num_steps / inner_steps`` carries plus ``inner_steps`` step residuals, for
  one more forward per step than ``"step"``.
* ``"offload"``: ``"nested"``'s schedule and residuals, in PINNED HOST memory.
  The forward's outer scan writes each segment's start carry to the host (a
  ``jax.device_put`` to ``jax.memory.Space.Host`` in the scan body: the scan
  stacks it in host memory), and the reverse pass's replay of a segment writes
  its per-step residuals there too; each comes back to the device
  (``Space.Device``) when its unit of the reverse loop reads it. The device then
  holds no per-segment and no per-step state: its temporaries are flat in
  ``num_steps`` and in ``inner_steps``, and the host holds ``num_steps //
  inner_steps`` carries plus ``inner_steps`` step residuals (plus a remainder
  segment's start carry), smallest at the default ``inner_steps =
  round(sqrt(num_steps))``. Per step that moves the step residual out and back
  once and a carry per segment each way. The arithmetic is ``"nested"``'s: the
  forward-only program is ``"nested"``'s text, and the gradient is ``"nested"``'s
  bit for bit (CPU direct sum and fused lane; A100 fused lane, 2e6). Measured
  (``bench/grad_rollout_memory.py``, A100, ``preset="galaxy"``, float32,
  ``dehnen_error``, 2026-11-01): device temporaries 840 MiB (440.5 B/particle) at
  2e6 for T = 4-64, 2739 MiB (359.0 B/particle) at 8e6 for T = 4-256, every
  slope 0 to the byte (``"nested"``: 363 B/particle at 8e6 plus 40 per carry and
  14 per step); host 40.00 B/particle per carry and 16.00 per step residual. At
  1e8 the gradient of T = 4 (segments of 2) and T = 16 (of 4) RAN on one A100:
  25.66 / 25.86 GiB of temporaries (the device level moved 2 B/particle there),
  10.4 / 20.9 GiB of host, measured peaks 36.61 GiB (BFC, preallocated 0.95) /
  36.53 GiB (``cuda_async``; the BFC arena refused T = 16's 25.86 GiB block beside
  the outputs), each the resident 8.1-8.3 GiB + temporaries + outputs to the MiB.

The four compute the same forward bit for bit (the same expressions in the
same order). Their gradients agree to round-off, NOT bitwise: a checkpoint
regroups the cotangent sums of a value used on both sides of it, ``"nested"`` sums
a scan constant's cotangent per segment and then over segments, and XLA fuses
the recomputed forward with the reverse differently (on CPU it contracts a
multiply and an add into one FMA within a fusion). Measured on the direct sum
(CPU, N = 64, 4-6 steps): 1.5e-15 of the largest component in float64, 2.7e-7 in
float32. The start force (``acceleration=None``) is recomputed too, as the
first unit of the reverse loop: its residuals -- one whole force's -- are not
held through the reverse pass, and its zero / iota fills are not shared with its
forward (XLA's CSE merges such operand-free instructions across one computation;
:func:`_adjoint_rollout`).

A ``num_steps`` the inner length does not divide gets a SHORTER LAST SEGMENT
(``num_steps % inner_steps`` steps, checkpointed the same way) rather than a
refusal: the horizon is the physics' choice, not the checkpointing's. The cost is
a second trace of the step body (the tail's scan), which on the fused lane's
interpret-mode CPU path is minutes of compile; pick an ``inner_steps`` that
divides ``num_steps`` to avoid it.

THE FORWARD OF A GRADIENT PROGRAM is the forward-only rollout's to round-off,
not always bitwise: a plain scan's forward also writes every residual, and XLA
fuses it differently (direct sum, CPU: up to 62 of 192 elements of one array
moved by an ulp). A bitwise comparison with ``strict_run_v2`` is a claim about
the jitted forward, not about the primal of a ``value_and_grad``.

HOST OFFLOAD (``"offload"``) changes WHERE ``"nested"``'s residuals live, not what
is stored: the outer carries are the residual ``starts`` of
:func:`_adjoint_rollout`'s forward (``rollout_fwd``) and the per-step residuals the
stack a segment's replay saves in the reverse pass, and both are moved by explicit
``jax.device_put`` s between ``jax.memory.Space.Device`` and ``Space.Host``. XLA's
host offloader keeps the stacks in host buffers (``S(5)`` in the GPU program,
``host_temp_size_in_bytes`` in ``memory_analysis``) and streams one slice per
iteration. On CPU the two spaces are views of the same RAM: the program and the
arithmetic are the same, nothing is moved.

THE MASSES are an argument, and must stay one up to the caller's ``jax.jit``: a
closed-over array is a constant of the compiled program, which XLA compiles
differently (``tests/integration/strict/test_strict_runners_on_provider.py``
records one float32 rounding moved at the third step that way).
:func:`value_and_grad_checked` jits with every array an argument.

THE VERDICT. A gradient through a step whose capacity verdict failed is the
gradient of a truncated force: a plausible wrong number. The rollout cannot raise
inside a trace, so it returns the folded aux and the caller checks it on the host
(:func:`rollout_ok`, :func:`check_rollout`), or lets
:func:`value_and_grad_checked` refuse the gradient for it.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Any, NamedTuple, Optional, Union

import jax
import jax.numpy as jnp
import numpy as np
from beartype.typing import Callable
from jax.custom_derivatives import CustomVJPPrimal, SymbolicZero
from jaxtyping import Array

from .fmm_state import check_drift_order, drift_positions, kick_velocities
from .fused_topology import (
    GRAD_FAIL_MASK,
    OVERFLOW_FAIL_MASK,
    ForceParams,
    StepParams,
    grad_ok,
    overflow_ok,
)
from .reference import direct_sum

__all__ = [
    "CHECKPOINT_MODES",
    "RolloutResult",
    "RolloutVerdictError",
    "check_rollout",
    "differentiable_respa_rollout",
    "differentiable_rollout",
    "direct_sum_step_fn",
    "make_near_far_respa_fns",
    "respa_step",
    "rollout_ok",
    "value_and_grad_checked",
]

#: what ``differentiable_rollout(checkpoint=...)`` accepts
CHECKPOINT_MODES = (None, "step", "nested", "offload")


class RolloutResult(NamedTuple):
    """The state after a rollout, and the folded step aux.

    Attributes
    ----------
    positions : Array
        ``[N, 3]`` final positions.
    velocities : Array
        ``[N, 3]`` final velocities.
    acceleration : Array
        ``[N, 3]`` TOTAL acceleration at the final positions (the step's force
        plus the external field): what the next rollout starts from
        (``acceleration=``) to continue this one bitwise.
    aux : Any
        The last step's aux. For the fused provider ``(f_b, bits, needs)``, the
        overflow bits OR-ed over every step (:func:`rollout_ok`); ``None`` for a
        step without one (the direct sum). Passed with ``acceleration`` it
        continues the rollout.
    """

    positions: Array
    velocities: Array
    acceleration: Array
    aux: Any


class RolloutVerdictError(RuntimeError):
    """A gradient (or state) computed on a rollout whose capacity verdict failed."""


# --------------------------------------------------------------------------
# The rollout.
# --------------------------------------------------------------------------


def _field_reads_velocities(
    external_fn: Callable[..., Array],
    external_args: Any,
    positions: Array,
) -> bool:
    """Whether the field may read the velocity rows it is handed.

    Traces ``external_fn`` once more (``jax.make_jaxpr``) on abstract
    ``[N, 2, 3]`` rows and looks at every equation that consumes them: a
    ``slice`` confined to the position row (``state[:, 0]``, the halo fields'
    pattern) reads no velocity; anything else -- another slice, a gather, a
    nested call that takes the rows whole -- counts as reading them. Conservative:
    a field it cannot see into is said to read them.

    WHY. ``strict_run_v2``'s field takes ``[N, 2, 3]`` rows of position and
    velocity. Inside a checkpointed step the reverse pass's recompute rebuilds
    those rows, and rebuilding them needs the step's velocities, so a field that
    reads only positions -- every galaxy halo -- still made the velocities a
    per-step residual (+12 B/particle in float32; measured with a harmonic field
    whose constant is differentiated). A field that reads no velocity gets zero
    velocity rows instead: the same output, bit for bit, and nothing saved for
    them.

    Parameters
    ----------
    external_fn : Callable[..., Array]
        The field.
    external_args : Any
        Its parameters, or ``None``.
    positions : Array
        ``[N, 3]`` positions: the rows' shape and dtype.

    Returns
    -------
    bool
        ``False`` when every use of the rows is a slice of the position row.
    """
    n = positions.shape[0]
    rows = jax.ShapeDtypeStruct((n, 2, 3), positions.dtype)

    def field_of(rows_in: Array) -> Array:
        if external_args is None:
            return external_fn(rows_in)
        return external_fn(rows_in, external_args)

    jaxpr = jax.make_jaxpr(field_of)(rows).jaxpr
    rows_var = jaxpr.invars[0]
    if any(v is rows_var for v in jaxpr.outvars):
        return True
    for eqn in jaxpr.eqns:
        if not any(v is rows_var for v in eqn.invars):
            continue
        if eqn.primitive.name != "slice":
            return True
        start, limit = eqn.params["start_indices"], eqn.params["limit_indices"]
        if not (int(start[1]) == 0 and int(limit[1]) <= 1):
            return True
    return False


def _external_acceleration(
    external_fn: Optional[Callable[..., Array]],
    external_args: Any,
    positions: Array,
    velocities: Array,
) -> Optional[Array]:
    """The external field at ``positions``, as ``strict_run_v2`` calls it.

    Parameters
    ----------
    external_fn : Optional[Callable[..., Array]]
        ``external_fn(state)`` or, with ``external_args``,
        ``external_fn(state, external_args)``; ``state`` is ``[N, 2, 3]`` (rows
        of position and velocity). ``None``: no field.
    external_args : Any
        The field's parameters (a pytree; arrays are differentiable), or ``None``.
    positions : Array
        ``[N, 3]`` positions (the step's drifted ones).
    velocities : Array
        ``[N, 3]`` velocities (the step's starting ones: the field sees the
        state ``strict_run_v2`` hands it, drifted positions beside unkicked
        velocities), or zeros for a field that does not read them
        (:func:`_field_reads_velocities`).

    Returns
    -------
    Optional[Array]
        ``[N, 3]`` in the positions' dtype, or ``None`` without a field.
    """
    if external_fn is None:
        return None
    state_rows = jnp.stack([positions, velocities], axis=1)
    field = (
        external_fn(state_rows)
        if external_args is None
        else external_fn(state_rows, external_args)
    )
    return jnp.asarray(field, dtype=positions.dtype)


class _StepConsts:
    """The step's constants, split into the differentiated and the static.

    A step reads the masses, ``dt``, the force's ``params`` and the field's
    ``external_args``. The adjoint (:func:`_adjoint_rollout`) is a ``custom_vjp``,
    which differentiates its explicit inputs only, so the arrays are passed to it
    (:attr:`dynamic`) and the Python numbers are kept static: a literal of the
    program, as before (the provider's static-parameter program).

    Parameters
    ----------
    static : tuple
        ``(masses, dt, leaves, treedef, traced)``: the masses, ``dt`` (an array,
        or ``(value, dtype)`` for a Python number), the flattened
        ``(params, external_args)`` and which leaves are arrays.
    """

    def __init__(self, static: tuple) -> None:
        self._masses, self._dt, self._leaves, self._treedef, self._traced = static

    @classmethod
    def split(
        cls, masses: Array, dt: Any, dtype: Any, params: Any, external_args: Any
    ) -> "_StepConsts":
        """Split the step's constants.

        Parameters
        ----------
        masses : Array
            ``[N]`` masses (always passed: they are differentiated).
        dt : Any
            The timestep as given: a Python number stays a literal, an array is
            passed (in the state's dtype).
        dtype : Any
            The state's dtype.
        params : Any
            The force's parameters (a pytree, or ``None``).
        external_args : Any
            The field's parameters (a pytree, or ``None``).

        Returns
        -------
        _StepConsts
            The split.
        """
        leaves, treedef = jax.tree_util.tree_flatten((params, external_args))
        traced = tuple(not isinstance(leaf, Real) for leaf in leaves)
        dt_static = isinstance(dt, Real)
        return cls(
            (
                masses,
                (float(dt), dtype) if dt_static else jnp.asarray(dt, dtype=dtype),
                leaves,
                treedef,
                traced,
            )
        )

    @property
    def dt_traced(self) -> bool:
        """Whether ``dt`` is an array (its cotangent needs ``v`` and ``a``)."""
        return not isinstance(self._dt, tuple)

    @property
    def dynamic(self) -> tuple:
        """``(masses, dt or None, array leaves)``: the differentiated inputs."""
        return (
            self._masses,
            self._dt if self.dt_traced else None,
            tuple(leaf for leaf, t in zip(self._leaves, self._traced) if t),
        )

    def join(self, dynamic: tuple) -> tuple:
        """``(masses, dt, params, external_args)`` from :attr:`dynamic`'s values.

        Parameters
        ----------
        dynamic : tuple
            A tuple of :attr:`dynamic`'s structure (the custom_vjp's tracers).

        Returns
        -------
        tuple
            The constants a step reads.
        """
        masses, dt, traced_leaves = dynamic
        it = iter(traced_leaves)
        leaves = [
            next(it) if t else leaf for leaf, t in zip(self._leaves, self._traced)
        ]
        params, external_args = jax.tree_util.tree_unflatten(self._treedef, leaves)
        if dt is None:
            # a Python dt: a literal of the program, cast as strict_run_v2 casts it
            dt = jnp.asarray(self._dt[0], dtype=self._dt[1])
        return masses, dt, params, external_args


def _adjoint_rollout(
    force: Callable[..., tuple],
    drift: Callable[..., Array],
    force_and_kick: Callable[..., tuple],
    carry: tuple,
    consts: tuple,
    num_steps: int,
    inner: Optional[int],
    keep_va: bool,
    offload: bool = False,
) -> tuple:
    """``num_steps`` steps with a hand-written reverse pass (``"step"``, ``"nested"``).

    The forward is a plain ``lax.scan`` of ``drift`` then ``force_and_kick``,
    after the start force when ``carry``'s acceleration is ``None``. The reverse
    is a ``custom_vjp``: a reverse loop whose body recomputes one step's force at
    its stored drifted positions under ``jax.vjp`` and pulls the carry's
    cotangent through it, the drift transposed by hand (it is linear in
    ``(x, v, a)``). What is stored is what the checkpointed scan stored -- per
    step the drifted positions and the aux (plus ``v`` and ``a`` with
    ``keep_va``); under ``inner`` (``"nested"``) one carry per segment, the
    segment recomputed in the reverse pass storing its steps.

    WHY NOT ``jax.checkpoint`` IN A SCAN. Reverse mode of a ``lax.scan`` hoists
    the loop-invariant part of the forward body out of the loop
    (``_scan_partial_eval``'s "hoist loop-invariant residuals"): everything in a
    force that depends on no carry -- every ``jnp.zeros`` / ``full`` / ``iota``
    fill of the tree, the walk, the lists and the expansion tables -- is
    computed once before the loop and stays alive through the forward scan.
    Here the forward scan is bound with every input known, so nothing is
    partially evaluated and nothing hoisted.

    WHY THE START FORCE'S REVERSE IS AN ITERATION OF THE REVERSE LOOP. XLA's CSE
    merges instructions without operands -- the same ``broadcast`` of a zero,
    the same ``iota`` -- across one computation, and a ``jax.checkpoint``'s
    optimisation barrier only fences instructions WITH operands. A start force
    and its recompute in the same computation (``jax.checkpoint`` at the top
    level, or a reverse after a forward) therefore share every such fill, which
    then lives from the forward to the end of the reverse pass, through every
    loop in between. So the start force's reverse runs in the reverse loop, in a
    ``lax.cond`` branch (its own computation) selected on the loop index, and a
    rollout of one step still has a loop of two iterations (XLA inlines a loop
    of one, and folds a condition on a constant).

    The aux is threaded and returned, not differentiated (the provider's f_b is
    gradient-stopped, its bits and needs are integers). A step function must not
    close over values being differentiated (pass them as ``params``): a
    ``custom_vjp`` rejects that.

    THE AUX GUARD. A loss that reads a floating aux leaf differentiably would get
    no gradient through it here -- a plausible, wrong number (the production
    runner's gradient chain did, session 2: the last self-gravity it carried in
    the aux). So the rule is defined with ``symbolic_zeros=True`` and the reverse
    REFUSES, when the reverse pass is traced, an aux cotangent that is not a
    symbolic zero (:func:`_refuse_aux_cotangent`): before anything compiles. It
    returns symbolic zeros for the aux input, so a rollout continuing another's
    aux (a chain of segments) gives that one's aux a symbolic zero, not a
    false alarm. The INPUT side (a floating aux leaf that depends on a
    differentiated value, whose tangent is dropped) is not refused: JAX gives
    every floating output of a ``custom_vjp`` a tangent, so a chained rollout's
    aux input looks the same as a differentiated one at trace time.

    Parameters
    ----------
    force : Callable[..., tuple]
        ``force(x, v, aux, consts) -> (a, aux)``: the start force.
    drift : Callable[..., Array]
        ``drift(x, v, a, consts) -> x``.
    force_and_kick : Callable[..., tuple]
        ``force_and_kick(x, v, a, aux, consts) -> (v, a, aux)`` at drifted ``x``.
    carry : tuple
        ``(x, v, a, aux)`` at the start; ``a = None``: the start force
        ``force(x, v, aux)`` is computed first (and differentiated).
    consts : tuple
        The differentiated constants (:attr:`_StepConsts.dynamic`).
    num_steps : int
        Steps, ``>= 1``.
    inner : Optional[int]
        ``None`` (``"step"``) or the segment length (``"nested"``).
    keep_va : bool
        Store ``v`` and ``a`` per step (a traced ``dt``, a field that reads the
        velocities).
    offload : bool
        With ``inner`` (``"offload"``): keep the segments' start carries and a
        replayed segment's per-step residuals in host memory, each brought back
        when the reverse loop reads it.

    Returns
    -------
    tuple
        ``(x, v, a, aux)`` after ``num_steps`` steps.
    """
    with_start = carry[2] is None

    def one(carry_in: tuple, c: tuple) -> tuple:
        x, v, a, aux_in = carry_in
        x = drift(x, v, a, c)
        v_new, a_new, aux_out = force_and_kick(x, v, a, aux_in, c)
        saved = (x, aux_in) + ((v, a) if keep_va else ())
        return (x, v_new, a_new, aux_out), saved

    def run(carry_in: tuple, c: tuple, length: int) -> tuple:
        return jax.lax.scan(
            lambda cr, _: (one(cr, c)[0], None), carry_in, None, length
        )[0]

    def to_space(tree: Any, space: Any) -> Any:
        # an explicit transfer between device and host memory ("offload")
        return jax.tree_util.tree_map(lambda leaf: jax.device_put(leaf, space), tree)

    def stored(tree: Any) -> Any:
        # what the forward (or a segment's replay) stores: on the host under
        # "offload", as is otherwise
        return to_space(tree, jax.memory.Space.Host) if offload else tree

    def loaded(tree: Any) -> Any:
        # a stored value, back on the device where the reverse reads it
        return to_space(tree, jax.memory.Space.Device) if offload else tree

    def run_saving(carry_in: tuple, c: tuple, length: int) -> tuple:
        if not offload:
            return jax.lax.scan(lambda cr, _: one(cr, c), carry_in, None, length)

        def body(cr: tuple, _: Any) -> tuple:
            cr, saved = one(cr, c)
            return cr, stored(saved)

        return jax.lax.scan(body, carry_in, None, length)

    def start(carry_in: tuple, c: tuple) -> tuple:
        x, v, _, aux_in = carry_in
        a, aux_out = force(x, v, aux_in, c)
        return x, v, a, aux_out

    def add(tree_a: Any, tree_b: Any) -> Any:
        return jax.tree_util.tree_map(jnp.add, tree_a, tree_b)

    def step_back(ct: tuple, saved_k: tuple, c: tuple) -> tuple:
        # one step's reverse: ct = (x_bar, v_bar, a_bar) after it, returned
        # before it, with the step's cotangent of the constants
        x_bar, v_bar, a_bar = ct
        x, aux_in = saved_k[:2]
        v, a = saved_k[2:] if keep_va else (jnp.zeros_like(x), jnp.zeros_like(x))

        def kick(x_: Array, v_: Array, a_: Array, c_: tuple) -> tuple:
            v_new, a_new, _ = force_and_kick(x_, v_, a_, aux_in, c_)
            return v_new, a_new

        _, pull = jax.vjp(kick, x, v, a, c)
        gx, gv, ga, gc = pull((v_bar, a_bar))
        x_bar = x_bar + gx
        # the drift's transpose: linear in (x, v, a), so x passes through and
        # (v, a) need no value unless dt is an array (then they are stored)
        _, pull_drift = jax.vjp(lambda v_, a_, c_: drift(x, v_, a_, c_), v, a, c)
        dv, da, dc = pull_drift(x_bar)
        return (x_bar, gv + dv, ga + da), add(gc, dc)

    def start_back(ct: tuple, start_in: tuple, c: tuple) -> tuple:
        # the start force's reverse: a_bar is consumed, x_bar (and v_bar, for a
        # field that reads the velocities) get its pull
        x_bar, v_bar, a_bar = ct
        x0, v0, aux0 = start_in

        def accel(x_: Array, v_: Array, c_: tuple) -> Array:
            return force(x_, v_, aux0, c_)[0]

        _, pull = jax.vjp(accel, x0, v0, c)
        gx, gv, gc = pull(a_bar)
        return (x_bar + gx, v_bar + gv, jnp.zeros_like(a_bar)), gc

    def steps_back(ct: tuple, saved: tuple, c: tuple, length: int) -> tuple:
        # the reverse of `length` stored steps, inside one unit's branch
        def body(state: tuple, saved_k: tuple) -> tuple:
            ct_k, c_bar = state
            ct_k, gc = step_back(ct_k, loaded(saved_k), c)
            return (ct_k, add(c_bar, gc)), None

        zero_c = jax.tree_util.tree_map(jnp.zeros_like, c)
        (ct, c_bar), _ = jax.lax.scan(
            body, (ct, zero_c), saved, length=length, reverse=True
        )
        return ct, c_bar

    def first_back(ct: tuple, start_in: Optional[tuple], c: tuple) -> tuple:
        # unit 0 of every reverse loop: the start force's reverse, or nothing
        if start_in is None:
            return ct, jax.tree_util.tree_map(jnp.zeros_like, c)
        return start_back(ct, start_in, c)

    def reverse_loop(ct: tuple, units: int, branch: Callable, c: tuple) -> tuple:
        # the reverse pass as ONE loop over `units + 1` units, unit 0 last; each
        # unit's reverse is `branch(ct, u)`, a `lax.cond` / `lax.switch` on the
        # loop index, so every force's reverse is a computation of its own and a
        # one-step rollout still has a loop of two iterations (the docstring)
        zero_c = jax.tree_util.tree_map(jnp.zeros_like, c)

        def body(state: tuple, u: Array) -> tuple:
            ct_u, c_bar = state
            ct_u, gc = branch(ct_u, u)
            return (ct_u, add(c_bar, gc)), None

        (ct, c_bar), _ = jax.lax.scan(
            body, (ct, zero_c), jnp.arange(units + 1, dtype=jnp.int32), reverse=True
        )
        return ct, c_bar

    def index(tree: Any, i: Array) -> Any:
        return jax.tree_util.tree_map(
            lambda leaf: jax.lax.dynamic_index_in_dim(leaf, i, keepdims=False), tree
        )

    outer, tail = (0, 0) if inner is None else divmod(num_steps, inner)

    @jax.custom_vjp
    def rollout(carry_in: tuple, c: tuple) -> tuple:
        if with_start:
            carry_in = start(carry_in, c)
        return run(carry_in, c, num_steps)

    def rollout_fwd(carry_in: tuple, c: tuple) -> tuple:
        # symbolic_zeros=True: every input leaf comes as a CustomVJPPrimal
        carry_in, c = jax.tree_util.tree_map(
            lambda leaf: leaf.value,
            (carry_in, c),
            is_leaf=lambda leaf: isinstance(leaf, CustomVJPPrimal),
        )
        x0, v0, _, aux0 = carry_in
        # the start force's inputs: x0 is an input of the program anyway; v0
        # only where the field reads it
        start_in = (x0, v0 if keep_va else None, aux0) if with_start else None
        if with_start:
            carry_in = start(carry_in, c)
        if inner is None:
            out, saved = run_saving(carry_in, c, num_steps)
            return out, (saved, start_in, c)

        def segment(cr: tuple, _: Any) -> tuple:
            return run(cr, c, inner), stored(cr)

        out, starts = jax.lax.scan(segment, carry_in, None, outer)
        tail_start = None
        if tail:
            # the remainder segment's start: one more stored carry
            tail_start = stored(out)
            out = run(out, c, tail)
        return out, (starts, tail_start, start_in, c)

    def rollout_bwd(res: tuple, ct_out: tuple) -> tuple:
        _refuse_aux_cotangent(ct_out[3], mode)
        # symbolic_zeros=True: an output the loss does not read comes as a
        # SymbolicZero; the reverse loop reads all three, instantiated as before
        ct = tuple(_instantiated(leaf) for leaf in ct_out[:3])
        if inner is None:
            saved, start_in, c = res
            start_in = _start_inputs(start_in)

            def unit(ct_u: tuple, u: Array) -> tuple:
                # u = 0: the start force (or nothing); u = k + 1: step k
                saved_k = index(saved, jnp.maximum(u - 1, 0))
                return jax.lax.cond(
                    u == 0,
                    lambda: first_back(ct_u, start_in, c),
                    lambda: step_back(ct_u, saved_k, c),
                )

            ct, c_bar = reverse_loop(ct, num_steps, unit, c)
        else:
            starts, tail_start, start_in, c = res
            start_in = _start_inputs(start_in)

            def segment_back(ct_u: tuple, start_s: tuple, length: int) -> tuple:
                _, saved_s = run_saving(start_s, c, length)
                return steps_back(ct_u, saved_s, c, length)

            def unit(ct_u: tuple, u: Array) -> tuple:
                # u = 0: the start force (or nothing); u = j + 1: segment j;
                # u = outer + 1: the remainder segment
                start_j = loaded(index(starts, jnp.clip(u - 1, 0, outer - 1)))
                branches = [
                    lambda: first_back(ct_u, start_in, c),
                    lambda: segment_back(ct_u, start_j, inner),
                ]
                if tail:
                    branches.append(
                        lambda: segment_back(ct_u, loaded(tail_start), tail)
                    )
                which = jnp.where(u == 0, 0, jnp.where(u <= outer, 1, 2))
                return jax.lax.switch(which, branches)

            ct, c_bar = reverse_loop(ct, outer + (1 if tail else 0), unit, c)
        # the aux carries no gradient; a computed start acceleration is no input
        return ((ct[0], ct[1], None if with_start else ct[2], None), c_bar)

    def _start_inputs(start_in: Optional[tuple]) -> Optional[tuple]:
        if start_in is None:
            return None
        x0, v0, aux0 = start_in
        return x0, (jnp.zeros_like(x0) if v0 is None else v0), aux0

    mode = "step" if inner is None else ("offload" if offload else "nested")
    rollout.defvjp(rollout_fwd, rollout_bwd, symbolic_zeros=True)
    return rollout(carry, consts)


def _instantiated(cotangent: Any) -> Any:
    """A cotangent as an array: a :class:`SymbolicZero` becomes zeros of its type.

    Parameters
    ----------
    cotangent : Any
        An array or a ``SymbolicZero``.

    Returns
    -------
    Any
        The array, or ``zeros(shape, dtype)``.
    """
    if isinstance(cotangent, SymbolicZero):
        return jnp.zeros(cotangent.shape, cotangent.dtype)
    return cotangent


def _refuse_aux_cotangent(ct_aux: Any, mode: str) -> None:
    """Raise if the loss reads a floating aux leaf of the rollout differentiably.

    Called by :func:`_adjoint_rollout`'s reverse rule while the reverse pass is
    TRACED: a leaf whose cotangent is not a symbolic zero has a derivative the
    hand-written reverse would drop.

    Parameters
    ----------
    ct_aux : Any
        The cotangent of the rollout's output aux (a pytree, ``SymbolicZero``
        leaves where nothing reads it).
    mode : str
        The checkpoint mode, for the message.

    Raises
    ------
    ValueError
        If a floating leaf's cotangent is not a symbolic zero.
    """
    leaves = jax.tree_util.tree_leaves_with_path(
        ct_aux, is_leaf=lambda leaf: isinstance(leaf, SymbolicZero)
    )
    read = [
        jax.tree_util.keystr(path)
        for path, leaf in leaves
        if not isinstance(leaf, SymbolicZero)
        and jnp.issubdtype(getattr(leaf, "dtype", np.int32), jnp.inexact)
    ]
    if read:
        raise ValueError(
            f"differentiable_rollout(checkpoint={mode!r}): the gradient reads the "
            f"rollout's aux (leaves aux{', aux'.join(read)} get a cotangent), but "
            "this mode's reverse does not differentiate the aux, so that part of "
            "the gradient would be silently zero. Carry a differentiated value in "
            "the state or in `params`, use checkpoint=None (a plain scan "
            "differentiates the aux), or keep the aux leaf as a value and take its "
            "tangent from a recompute outside the rollout "
            "(`jaccpot.production_grad._keep_value`)."
        )


def differentiable_rollout(
    step_fn: Callable[..., tuple[Any, Any]],
    positions: Array,
    velocities: Array,
    masses: Array,
    dt: Union[float, Array],
    num_steps: int,
    *,
    params: Optional[Union[ForceParams, StepParams, Any]] = None,
    aux: Any = None,
    acceleration: Optional[Array] = None,
    external_fn: Optional[Callable[..., Array]] = None,
    external_args: Any = None,
    checkpoint: Optional[str] = "step",
    inner_steps: Optional[int] = None,
    start_aux: Optional[Callable[[Any, Any], Any]] = None,
    ad_mode: Optional[str] = None,
    drift_order: str = "summed",
) -> RolloutResult:
    """``num_steps`` velocity-Verlet steps over ``step_fn``, differentiably.

    Each step is the production particle carry's, expression for expression::

        x = x + dt * (v + (0.5 * dt) * a)   # drift_order="summed" (the default)
        a_new, aux = step_fn(x, masses, params, aux)
        a_new = a_new + external_fn(stack([x, v]), external_args)   # if a field
        v = v + 0.5 * (a + a_new) * dt

    so over :meth:`FusedForceProvider.step <jaccpot.FusedForceProvider.step>`,
    under ``jax.jit`` with the masses an argument, the trajectory is
    ``strict_run_v2(carry="particles")``'s bit for bit (same start acceleration;
    ``tests/integration/strict/test_grad_rollout_on_provider.py``). The rollout is
    pure -- no host sync, no donation, no retry -- so it is differentiable in
    ``positions``, ``velocities``, ``masses``, ``dt``, ``params``,
    ``external_args`` and ``acceleration`` as far as ``step_fn`` and the field are.

    Parameters
    ----------
    step_fn : Callable[..., tuple[Any, Any]]
        ``step_fn(positions [N, 3], masses [N], params, aux) -> (acc [N, 3],
        aux)``. Called with ``aux`` as given for the first force, then with the
        aux it returned; the aux's pytree structure must not change after the
        first call (a scan carries it). The provider's ``step`` returns
        ``(f_b, bits, needs)``; a direct sum ``None``.
    positions : Array
        ``[N, 3]`` start positions.
    velocities : Array
        ``[N, 3]`` start velocities, same dtype.
    masses : Array
        ``[N]`` masses. A scan constant: stored once, never per step.
    dt : Union[float, Array]
        Timestep. A Python float is a literal of the program, an array a traced
        (differentiable) argument; either is cast to the positions' dtype, as
        ``strict_run_v2`` casts it.
    num_steps : int
        Steps, ``>= 1``. Static.
    params : Optional[Union[ForceParams, StepParams, Any]]
        Passed to every ``step_fn`` call unchanged (the provider's
        ``ForceParams``: traced ``G`` and ``eps2``). ``None``: the force's own.
    aux : Any
        The aux of the FIRST force call. With ``acceleration=None`` that is the
        start force's input: ``None``, or the provider's ``(f_b, None, None)``
        seed under ``mac_type='dehnen_error'``. With ``acceleration`` given it is
        the aux that came with it (a previous rollout's ``RolloutResult.aux``),
        in the structure ``step_fn`` returns. Under ``"step"``, ``"nested"`` and
        ``"offload"`` the aux is NOT differentiated, in or out: a gradient that
        reads a floating leaf of the returned aux is refused when it is traced
        (``ValueError``); a floating leaf passed in that depends on a
        differentiated value gets no gradient, silently (stop its gradient, or
        pass the value in the state or ``params``). ``checkpoint=None``
        differentiates both.
    acceleration : Optional[Array]
        ``[N, 3]`` TOTAL acceleration at the start positions (force plus field).
        ``None``: computed here, ``step_fn`` at ``positions`` plus the field, so
        it is part of the differentiated function. Given, it is an input: the
        gradient flows into it, not through how it was computed.
    external_fn : Optional[Callable[..., Array]]
        ``strict_run_v2``'s external field: ``external_fn(state)`` or, with
        ``external_args``, ``external_fn(state, external_args)``, with ``state``
        ``[N, 2, 3]`` (the drifted positions beside the unkicked velocities),
        returning ``[N, 3]``; added to the step's acceleration. ``None``: none.
    external_args : Any
        The field's parameters (any pytree; arrays differentiable).
    checkpoint : Optional[str]
        ``None`` (plain scan), ``"step"`` (default), ``"nested"``, or
        ``"offload"`` (``"nested"`` with what it stores in pinned host memory):
        what the reverse pass stores and where (module docstring). Static.
    inner_steps : Optional[int]
        ``"nested"`` / ``"offload"`` only: steps per segment, ``>= 1``; ``None`` takes
        ``round(sqrt(num_steps))``. Clamped to ``num_steps``. A remainder runs
        as a shorter last segment. Static.
    start_aux : Optional[Callable[[Any, Any], Any]]
        With ``acceleration=None`` only: ``start_aux(aux_in, aux_out) -> aux``,
        the aux the FIRST step gets, from the start force's input aux (``aux``)
        and the aux it returned; in ``step_fn``'s output structure. The
        production runner's caps-only retry (``"seed_kept"``) starts its first
        step from the start force's seed again, not from its f_b
        (:meth:`GradientPlan.rollout <jaccpot.production_grad.GradientPlan.rollout>`
        with ``start_force="adjoint"``). Not differentiated (the aux never is
        under ``"step"`` / ``"nested"`` / ``"offload"``). ``None``: the start
        force's own aux (the program is the one without the argument).
    ad_mode : Optional[str]
        ``"reverse"`` (for ``jax.grad`` / ``jax.vjp``) or ``"forward"`` (for
        ``jax.jvp``, ``jax.jacfwd``, ``jax.linearize``); ``None`` takes the
        enclosing :func:`~jaccpot.runtime.grad_options.ad_mode_override`, then
        ``JACCPOT_GRAD_AD_MODE``, then ``"reverse"``. Forward mode traces
        ``step_fn`` with the gradient lane's ``custom_jvp`` seams installed and
        runs the plain scan (``checkpoint=None``): a jvp through a scan stores
        no residual, so its memory is flat in ``num_steps``. ``checkpoint`` must
        then be ``None`` or ``"step"`` (the default, which in forward mode means
        the same plain scan); ``"nested"`` and ``"offload"`` (reverse-pass
        storage schedules) are refused. Static.
    drift_order : str
        The drift's evaluation order (:data:`~jaccpot.runtime.fmm_state.DRIFT_ORDERS`,
        static): ``"summed"`` (the default since A3) or ``"legacy"`` (the
        expression before A3): the production carry's under the same setting.

    Returns
    -------
    RolloutResult
        ``(positions, velocities, acceleration, aux)`` after ``num_steps``
        steps. Check ``aux`` on the host (:func:`check_rollout`) before trusting
        the state or a gradient of it.

    Raises
    ------
    ValueError
        If ``num_steps`` or ``inner_steps`` is not a positive int, ``checkpoint``
        is not one of :data:`CHECKPOINT_MODES`, ``inner_steps`` comes without
        ``checkpoint="nested"`` or ``"offload"``, ``external_args`` without
        ``external_fn``, ``start_aux`` with an ``acceleration``, the arrays'
        shapes or the state's dtypes disagree, or ``ad_mode="forward"`` comes
        with ``checkpoint="nested"`` / ``"offload"``.
    """
    from .grad_options import ad_mode_override, resolve_ad_mode

    check_drift_order(drift_order)
    if resolve_ad_mode(ad_mode) == "forward":
        if checkpoint not in (None, "step"):
            raise ValueError(
                f"checkpoint={checkpoint!r} is a reverse-pass storage schedule; "
                "ad_mode='forward' stores no residuals (a plain scan): use "
                "checkpoint=None"
            )
        with ad_mode_override("forward"):
            return _rollout(
                step_fn,
                positions,
                velocities,
                masses,
                dt,
                num_steps,
                params=params,
                aux=aux,
                acceleration=acceleration,
                external_fn=external_fn,
                external_args=external_args,
                checkpoint=None,
                inner_steps=inner_steps,
                start_aux=start_aux,
                drift_order=drift_order,
            )
    return _rollout(
        step_fn,
        positions,
        velocities,
        masses,
        dt,
        num_steps,
        params=params,
        aux=aux,
        acceleration=acceleration,
        external_fn=external_fn,
        external_args=external_args,
        checkpoint=checkpoint,
        inner_steps=inner_steps,
        start_aux=start_aux,
        drift_order=drift_order,
    )


def _rollout(
    step_fn: Callable[..., tuple[Any, Any]],
    positions: Array,
    velocities: Array,
    masses: Array,
    dt: Union[float, Array],
    num_steps: int,
    *,
    params: Any,
    aux: Any,
    acceleration: Optional[Array],
    external_fn: Optional[Callable[..., Array]],
    external_args: Any,
    checkpoint: Optional[str],
    inner_steps: Optional[int],
    start_aux: Optional[Callable[[Any, Any], Any]],
    drift_order: str = "summed",
) -> RolloutResult:
    """:func:`differentiable_rollout` in the mode installed (its arguments).

    Parameters
    ----------
    step_fn : Callable[..., tuple[Any, Any]]
        As :func:`differentiable_rollout`.
    positions : Array
        As :func:`differentiable_rollout`.
    velocities : Array
        As :func:`differentiable_rollout`.
    masses : Array
        As :func:`differentiable_rollout`.
    dt : Union[float, Array]
        As :func:`differentiable_rollout`.
    num_steps : int
        As :func:`differentiable_rollout`.
    params : Any
        As :func:`differentiable_rollout`.
    aux : Any
        As :func:`differentiable_rollout`.
    acceleration : Optional[Array]
        As :func:`differentiable_rollout`.
    external_fn : Optional[Callable[..., Array]]
        As :func:`differentiable_rollout`.
    external_args : Any
        As :func:`differentiable_rollout`.
    checkpoint : Optional[str]
        As :func:`differentiable_rollout`.
    inner_steps : Optional[int]
        As :func:`differentiable_rollout`.
    start_aux : Optional[Callable[[Any, Any], Any]]
        As :func:`differentiable_rollout`.
    drift_order : str
        As :func:`differentiable_rollout`.

    Returns
    -------
    RolloutResult
        As :func:`differentiable_rollout`.

    Raises
    ------
    ValueError
        As :func:`differentiable_rollout`.
    """
    if isinstance(num_steps, bool) or not isinstance(num_steps, (int, np.integer)):
        raise ValueError(f"num_steps must be a Python int, got {num_steps!r}")
    num_steps = int(num_steps)
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    if checkpoint not in CHECKPOINT_MODES:
        raise ValueError(
            f"checkpoint must be one of {CHECKPOINT_MODES}, got {checkpoint!r}"
        )
    if inner_steps is not None:
        if checkpoint not in ("nested", "offload"):
            raise ValueError("inner_steps needs checkpoint='nested' or 'offload'")
        if isinstance(inner_steps, bool) or not isinstance(
            inner_steps, (int, np.integer)
        ):
            raise ValueError(f"inner_steps must be a Python int, got {inner_steps!r}")
        if int(inner_steps) < 1:
            raise ValueError(f"inner_steps must be >= 1, got {inner_steps}")
    if external_args is not None and external_fn is None:
        raise ValueError("external_args needs an external_fn(state, external_args)")
    if start_aux is not None and acceleration is not None:
        raise ValueError(
            "start_aux needs acceleration=None (it maps the start force's aux)"
        )
    positions = jnp.asarray(positions)
    velocities = jnp.asarray(velocities)
    masses = jnp.asarray(masses)
    n = int(positions.shape[0]) if positions.ndim == 2 else -1
    if positions.shape != (n, 3) or velocities.shape != (n, 3):
        raise ValueError(
            "positions and velocities must both be [N, 3], got "
            f"{tuple(positions.shape)} and {tuple(velocities.shape)}"
        )
    if velocities.dtype != positions.dtype:
        raise ValueError(
            f"velocities are {velocities.dtype}, positions {positions.dtype}: the "
            "state has one dtype"
        )
    if masses.shape != (n,):
        raise ValueError(f"masses must be [{n}], got {tuple(masses.shape)}")
    if acceleration is not None and jnp.shape(acceleration) != (n, 3):
        raise ValueError(
            f"acceleration must be [{n}, 3], got {tuple(jnp.shape(acceleration))}"
        )

    dtype = positions.dtype
    # a field that ignores the velocity rows is handed zeros there: the same
    # output, and the checkpointed step's recompute then needs no velocities
    field_velocities = external_fn is not None and _field_reads_velocities(
        external_fn, external_args, positions
    )

    # What the steps are differentiated in, besides the carry: the masses, an
    # array dt, and the array leaves of the force and field parameters. Python
    # numbers stay literals of the program (dt cast to the state's dtype as
    # strict_run_v2 casts it); the provider tells a static parameter from a
    # traced one.
    consts = _StepConsts.split(masses, dt, dtype, params, external_args)

    def force(x: Array, v: Array, aux_in: Any, c: tuple) -> tuple[Array, Any]:
        # the step's total acceleration at x, in the state's dtype, as the
        # particle carry builds it: the force, plus the field at (x, v)
        masses_c, _, params_c, field_args_c = consts.join(c)
        acc, aux_out = step_fn(x, masses_c, params_c, aux_in)
        acc = jnp.asarray(acc, dtype=dtype)
        rows_v = v if field_velocities else jnp.zeros_like(v)
        field = _external_acceleration(external_fn, field_args_c, x, rows_v)
        return (acc if field is None else acc + field), aux_out

    def force_and_kick(x: Array, v: Array, a: Array, aux_in: Any, c: tuple) -> tuple:
        # the force at the drifted positions and the kick with the mean of the
        # old and new accelerations: what a step's reverse recomputes. Its input
        # is the DRIFTED x; v and a enter linearly (the kick, and the field's rows
        # only if the field reads velocities), so the reverse pass needs x and
        # the aux, not the whole carry
        a_new, aux_out = force(x, v, aux_in, c)
        v_new = kick_velocities(v, a, a_new, consts.join(c)[1], drift_order)
        return v_new, a_new, aux_out

    def drift(x: Array, v: Array, a: Array, c: tuple) -> Array:
        # strict_run_v2's `_advance`: the same expression, in the same order
        dt_c = consts.join(c)[1]
        return drift_positions(x, v, a, dt_c, drift_order)

    start_force = force
    if start_aux is not None:

        def start_force(x: Array, v: Array, aux_in: Any, c: tuple) -> tuple:
            # the start force, its aux mapped for the first step
            acc, aux_out = force(x, v, aux_in, c)
            return acc, start_aux(aux_in, aux_out)

    c0 = consts.dynamic
    if acceleration is not None:
        acceleration = jnp.asarray(acceleration, dtype=dtype)
    elif checkpoint is None:
        acceleration, aux = start_force(positions, velocities, aux, c0)
    # else: the start force is the adjoint's (acceleration None), so its reverse
    # runs in the reverse loop, not beside its forward
    carry = (positions, velocities, acceleration, aux)

    if checkpoint is None:

        def step(carry_in: tuple, _: Any) -> tuple:
            # one velocity-Verlet step (strict_run_v2's `_advance` and
            # `_velocity_verlet_kick_drifted`): drift, force, kick
            x, v, a, aux_in = carry_in
            x = drift(x, v, a, c0)
            v, a_new, aux_out = force_and_kick(x, v, a, aux_in, c0)
            return (x, v, a_new, aux_out), None

        carry = jax.lax.scan(step, carry, None, num_steps)[0]
    else:
        inner = None
        if checkpoint in ("nested", "offload"):
            inner = (
                max(1, round(math.sqrt(num_steps)))
                if inner_steps is None
                else int(inner_steps)
            )
            inner = min(inner, num_steps)
        # the velocities and accelerations of every step are kept only where the
        # reverse reads them: a traced dt (the drift and the kick are bilinear in
        # it) or a field that reads the velocity rows
        keep_va = consts.dt_traced or field_velocities
        carry = _adjoint_rollout(
            start_force,
            drift,
            force_and_kick,
            carry,
            c0,
            num_steps,
            inner,
            keep_va,
            offload=checkpoint == "offload",
        )
    return RolloutResult(*carry)


# --------------------------------------------------------------------------
# Second-order symplectic r-RESPA / BRIDGE multi-timestep rollout.
# --------------------------------------------------------------------------


def _eval_fast_acceleration(
    fast_step_fn: Optional[Callable[..., Array]],
    external_fn: Optional[Callable[..., Array]],
    external_args: Any,
    positions: Array,
    velocities: Array,
    masses: Array,
    params: Any,
    aux: Any,
    *,
    field_velocities: bool,
    dtype: Any,
) -> Array:
    """Evaluate the combined fast acceleration (``fast_step_fn`` + ``external_fn``).

    Parameters
    ----------
    fast_step_fn : Optional[Callable[..., Array]]
        Optional fast self-force ``fast_step_fn(positions, masses, params, aux)
        -> [N, 3]``.
    external_fn : Optional[Callable[..., Array]]
        Optional external field ``external_fn(state[, external_args])``.
    external_args : Any
        Parameters of ``external_fn``, or ``None``.
    positions : Array
        ``[N, 3]`` particle positions.
    velocities : Array
        ``[N, 3]`` particle velocities.
    masses : Array
        ``[N]`` particle masses.
    params : Any
        Force parameters forwarded to ``fast_step_fn``.
    aux : Any
        Macro-step aux forwarded to ``fast_step_fn`` (e.g. carrying the frozen
        ``FusedTopology`` in Mode B near/far FMM RESPA).
    field_velocities : bool
        Whether ``external_fn`` may read the velocity row of ``[N, 2, 3]``.
    dtype : Any
        State floating dtype.

    Returns
    -------
    Array
        ``[N, 3]`` combined fast acceleration in ``dtype`` (zeros when neither
        fast source is provided).
    """
    acc: Optional[Array] = None
    if fast_step_fn is not None:
        acc = jnp.asarray(fast_step_fn(positions, masses, params, aux), dtype=dtype)
    if external_fn is not None:
        rows_v = velocities if field_velocities else jnp.zeros_like(velocities)
        field = _external_acceleration(external_fn, external_args, positions, rows_v)
        if field is not None:
            acc = field if acc is None else acc + field
    if acc is None:
        return jnp.zeros_like(positions, dtype=dtype)
    return acc


def _respa_macro_step(
    slow_force: Callable[..., tuple[Array, Any]],
    fast_force: Callable[..., Array],
    carry: tuple[Array, Array, Array, Array, Any],
    consts: tuple,
    dt: Array,
    *,
    fast_substeps: int,
    drift_order: str,
    recompute_fast_on_slow_step: bool,
) -> tuple[Array, Array, Array, Array, Any]:
    """One 2nd-order symplectic Kick-Substep-Kick (r-RESPA / BRIDGE) macro-step.

    Advances ``(x, v, a_slow, a_fast, aux)`` by ``dt`` with ``fast_substeps``
    inner velocity-Verlet micro-steps of size ``dt / fast_substeps`` executed
    inside ``jax.lax.scan``:

    1. Slow half-kick: ``v <- v + 0.5 * dt * a_slow``
    2. Inner fast velocity-Verlet scan (``K`` micro-steps of ``dt_fast``):
       drift ``x`` with ``(v, a_fast)``, evaluate ``a_fast_new``, kick ``v``.
    3. Slow force evaluation at updated ``x``: ``a_slow_new, aux_out``.
    4. Optional fast refresh on ``aux_out`` (for Mode B near/far FMM RESPA where
       ``aux_out`` holds the newly rebuilt topology).
    5. Slow half-kick: ``v <- v + 0.5 * dt * a_slow_new``.

    Parameters
    ----------
    slow_force : Callable[..., tuple[Array, Any]]
        ``slow_force(x, aux_in, consts) -> (a_slow, aux_out)``.
    fast_force : Callable[..., Array]
        ``fast_force(x, v, aux_in, consts) -> a_fast``.
    carry : tuple[Array, Array, Array, Array, Any]
        ``(positions, velocities, a_slow, a_fast, aux)`` at start of macro-step.
    consts : tuple
        Dynamic step constants.
    dt : Array
        Macro-step size in the state's floating dtype.
    fast_substeps : int
        Number of inner fast micro-steps ``K >= 1``. Static under ``jit``.
    drift_order : str
        Drift/kick evaluation order (:data:`~jaccpot.runtime.fmm_state.DRIFT_ORDERS`).
        Static under ``jit``.
    recompute_fast_on_slow_step : bool
        Re-evaluate ``fast_force`` on ``aux_out`` after the slow step (Mode B).
        Static under ``jit``.

    Returns
    -------
    tuple[Array, Array, Array, Array, Any]
        Updated ``(positions, velocities, a_slow_new, a_fast_new, aux_out)``.
    """
    x, v, a_slow, a_fast, aux_in = carry
    half_dt = jnp.asarray(0.5, dtype=x.dtype) * dt
    dt_fast = dt / jnp.asarray(float(fast_substeps), dtype=x.dtype)
    half_dt_fast = jnp.asarray(0.5, dtype=x.dtype) * dt_fast

    # 1. Opening slow half-kick.
    v = v + half_dt * a_slow

    # 2. Inner fast velocity-Verlet loop (K micro-steps of dt / K).
    def micro_step(
        inner_carry: tuple[Array, Array, Array], _: Any
    ) -> tuple[tuple[Array, Array, Array], None]:
        x_s, v_s, a_f = inner_carry
        v_mid = v_s + half_dt_fast * a_f
        x_next = drift_positions(x_s, v_s, a_f, dt_fast, drift_order)
        a_f_next = fast_force(x_next, v_mid, aux_in, consts)
        v_next = kick_velocities(v_s, a_f, a_f_next, dt_fast, drift_order)
        return (x_next, v_next, a_f_next), None

    (x, v, a_fast), _ = jax.lax.scan(
        micro_step, (x, v, a_fast), None, length=int(fast_substeps)
    )

    # 3. Evaluate slow acceleration at updated positions.
    a_slow_new, aux_out = slow_force(x, aux_in, consts)

    # 4. Closing slow half-kick.
    v = v + half_dt * a_slow_new

    # 5. Refresh fast acceleration on the new macro-step aux (e.g. Mode B new
    #    topology) so the next macro-step's inner scan uses one consistent pair list.
    if recompute_fast_on_slow_step:
        a_fast = fast_force(x, v, aux_out, consts)

    return (x, v, a_slow_new, a_fast, aux_out)


def respa_step(
    slow_step_fn: Callable[..., tuple[Any, Any]],
    positions: Array,
    velocities: Array,
    masses: Array,
    slow_acceleration: Array,
    fast_acceleration: Array,
    dt: Union[float, Array],
    *,
    fast_substeps: int = 1,
    external_fn: Optional[Callable[..., Array]] = None,
    external_args: Any = None,
    fast_step_fn: Optional[Callable[..., Array]] = None,
    params: Optional[Union[ForceParams, StepParams, Any]] = None,
    aux: Any = None,
    drift_order: str = "summed",
    recompute_fast_on_slow_step: bool = False,
) -> tuple[Array, Array, Array, Array, Any]:
    """Execute one 2nd-order symplectic r-RESPA / BRIDGE macro-step.

    Advances ``(positions, velocities)`` by ``dt`` using ``fast_substeps``
    inner velocity-Verlet micro-steps of size ``dt / fast_substeps`` for the
    fast force (``fast_step_fn`` and/or ``external_fn``) sandwiched between
    opening and closing slow half-kicks from ``slow_step_fn``. Pure and
    differentiable under ``jax.jit``, ``jax.grad``, ``jax.vjp`` and ``jax.jvp``.

    Parameters
    ----------
    slow_step_fn : Callable[..., tuple[Any, Any]]
        ``slow_step_fn(positions [N, 3], masses [N], params, aux) -> (a_slow,
        aux)``.
    positions : Array
        ``[N, 3]`` particle positions at start of macro-step.
    velocities : Array
        ``[N, 3]`` particle velocities at start of macro-step.
    masses : Array
        ``[N]`` particle masses.
    slow_acceleration : Array
        ``[N, 3]`` cached slow acceleration at ``positions``.
    fast_acceleration : Array
        ``[N, 3]`` cached fast acceleration at ``positions``.
    dt : Union[float, Array]
        Outer macro-step size.
    fast_substeps : int
        Number of inner fast micro-steps ``K >= 1``. Static under ``jit``.
    external_fn : Optional[Callable[..., Array]]
        Optional fast external field ``external_fn(state[, external_args])``
        with ``state`` shaped ``[N, 2, 3]``.
    external_args : Any
        Parameters of ``external_fn``, or ``None``.
    fast_step_fn : Optional[Callable[..., Array]]
        Optional fast self-force ``fast_step_fn(positions, masses, params, aux)
        -> [N, 3]``.
    params : Optional[Union[ForceParams, StepParams, Any]]
        Force parameters forwarded to ``slow_step_fn`` and ``fast_step_fn``.
    aux : Any
        Step aux from the start of the macro-step.
    drift_order : str
        Drift/kick evaluation order (:data:`~jaccpot.runtime.fmm_state.DRIFT_ORDERS`).
        Static under ``jit``.
    recompute_fast_on_slow_step : bool
        If ``True``, re-evaluate the fast acceleration at the end of the
        macro-step using the new ``aux_out`` (needed when ``fast_step_fn`` reads
        a per-macro-step topology from ``aux``). Static under ``jit``.

    Returns
    -------
    tuple[Array, Array, Array, Array, Any]
        ``(positions_new, velocities_new, slow_acceleration_new,
        fast_acceleration_new, aux_new)``.

    Raises
    ------
    ValueError
        If ``fast_substeps`` is not a positive int, ``external_args`` is given
        without ``external_fn``, or input array shapes/dtypes disagree.
    """
    check_drift_order(drift_order)
    if isinstance(fast_substeps, bool) or not isinstance(
        fast_substeps, (int, np.integer)
    ):
        raise ValueError(f"fast_substeps must be a Python int, got {fast_substeps!r}")
    fast_substeps = int(fast_substeps)
    if fast_substeps < 1:
        raise ValueError(f"fast_substeps must be >= 1, got {fast_substeps}")
    if external_args is not None and external_fn is None:
        raise ValueError("external_args needs an external_fn(state, external_args)")

    positions = jnp.asarray(positions)
    velocities = jnp.asarray(velocities)
    masses = jnp.asarray(masses)
    n = int(positions.shape[0]) if positions.ndim == 2 else -1
    if positions.shape != (n, 3) or velocities.shape != (n, 3):
        raise ValueError(
            "positions and velocities must both be [N, 3], got "
            f"{tuple(positions.shape)} and {tuple(velocities.shape)}"
        )
    if velocities.dtype != positions.dtype:
        raise ValueError(
            f"velocities are {velocities.dtype}, positions {positions.dtype}: the "
            "state has one dtype"
        )
    if masses.shape != (n,):
        raise ValueError(f"masses must be [{n}], got {tuple(masses.shape)}")
    slow_acceleration = jnp.asarray(slow_acceleration, dtype=positions.dtype)
    fast_acceleration = jnp.asarray(fast_acceleration, dtype=positions.dtype)
    if slow_acceleration.shape != (n, 3):
        raise ValueError(
            f"slow_acceleration must be [{n}, 3], got {tuple(slow_acceleration.shape)}"
        )
    if fast_acceleration.shape != (n, 3):
        raise ValueError(
            f"fast_acceleration must be [{n}, 3], got {tuple(fast_acceleration.shape)}"
        )

    dtype = positions.dtype
    field_velocities = external_fn is not None and _field_reads_velocities(
        external_fn, external_args, positions
    )
    dt_arr = jnp.asarray(dt, dtype=dtype)

    def slow_force(x_in: Array, aux_in: Any, c: tuple) -> tuple[Array, Any]:
        del c
        a_s, aux_out = slow_step_fn(x_in, masses, params, aux_in)
        return jnp.asarray(a_s, dtype=dtype), aux_out

    def fast_force(x_in: Array, v_in: Array, aux_in: Any, c: tuple) -> Array:
        del c
        return _eval_fast_acceleration(
            fast_step_fn,
            external_fn,
            external_args,
            x_in,
            v_in,
            masses,
            params,
            aux_in,
            field_velocities=field_velocities,
            dtype=dtype,
        )

    return _respa_macro_step(
        slow_force,
        fast_force,
        (positions, velocities, slow_acceleration, fast_acceleration, aux),
        (),
        dt_arr,
        fast_substeps=fast_substeps,
        drift_order=drift_order,
        recompute_fast_on_slow_step=bool(recompute_fast_on_slow_step),
    )


def _adjoint_respa_rollout(
    start_fn: Callable[..., tuple],
    macro_step_fn: Callable[..., tuple],
    carry: tuple,
    consts: tuple,
    num_steps: int,
    inner: Optional[int],
    offload: bool = False,
) -> tuple:
    """Hand-written reverse pass for :func:`differentiable_respa_rollout`.

    Mirrors :func:`_adjoint_rollout` for the 5-tuple RESPA carry
    ``(x, v, a_slow, a_fast, aux)`` under ``"step"``, ``"nested"`` and
    ``"offload"`` checkpoint schedules:

    * ``"step"`` saves one macro-step starting carry per outer macro-step
      (independent of ``fast_substeps``); reverse mode replays the inner
      ``fast_substeps`` scan and single slow force under ``jax.vjp``.
    * ``"nested"`` saves one carry per segment of ``inner`` macro-steps; reverse
      mode replays one segment saving per-macro-step carries and reverses them.
    * ``"offload"`` places segment carries and replayed per-macro-step carries
      in pinned host memory (``jax.memory.Space.Host``).

    Parameters
    ----------
    start_fn : Callable[..., tuple]
        ``start_fn(carry_in, consts) -> (x, v, a_slow, a_fast, aux_out)``
        evaluating whichever start accelerations were ``None``.
    macro_step_fn : Callable[..., tuple]
        ``macro_step_fn(carry_in, consts) -> carry_out`` executing one full
        RESPA macro-step.
    carry : tuple
        Initial ``(x, v, a_slow_or_none, a_fast_or_none, aux)``.
    consts : tuple
        Dynamic differentiated constants (:attr:`_StepConsts.dynamic`).
    num_steps : int
        Outer macro-steps, ``>= 1``. Static.
    inner : Optional[int]
        ``None`` (``"step"``) or segment length (``"nested"`` / ``"offload"``).
    offload : bool
        Store segment and replayed macro-step residuals in host memory.

    Returns
    -------
    tuple
        Final ``(x, v, a_slow, a_fast, aux)`` after ``num_steps`` macro-steps.
    """
    with_start_slow = carry[2] is None
    with_start_fast = carry[3] is None
    with_start = with_start_slow or with_start_fast

    def run(carry_in: tuple, c: tuple, length: int) -> tuple:
        return jax.lax.scan(
            lambda cr, _: (macro_step_fn(cr, c), None), carry_in, None, length
        )[0]

    def to_space(tree: Any, space: Any) -> Any:
        return jax.tree_util.tree_map(lambda leaf: jax.device_put(leaf, space), tree)

    def stored(tree: Any) -> Any:
        return to_space(tree, jax.memory.Space.Host) if offload else tree

    def loaded(tree: Any) -> Any:
        return to_space(tree, jax.memory.Space.Device) if offload else tree

    def run_saving(carry_in: tuple, c: tuple, length: int) -> tuple:
        def body(cr: tuple, _: Any) -> tuple:
            return macro_step_fn(cr, c), stored(cr)

        return jax.lax.scan(body, carry_in, None, length)

    def add(tree_a: Any, tree_b: Any) -> Any:
        return jax.tree_util.tree_map(jnp.add, tree_a, tree_b)

    def step_back(ct: tuple, saved_k: tuple, c: tuple) -> tuple:
        x_k, v_k, a_s_k, a_f_k, aux_k = saved_k

        def diff_step(
            x_: Array, v_: Array, a_s_: Array, a_f_: Array, c_: tuple
        ) -> tuple[Array, Array, Array, Array]:
            out = macro_step_fn((x_, v_, a_s_, a_f_, aux_k), c_)
            return out[0], out[1], out[2], out[3]

        _, pull = jax.vjp(diff_step, x_k, v_k, a_s_k, a_f_k, c)
        gx, gv, gas, gaf, gc = pull(ct)
        return (gx, gv, gas, gaf), gc

    def start_back(ct: tuple, start_in: Optional[tuple], c: tuple) -> tuple:
        if start_in is None:
            return ct, jax.tree_util.tree_map(jnp.zeros_like, c)
        x0, v0, a_s0, a_f0, aux0 = start_in
        a_s_arg = jnp.zeros_like(x0) if a_s0 is None else a_s0
        a_f_arg = jnp.zeros_like(x0) if a_f0 is None else a_f0

        def diff_start(
            x_: Array, v_: Array, a_s_: Array, a_f_: Array, c_: tuple
        ) -> tuple[Array, Array, Array, Array]:
            cr_in = (
                x_,
                v_,
                None if with_start_slow else a_s_,
                None if with_start_fast else a_f_,
                aux0,
            )
            out = start_fn(cr_in, c_)
            return out[0], out[1], out[2], out[3]

        _, pull = jax.vjp(diff_start, x0, v0, a_s_arg, a_f_arg, c)
        gx, gv, gas, gaf, gc = pull(ct)
        return (gx, gv, gas, gaf), gc

    def steps_back(ct: tuple, saved: tuple, c: tuple, length: int) -> tuple:
        def body(state: tuple, saved_k: tuple) -> tuple:
            ct_k, c_bar = state
            ct_k, gc = step_back(ct_k, loaded(saved_k), c)
            return (ct_k, add(c_bar, gc)), None

        zero_c = jax.tree_util.tree_map(jnp.zeros_like, c)
        (ct, c_bar), _ = jax.lax.scan(
            body, (ct, zero_c), saved, length=length, reverse=True
        )
        return ct, c_bar

    def reverse_loop(ct: tuple, units: int, branch: Callable, c: tuple) -> tuple:
        zero_c = jax.tree_util.tree_map(jnp.zeros_like, c)

        def body(state: tuple, u: Array) -> tuple:
            ct_u, c_bar = state
            ct_u, gc = branch(ct_u, u)
            return (ct_u, add(c_bar, gc)), None

        (ct, c_bar), _ = jax.lax.scan(
            body, (ct, zero_c), jnp.arange(units + 1, dtype=jnp.int32), reverse=True
        )
        return ct, c_bar

    def index(tree: Any, i: Array) -> Any:
        return jax.tree_util.tree_map(
            lambda leaf: jax.lax.dynamic_index_in_dim(leaf, i, keepdims=False), tree
        )

    outer, tail = (0, 0) if inner is None else divmod(num_steps, inner)

    @jax.custom_vjp
    def rollout(carry_in: tuple, c: tuple) -> tuple:
        if with_start:
            carry_in = start_fn(carry_in, c)
        return run(carry_in, c, num_steps)

    def rollout_fwd(carry_in: tuple, c: tuple) -> tuple:
        carry_in, c = jax.tree_util.tree_map(
            lambda leaf: leaf.value,
            (carry_in, c),
            is_leaf=lambda leaf: isinstance(leaf, CustomVJPPrimal),
        )
        start_in = carry_in if with_start else None
        if with_start:
            carry_in = start_fn(carry_in, c)
        if inner is None:
            out, saved = run_saving(carry_in, c, num_steps)
            return out, (saved, start_in, c)

        def segment(cr: tuple, _: Any) -> tuple:
            return run(cr, c, inner), stored(cr)

        out, starts = jax.lax.scan(segment, carry_in, None, outer)
        tail_start = None
        if tail:
            tail_start = stored(out)
            out = run(out, c, tail)
        return out, (starts, tail_start, start_in, c)

    def rollout_bwd(res: tuple, ct_out: tuple) -> tuple:
        _refuse_aux_cotangent(ct_out[4], mode)
        ct = tuple(_instantiated(leaf) for leaf in ct_out[:4])
        if inner is None:
            saved, start_in, c = res

            def unit(ct_u: tuple, u: Array) -> tuple:
                saved_k = index(saved, jnp.maximum(u - 1, 0))
                return jax.lax.cond(
                    u == 0,
                    lambda: start_back(ct_u, start_in, c),
                    lambda: step_back(ct_u, saved_k, c),
                )

            ct, c_bar = reverse_loop(ct, num_steps, unit, c)
        else:
            starts, tail_start, start_in, c = res

            def segment_back(ct_u: tuple, start_s: tuple, length: int) -> tuple:
                _, saved_s = run_saving(start_s, c, length)
                return steps_back(ct_u, saved_s, c, length)

            def unit(ct_u: tuple, u: Array) -> tuple:
                start_j = loaded(index(starts, jnp.clip(u - 1, 0, outer - 1)))
                branches = [
                    lambda: start_back(ct_u, start_in, c),
                    lambda: segment_back(ct_u, start_j, inner),
                ]
                if tail:
                    branches.append(
                        lambda: segment_back(ct_u, loaded(tail_start), tail)
                    )
                which = jnp.where(u == 0, 0, jnp.where(u <= outer, 1, 2))
                return jax.lax.switch(which, branches)

            ct, c_bar = reverse_loop(ct, outer + (1 if tail else 0), unit, c)
        return (
            (
                ct[0],
                ct[1],
                None if with_start_slow else ct[2],
                None if with_start_fast else ct[3],
                None,
            ),
            c_bar,
        )

    mode = "step" if inner is None else ("offload" if offload else "nested")
    rollout.defvjp(rollout_fwd, rollout_bwd, symbolic_zeros=True)
    return rollout(carry, consts)


def differentiable_respa_rollout(
    slow_step_fn: Callable[..., tuple[Any, Any]],
    positions: Array,
    velocities: Array,
    masses: Array,
    dt: Union[float, Array],
    num_steps: int,
    *,
    fast_substeps: int = 1,
    external_fn: Optional[Callable[..., Array]] = None,
    external_args: Any = None,
    fast_step_fn: Optional[Callable[..., Array]] = None,
    params: Optional[Union[ForceParams, StepParams, Any]] = None,
    aux: Any = None,
    slow_acceleration: Optional[Array] = None,
    fast_acceleration: Optional[Array] = None,
    checkpoint: Optional[str] = "step",
    inner_steps: Optional[int] = None,
    start_aux: Optional[Callable[[Any, Any], Any]] = None,
    ad_mode: Optional[str] = None,
    drift_order: str = "summed",
    recompute_fast_on_slow_step: bool = False,
) -> RolloutResult:
    """``num_steps`` 2nd-order symplectic r-RESPA / BRIDGE macro-steps, differentiably.

    Integrates a slow force (``slow_step_fn``) on an outer macro-step ``dt``
    while sub-stepping a fast force (``external_fn`` and/or ``fast_step_fn``)
    ``fast_substeps`` times per macro-step at ``dt / fast_substeps`` via an
    inner ``jax.lax.scan`` (Tuckerman et al. 1992; Fujii et al. 2007). Supports
    two first-class regimes:

    * **Mode A — Hybrid external-host BRIDGE**: ``slow_step_fn`` is FMM
      self-gravity (``provider.step`` / ``provider.differentiable_step``) and
      ``external_fn`` is sub-stepped ``fast_substeps`` times per macro-step.
    * **Mode B — Pure N-body near/far FMM RESPA**: ``slow_step_fn`` and
      ``fast_step_fn`` come from :func:`make_near_far_respa_fns` (with
      ``recompute_fast_on_slow_step=True``) so each macro-step rebuilds once
      and kicks with far-field L2P while sub-stepping near-field P2P on the
      frozen interaction list.

    For ``fast_substeps=1``, the integrator reduces to 2nd-order velocity
    Verlet (symmetric, time-reversible, volume-preserving, O(dt^2)). Pure and
    differentiable in ``positions``, ``velocities``, ``masses``, ``dt``,
    ``params``, ``external_args``, ``slow_acceleration`` and
    ``fast_acceleration`` under reverse (``jax.grad`` / ``jax.vjp``) and
    forward (``ad_mode="forward"``, ``jax.jvp``) AD.

    Parameters
    ----------
    slow_step_fn : Callable[..., tuple[Any, Any]]
        ``slow_step_fn(positions [N, 3], masses [N], params, aux) -> (a_slow,
        aux)``, same contract as :func:`differentiable_rollout`'s ``step_fn``.
    positions : Array
        ``[N, 3]`` start positions.
    velocities : Array
        ``[N, 3]`` start velocities, same dtype.
    masses : Array
        ``[N]`` masses.
    dt : Union[float, Array]
        Outer macro-step size. Python floats stay compile-time literals; arrays
        are traced and differentiable.
    num_steps : int
        Outer macro-steps, ``>= 1``. Static.
    fast_substeps : int
        Inner fast velocity-Verlet micro-steps ``K >= 1`` per macro-step. Static.
    external_fn : Optional[Callable[..., Array]]
        Optional fast external field ``external_fn(state[, external_args])``
        with ``state`` shaped ``[N, 2, 3]``.
    external_args : Any
        Parameters of ``external_fn`` (pytree; array leaves differentiable).
    fast_step_fn : Optional[Callable[..., Array]]
        Optional fast force ``fast_step_fn(positions, masses, params, aux) ->
        [N, 3]``, summed with ``external_fn`` if both are provided.
    params : Optional[Union[ForceParams, StepParams, Any]]
        Force parameters forwarded to ``slow_step_fn`` and ``fast_step_fn``.
    aux : Any
        Initial aux passed to the first ``slow_step_fn`` call (or the aux
        accompanying a supplied ``slow_acceleration``).
    slow_acceleration : Optional[Array]
        Optional ``[N, 3]`` initial slow acceleration at ``positions``. ``None``
        computes it via ``slow_step_fn`` inside the rollout.
    fast_acceleration : Optional[Array]
        Optional ``[N, 3]`` initial fast acceleration at ``positions``. ``None``
        computes it via ``fast_step_fn`` / ``external_fn`` inside the rollout.
    checkpoint : Optional[str]
        ``None`` (plain scan), ``"step"`` (default), ``"nested"``, or
        ``"offload"``. Static.
    inner_steps : Optional[int]
        ``"nested"`` / ``"offload"`` only: macro-steps per segment, ``>= 1``;
        ``None`` takes ``round(sqrt(num_steps))``. Static.
    start_aux : Optional[Callable[[Any, Any], Any]]
        With ``slow_acceleration=None`` only: maps ``(aux_in, aux_out)`` of the
        initial ``slow_step_fn`` call to the aux entering macro-step 0.
    ad_mode : Optional[str]
        ``"reverse"``, ``"forward"``, or ``None`` (ambient / env default). Static.
    drift_order : str
        Drift/kick evaluation order (:data:`~jaccpot.runtime.fmm_state.DRIFT_ORDERS`).
        Static.
    recompute_fast_on_slow_step : bool
        Re-evaluate the fast force after each slow evaluation (for Mode B where
        ``aux`` carries a refreshed topology). Static.

    Returns
    -------
    RolloutResult
        ``(positions, velocities, total_acceleration, aux)`` after ``num_steps``
        macro-steps, where ``total_acceleration = a_slow + a_fast``. Check
        ``aux`` on the host with :func:`check_rollout` before trusting outputs.

    Raises
    ------
    ValueError
        If ``num_steps``, ``fast_substeps`` or ``inner_steps`` is invalid,
        ``checkpoint`` is unsupported, ``inner_steps`` is passed outside
        ``"nested"``/``"offload"``, ``external_args`` comes without
        ``external_fn``, ``start_aux`` comes with ``slow_acceleration``, array
        shapes/dtypes disagree, or ``ad_mode="forward"`` is combined with
        ``checkpoint="nested"``/``"offload"``.
    """
    from .grad_options import ad_mode_override, resolve_ad_mode

    check_drift_order(drift_order)
    if resolve_ad_mode(ad_mode) == "forward":
        if checkpoint not in (None, "step"):
            raise ValueError(
                f"checkpoint={checkpoint!r} is a reverse-pass storage schedule; "
                "ad_mode='forward' stores no residuals (a plain scan): use "
                "checkpoint=None"
            )
        with ad_mode_override("forward"):
            return _respa_rollout(
                slow_step_fn,
                positions,
                velocities,
                masses,
                dt,
                num_steps,
                fast_substeps=fast_substeps,
                external_fn=external_fn,
                external_args=external_args,
                fast_step_fn=fast_step_fn,
                params=params,
                aux=aux,
                slow_acceleration=slow_acceleration,
                fast_acceleration=fast_acceleration,
                checkpoint=None,
                inner_steps=inner_steps,
                start_aux=start_aux,
                drift_order=drift_order,
                recompute_fast_on_slow_step=recompute_fast_on_slow_step,
            )
    return _respa_rollout(
        slow_step_fn,
        positions,
        velocities,
        masses,
        dt,
        num_steps,
        fast_substeps=fast_substeps,
        external_fn=external_fn,
        external_args=external_args,
        fast_step_fn=fast_step_fn,
        params=params,
        aux=aux,
        slow_acceleration=slow_acceleration,
        fast_acceleration=fast_acceleration,
        checkpoint=checkpoint,
        inner_steps=inner_steps,
        start_aux=start_aux,
        drift_order=drift_order,
        recompute_fast_on_slow_step=recompute_fast_on_slow_step,
    )


def _respa_rollout(
    slow_step_fn: Callable[..., tuple[Any, Any]],
    positions: Array,
    velocities: Array,
    masses: Array,
    dt: Union[float, Array],
    num_steps: int,
    *,
    fast_substeps: int,
    external_fn: Optional[Callable[..., Array]],
    external_args: Any,
    fast_step_fn: Optional[Callable[..., Array]],
    params: Any,
    aux: Any,
    slow_acceleration: Optional[Array],
    fast_acceleration: Optional[Array],
    checkpoint: Optional[str],
    inner_steps: Optional[int],
    start_aux: Optional[Callable[[Any, Any], Any]],
    drift_order: str,
    recompute_fast_on_slow_step: bool,
) -> RolloutResult:
    """:func:`differentiable_respa_rollout` in the active AD mode.

    Parameters
    ----------
    slow_step_fn : Callable[..., tuple[Any, Any]]
        As :func:`differentiable_respa_rollout`.
    positions : Array
        As :func:`differentiable_respa_rollout`.
    velocities : Array
        As :func:`differentiable_respa_rollout`.
    masses : Array
        As :func:`differentiable_respa_rollout`.
    dt : Union[float, Array]
        As :func:`differentiable_respa_rollout`.
    num_steps : int
        As :func:`differentiable_respa_rollout`.
    fast_substeps : int
        As :func:`differentiable_respa_rollout`.
    external_fn : Optional[Callable[..., Array]]
        As :func:`differentiable_respa_rollout`.
    external_args : Any
        As :func:`differentiable_respa_rollout`.
    fast_step_fn : Optional[Callable[..., Array]]
        As :func:`differentiable_respa_rollout`.
    params : Any
        As :func:`differentiable_respa_rollout`.
    aux : Any
        As :func:`differentiable_respa_rollout`.
    slow_acceleration : Optional[Array]
        As :func:`differentiable_respa_rollout`.
    fast_acceleration : Optional[Array]
        As :func:`differentiable_respa_rollout`.
    checkpoint : Optional[str]
        As :func:`differentiable_respa_rollout`.
    inner_steps : Optional[int]
        As :func:`differentiable_respa_rollout`.
    start_aux : Optional[Callable[[Any, Any], Any]]
        As :func:`differentiable_respa_rollout`.
    drift_order : str
        As :func:`differentiable_respa_rollout`.
    recompute_fast_on_slow_step : bool
        As :func:`differentiable_respa_rollout`.

    Returns
    -------
    RolloutResult
        As :func:`differentiable_respa_rollout`.

    Raises
    ------
    ValueError
        As :func:`differentiable_respa_rollout`.
    """
    if isinstance(num_steps, bool) or not isinstance(num_steps, (int, np.integer)):
        raise ValueError(f"num_steps must be a Python int, got {num_steps!r}")
    num_steps = int(num_steps)
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    if isinstance(fast_substeps, bool) or not isinstance(
        fast_substeps, (int, np.integer)
    ):
        raise ValueError(f"fast_substeps must be a Python int, got {fast_substeps!r}")
    fast_substeps = int(fast_substeps)
    if fast_substeps < 1:
        raise ValueError(f"fast_substeps must be >= 1, got {fast_substeps}")
    if checkpoint not in CHECKPOINT_MODES:
        raise ValueError(
            f"checkpoint must be one of {CHECKPOINT_MODES}, got {checkpoint!r}"
        )
    if inner_steps is not None:
        if checkpoint not in ("nested", "offload"):
            raise ValueError("inner_steps needs checkpoint='nested' or 'offload'")
        if isinstance(inner_steps, bool) or not isinstance(
            inner_steps, (int, np.integer)
        ):
            raise ValueError(f"inner_steps must be a Python int, got {inner_steps!r}")
        if int(inner_steps) < 1:
            raise ValueError(f"inner_steps must be >= 1, got {inner_steps}")
    if external_args is not None and external_fn is None:
        raise ValueError("external_args needs an external_fn(state, external_args)")
    if start_aux is not None and slow_acceleration is not None:
        raise ValueError(
            "start_aux needs slow_acceleration=None (it maps the start force's aux)"
        )

    positions = jnp.asarray(positions)
    velocities = jnp.asarray(velocities)
    masses = jnp.asarray(masses)
    n = int(positions.shape[0]) if positions.ndim == 2 else -1
    if positions.shape != (n, 3) or velocities.shape != (n, 3):
        raise ValueError(
            "positions and velocities must both be [N, 3], got "
            f"{tuple(positions.shape)} and {tuple(velocities.shape)}"
        )
    if velocities.dtype != positions.dtype:
        raise ValueError(
            f"velocities are {velocities.dtype}, positions {positions.dtype}: the "
            "state has one dtype"
        )
    if masses.shape != (n,):
        raise ValueError(f"masses must be [{n}], got {tuple(masses.shape)}")
    if slow_acceleration is not None and jnp.shape(slow_acceleration) != (n, 3):
        raise ValueError(
            f"slow_acceleration must be [{n}, 3], got "
            f"{tuple(jnp.shape(slow_acceleration))}"
        )
    if fast_acceleration is not None and jnp.shape(fast_acceleration) != (n, 3):
        raise ValueError(
            f"fast_acceleration must be [{n}, 3], got "
            f"{tuple(jnp.shape(fast_acceleration))}"
        )

    dtype = positions.dtype
    field_velocities = external_fn is not None and _field_reads_velocities(
        external_fn, external_args, positions
    )
    consts = _StepConsts.split(masses, dt, dtype, params, external_args)

    def slow_force(x_in: Array, aux_in: Any, c: tuple) -> tuple[Array, Any]:
        masses_c, _, params_c, _ = consts.join(c)
        acc, aux_out = slow_step_fn(x_in, masses_c, params_c, aux_in)
        return jnp.asarray(acc, dtype=dtype), aux_out

    def fast_force(x_in: Array, v_in: Array, aux_in: Any, c: tuple) -> Array:
        masses_c, _, params_c, field_args_c = consts.join(c)
        return _eval_fast_acceleration(
            fast_step_fn,
            external_fn,
            field_args_c,
            x_in,
            v_in,
            masses_c,
            params_c,
            aux_in,
            field_velocities=field_velocities,
            dtype=dtype,
        )

    def start_fn(carry_in: tuple, c: tuple) -> tuple:
        x_in, v_in, a_s_in, a_f_in, aux_in = carry_in
        if a_s_in is None:
            a_s_in, aux_out = slow_force(x_in, aux_in, c)
            if start_aux is not None:
                aux_out = start_aux(aux_in, aux_out)
        else:
            aux_out = aux_in
        if a_f_in is None:
            a_f_in = fast_force(x_in, v_in, aux_out, c)
        return (x_in, v_in, a_s_in, a_f_in, aux_out)

    def macro_step(carry_in: tuple, c: tuple) -> tuple:
        dt_c = consts.join(c)[1]
        return _respa_macro_step(
            slow_force,
            fast_force,
            carry_in,
            c,
            dt_c,
            fast_substeps=fast_substeps,
            drift_order=drift_order,
            recompute_fast_on_slow_step=bool(recompute_fast_on_slow_step),
        )

    c0 = consts.dynamic
    a_s0 = (
        None
        if slow_acceleration is None
        else jnp.asarray(slow_acceleration, dtype=dtype)
    )
    a_f0 = (
        None
        if fast_acceleration is None
        else jnp.asarray(fast_acceleration, dtype=dtype)
    )
    carry: tuple = (positions, velocities, a_s0, a_f0, aux)

    if checkpoint is None:
        if a_s0 is None or a_f0 is None:
            carry = start_fn(carry, c0)
        carry = jax.lax.scan(
            lambda cr, _: (macro_step(cr, c0), None), carry, None, num_steps
        )[0]
    else:
        inner = None
        if checkpoint in ("nested", "offload"):
            inner = (
                max(1, round(math.sqrt(num_steps)))
                if inner_steps is None
                else int(inner_steps)
            )
            inner = min(inner, num_steps)
        carry = _adjoint_respa_rollout(
            start_fn,
            macro_step,
            carry,
            c0,
            num_steps,
            inner,
            offload=checkpoint == "offload",
        )

    x_out, v_out, a_slow_out, a_fast_out, aux_out = carry
    return RolloutResult(x_out, v_out, a_slow_out + a_fast_out, aux_out)


def make_near_far_respa_fns(
    provider: Any,
    *,
    differentiable: bool = False,
) -> tuple[Callable[..., tuple[Any, Any]], Callable[..., Array]]:
    """Build ``(slow_step_fn, fast_step_fn)`` for pure N-body near/far FMM RESPA.

    Each macro-step runs ``provider.rebuild`` + far-field L2P once as the slow
    step and stores the rebuilt :class:`~jaccpot.runtime.fused_topology.FusedTopology`
    in the 4-tuple aux ``(f_b, bits, needs, topology)`` (keeping ``bits`` at
    index 1 so :func:`rollout_ok` and :func:`check_rollout` work directly).
    Inside the inner micro-step scan, ``fast_step_fn`` evaluates near-field P2P
    on that frozen topology at updated micro-step positions without rebuilding
    the tree or recomputing multipole/local expansions.

    Pass ``recompute_fast_on_slow_step=True`` to
    :func:`differentiable_respa_rollout` (or call
    :meth:`FusedForceProvider.respa_rollout
    <jaccpot.FusedForceProvider.respa_rollout>`) so each macro-step's inner loop
    starts from the freshly rebuilt topology's near-field acceleration.

    Parameters
    ----------
    provider : Any
        A :class:`~jaccpot.FusedForceProvider` (prepared with
        ``differentiable=True`` / :meth:`~jaccpot.FusedForceProvider.with_grad_plan`
        when ``differentiable=True``).
    differentiable : bool
        If ``True``, rebuild topology on ``stop_gradient`` inputs with
        ``keep_far_list=True`` and evaluate both far-field and near-field
        accelerations through their differentiable entry points with full
        symmetry / capacity gating.

    Returns
    -------
    tuple[Callable[..., tuple[Any, Any]], Callable[..., Array]]
        ``(slow_step_fn, fast_step_fn)`` compatible with
        :func:`differentiable_respa_rollout` and :func:`respa_step`.
    """
    from dataclasses import replace

    from .fused_provider import _fold_verdict, _gradient_gate
    from .fused_topology import OVERFLOW_GRAD_LISTS
    from .grad_options import forward_mode_enabled

    def _unpack_aux(aux_in: Any) -> tuple[Any, Any, Any]:
        if aux_in is None:
            return None, None, None
        return aux_in[0], aux_in[1], aux_in[2]

    def slow_step_fn(
        positions: Array,
        masses: Array,
        params: Optional[Union[ForceParams, StepParams]] = None,
        aux: Any = None,
    ) -> tuple[Array, tuple]:
        f_b_in, bits_in, needs_in = _unpack_aux(aux)
        if not differentiable:
            topology = provider.rebuild(positions, masses, force_scale=f_b_in)
            a_far = provider.farfield_accelerations(topology, params)
            if provider.scale_carry:
                _, f_b = provider.accelerations(topology, params, force_scale=True)
            else:
                f_b = None
            bits = topology.overflow_bits(
                extra=0 if params is None else provider.params_overflow(params)
            )
            bits, needs = _fold_verdict(bits, topology.needs(), bits_in, needs_in)
            return a_far, (f_b, bits, needs, topology)

        provider._grad_statics_or_raise()
        stop = jax.lax.stop_gradient
        topology = provider.rebuild(
            stop(positions),
            stop(masses),
            force_scale=None if f_b_in is None else stop(f_b_in),
            keep_far_list=True,
        )
        plan, symmetric = provider.grad_plan(topology)
        a_far = provider.differentiable_farfield_accelerations(
            topology,
            params,
            positions=positions,
            masses=masses,
            plan=plan,
        )
        if provider.scale_carry:
            _, f_b = provider.accelerations(topology, params, force_scale=True)
            f_b = stop(f_b)
        else:
            f_b = None
        bits = replace(
            topology, prepared=replace(topology.prepared, compact_far_pairs=None)
        ).overflow_bits(extra=0 if params is None else provider.params_overflow(params))
        if forward_mode_enabled():
            from ._forward_seams import tangent_gate

            a_far = tangent_gate(a_far, overflow_ok(bits))
        else:
            a_far = _gradient_gate(a_far, symmetric)
            bits = bits | jnp.where(
                symmetric, jnp.uint32(0), jnp.uint32(OVERFLOW_GRAD_LISTS)
            )
        bits, needs = _fold_verdict(bits, topology.needs(), bits_in, needs_in)
        return a_far, (f_b, bits, needs, topology)

    def fast_step_fn(
        positions: Array,
        masses: Array,
        params: Optional[Union[ForceParams, StepParams]] = None,
        aux: Any = None,
    ) -> Array:
        if aux is None or len(aux) < 4:
            raise ValueError(
                "near/far FMM RESPA fast_step_fn requires the macro-step aux "
                "(f_b, bits, needs, topology) returned by slow_step_fn"
            )
        topology = aux[3]
        if differentiable:
            return provider.differentiable_nearfield_accelerations(
                topology,
                params,
                positions=positions,
                masses=masses,
            )
        return provider.nearfield_accelerations(
            topology,
            params,
            positions=positions,
            masses=masses,
        )

    return slow_step_fn, fast_step_fn


# --------------------------------------------------------------------------
# A direct-sum step: the oracle force with the provider's step contract.
# --------------------------------------------------------------------------


def direct_sum_step_fn(
    *,
    G: Union[float, Array] = 1.0,
    softening: Union[float, Array] = 0.0,
    softening_kernel: Optional[str] = None,
) -> Callable[..., tuple[Array, None]]:
    """The softened O(N^2) direct sum as a ``step_fn``.

    :func:`jaccpot.runtime.reference.direct_sum` -- the oracle the FMM paths are
    checked against (``fmm_evaluate``'s traced fallback runs it the same way) --
    at every particle, behind the step contract, so the rollout (and anything
    else written against :meth:`FusedForceProvider.step
    <jaccpot.FusedForceProvider.step>`) runs on the exact force: the gate the
    fused lane's rollout gradient is checked against (plan S9, G3), and the force
    this module is developed on. It takes ``G`` and the softening as arrays
    (``direct_sum_gravitational_acceleration`` declares them floats).

    Each particle's own pair has a zero separation vector and contributes zero
    (Plummer: needs a softening above zero, else ``0 / 0``). ``O(N^2)`` time and
    ``[N, N, 3]`` temporaries: for gradient work at modest ``N``.

    Parameters
    ----------
    G : Union[float, Array]
        Gravitational constant when the step gets no ``params``.
    softening : Union[float, Array]
        Plummer-equivalent softening LENGTH when the step gets no ``params``.
    softening_kernel : Optional[str]
        The pair kernel (:mod:`jaccpot.softening`); ``None`` gives the default.
        Static.

    Returns
    -------
    Callable[..., tuple[Array, None]]
        ``step(positions, masses, params=None, aux=None) -> (acc, None)``. A
        :class:`~jaccpot.ForceParams` ``params`` (or a ``StepParams``' force)
        replaces ``G`` and the softening (``eps2``, squared, as the provider takes
        it), so both are differentiable when traced. The aux is ignored and
        returned as ``None``: there is no capacity to overflow.
    """

    def step(
        positions: Array, masses: Array, params: Any = None, aux: Any = None
    ) -> tuple[Array, None]:
        del aux  # nothing to fold: the direct sum has no capacity
        g, eps = G, softening
        force = params.force if isinstance(params, StepParams) else params
        if force is not None:
            g, eps = force.G, jnp.sqrt(jnp.asarray(force.eps2))
        acc = jax.vmap(
            lambda point: direct_sum(
                positions,
                masses,
                point,
                G=g,
                softening=eps,
                softening_kernel=softening_kernel,
            )
        )(positions)
        return acc, None

    return step


# --------------------------------------------------------------------------
# The verdict: host-side, after the rollout.
# --------------------------------------------------------------------------


def _verdict_bits(aux: Any) -> Optional[Any]:
    """The overflow bits in a step aux, or ``None`` for a step that has none.

    Parameters
    ----------
    aux : Any
        A :class:`RolloutResult`, or a step aux: ``None`` (no verdict) or the
        provider's ``(f_b, bits, ...)`` (bits second).

    Returns
    -------
    Optional[Any]
        The ``uint32`` bits, or ``None``.

    Raises
    ------
    TypeError
        If the aux is neither ``None`` nor a tuple with the bits second.
    """
    if isinstance(aux, RolloutResult):
        aux = aux.aux
    if aux is None:
        return None
    if isinstance(aux, (tuple, list)) and len(aux) >= 2 and aux[1] is not None:
        return aux[1]
    raise TypeError(
        "no capacity verdict in this aux: expected None (a step without one) or "
        f"the provider's (f_b, bits, needs), got {type(aux).__name__}; pass "
        "verdict_of= to read another step's"
    )


def rollout_ok(aux: Any, *, gradient: bool = False) -> bool:
    """Whether every step of a rollout fitted its capacities. Host sync.

    Parameters
    ----------
    aux : Any
        A :class:`RolloutResult` or its ``aux``.
    gradient : bool
        The gradient's verdict, :func:`~jaccpot.runtime.fused_topology.grad_ok`
        (``GRAD_FAIL_MASK``: the force's bits and the differentiable step's
        ``OVERFLOW_GRAD_LISTS``), instead of the state's,
        :func:`~jaccpot.runtime.fused_topology.overflow_ok`
        (``OVERFLOW_FAIL_MASK``).

    Returns
    -------
    bool
        ``True`` for a step without a verdict (``aux`` ``None``); else the
        verdict of the folded bits.
    """
    bits = _verdict_bits(aux)
    if bits is None:
        return True
    verdict = grad_ok if gradient else overflow_ok
    return bool(np.asarray(verdict(bits)))


def check_rollout(aux: Any, *, gradient: bool = False) -> None:
    """Raise when a rollout's capacity verdict failed. Host sync.

    Parameters
    ----------
    aux : Any
        A :class:`RolloutResult` or its ``aux``.
    gradient : bool
        Check the gradient's verdict (:func:`rollout_ok`).

    Raises
    ------
    RolloutVerdictError
        If a verdict bit is set: some step's force was truncated (or, for a
        gradient, its gradient lists failed), so the state or the gradient is
        wrong. The message names the bits; re-plan the caps on a forward pre-pass
        (the provider's ``replanned``) and run again.
    """
    if rollout_ok(aux, gradient=gradient):
        return
    from . import fused_topology

    bits = int(np.asarray(_verdict_bits(aux)))
    names = sorted(
        name
        for name in fused_topology.__all__
        if name.startswith("OVERFLOW_")
        and not name.endswith("_MASK")
        and bits & int(getattr(fused_topology, name))
    )
    what = "gradient" if gradient else "capacity"
    raise RolloutVerdictError(
        f"the rollout's {what} verdict failed (bits {bits:#x}, verdict bits "
        f"{bits & (GRAD_FAIL_MASK if gradient else OVERFLOW_FAIL_MASK):#x}: "
        f"{', '.join(names)}): a step ran on a "
        "truncated force or gradient, so its state and gradient are refused. "
        "Re-plan the caps on a forward pre-pass and run again."
    )


def value_and_grad_checked(
    fun: Callable[..., tuple[Any, Any]],
    argnums: Union[int, tuple[int, ...]] = 0,
    *,
    static_argnums: Union[int, tuple[int, ...]] = (),
    verdict_of: Optional[Callable[[Any], Any]] = None,
) -> Callable[..., tuple[tuple[Any, Any], Any]]:
    """``jax.jit(jax.value_and_grad(fun, has_aux=True))`` that refuses a failed verdict.

    ``fun(*args) -> (loss, aux)``, with ``aux`` the :class:`RolloutResult` (or its
    step aux) of the rollout the loss is computed on. The returned function runs
    the jitted value-and-gradient, then checks the GRADIENT's verdict on the host
    (:func:`check_rollout` with ``gradient=True``) and raises instead of returning
    a gradient of a truncated force or of unsymmetric gradient lists. Every array the loss
    reads must come in through ``args`` (masses included): closed over, it would
    be a constant of the compiled program, which XLA compiles differently.

    Parameters
    ----------
    fun : Callable[..., tuple[Any, Any]]
        The loss, returning ``(scalar, aux)``.
    argnums : Union[int, tuple[int, ...]]
        Arguments to differentiate, as in ``jax.value_and_grad``.
    static_argnums : Union[int, tuple[int, ...]]
        Arguments that are static under ``jax.jit`` (a step count, a checkpoint
        mode), as in ``jax.jit``.
    verdict_of : Optional[Callable[[Any], Any]]
        Maps ``fun``'s aux to what :func:`check_rollout` reads (a
        ``RolloutResult`` or a step aux); ``None``: the aux itself.

    Returns
    -------
    Callable[..., tuple[tuple[Any, Any], Any]]
        ``run(*args) -> ((loss, aux), grads)``; raises
        :class:`RolloutVerdictError` (from :func:`check_rollout`) on a failed
        verdict.
    """
    value_and_grad = jax.jit(
        jax.value_and_grad(fun, argnums=argnums, has_aux=True),
        static_argnums=static_argnums,
    )

    def run(*args: Any) -> tuple[tuple[Any, Any], Any]:
        (value, aux), grads = value_and_grad(*args)
        check_rollout(aux if verdict_of is None else verdict_of(aux), gradient=True)
        return (value, aux), grads

    return run
