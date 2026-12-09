"""The clock of a time-dependent external field.

A field that depends on time -- a rotating bar, a satellite on a prescribed
orbit, any non-steady potential -- is called with the time as a third argument::

    external_acceleration_fn(state, external_params, t)

``state`` is the ``[N, 2, 3]`` rows of position and velocity, as for the one- and
two-argument forms; ``external_params`` may be ``None``. A call opts in by passing
``external_time`` (``strict_run_v2``, ``differentiable_rollout``); without it the
field is called as before and every program is the one it was.

THE TIME LEAF. ``external_time`` is ``t0`` (the time of the start state) or a
pair ``(t_anchor, k0)``: the start state is ``k0`` steps after ``t_anchor``. The
field's ``k``-th evaluation of a call (``k = 0`` the start force, ``k = j`` the
force at the end of step ``j``) is at

    t = t_anchor + (k0 + k) * dt

one expression (:func:`field_time`), in the state's dtype, from an ``int32``
step index. The integer index, not a running sum, is what makes a run cut into
segments -- each ``(t_anchor, k0)`` with its own ``k0`` -- evaluate the field at
the same times, bit for bit, as one call of all the steps; and it keeps the time
out of the differentiated carry. The index is an integer (no tangent, no
cotangent); ``t_anchor`` and ``dt`` are ordinary constants of the step, so
reverse mode, the ``custom_vjp`` adjoint and the forward-mode (``jax.jvp``) lane
all differentiate the time through them unchanged: ``dt/d(t_anchor) = 1``,
``dt/d(dt) = k0 + k``.

ENERGY. Under a time-dependent potential the energy ``E = K + W_self + W_ext``
is not conserved: ``dE/dt = sum_i m_i dPhi/dt(x_i, t)`` (partial in ``t`` at
fixed positions). :func:`field_power` is that sum; the strict lane accumulates
its integral over the run with the trapezoid rule at the step's force times (the
``external_work`` of ``StrictParticleCarry``), and ``E - W_t`` is the conserved
quantity the production runner's ``energy_drift`` reports. For a field rotating
rigidly at ``Omega`` about ``z``, ``W_t = Omega (L_z - L_z0)``, and ``E - W_t``
is the Jacobi energy ``E - Omega L_z`` up to a constant.
"""

from __future__ import annotations

from numbers import Integral, Real
from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp
from jaxtyping import Array

__all__ = [
    "call_field",
    "field_power",
    "field_time",
    "resolve_external_time",
]


def resolve_external_time(external_time: Any) -> Optional[tuple]:
    """``external_time`` as ``(t_anchor, k0)``, or ``None`` for a steady field.

    Parameters
    ----------
    external_time : Any
        ``None``; a scalar ``t0`` (a Python number or a 0-d array: the time of
        the start state); or ``(t_anchor, k0)`` with ``k0`` a Python int, the
        start state's step index from ``t_anchor``.

    Returns
    -------
    Optional[tuple]
        ``(t_anchor, k0)``: ``t_anchor`` as given (a Python number stays a
        literal, an array is traced), ``k0`` an ``int``.

    Raises
    ------
    ValueError
        If ``external_time`` is neither a scalar nor such a pair, or ``k0`` is
        not a non-negative int.
    """
    if external_time is None:
        return None
    if isinstance(external_time, tuple):
        if len(external_time) != 2:
            raise ValueError(
                "external_time must be t0 or (t_anchor, k0), got a tuple of "
                f"{len(external_time)}"
            )
        anchor, k0 = external_time
        if isinstance(k0, bool) or not isinstance(k0, Integral) or int(k0) < 0:
            raise ValueError(
                f"external_time's step index k0 must be an int >= 0, got {k0!r}"
            )
        k0 = int(k0)
    else:
        anchor, k0 = external_time, 0
    if not isinstance(anchor, Real) and jnp.ndim(anchor) != 0:
        raise ValueError(
            f"external_time must be a scalar, got shape {tuple(jnp.shape(anchor))}"
        )
    return anchor, k0


def field_time(anchor: Any, index: Any, dt: Array, dtype: Any) -> Array:
    """The time of the field evaluation with step index ``index``.

    ``t_anchor + index * dt`` in ``dtype``: the ONE expression every lane uses
    (the strict scan, the rollout, the runner's start totals), so they agree bit
    for bit.

    Parameters
    ----------
    anchor : Any
        ``t_anchor`` (a Python number or a scalar array).
    index : Any
        The step index from the anchor (``k0 + k``), an int or an ``int32``
        scalar.
    dt : Array
        The timestep, already in ``dtype``.
    dtype : Any
        The state's dtype.

    Returns
    -------
    Array
        A scalar of ``dtype``.
    """
    # the barrier asks XLA not to contract the product into the add (an FMA); the
    # jitted lanes' times agree to the bit (tested), but on CPU the barrier does
    # not survive fusion, so an EAGER evaluation can differ by an ulp (#540)
    step = jax.lax.optimization_barrier(jnp.asarray(index, dtype=dtype) * dt)
    return jnp.asarray(anchor, dtype=dtype) + step


def call_field(
    fn: Callable[..., Array],
    rows: Array,
    params: Any,
    t: Optional[Array],
    timed: bool,
) -> Array:
    """The field at ``rows`` in the form the call opted into.

    Parameters
    ----------
    fn : Callable[..., Array]
        The field.
    rows : Array
        ``[N, 2, 3]`` position and velocity rows.
    params : Any
        Its parameters; ``None`` for the one-argument form.
    t : Optional[Array]
        The time (``timed`` only).
    timed : bool
        ``fn(rows, params, t)``; otherwise ``fn(rows)`` without parameters or
        ``fn(rows, params)`` with them.

    Returns
    -------
    Array
        What ``fn`` returns.
    """
    if timed:
        return fn(rows, params, t)
    if params is None:
        return fn(rows)
    return fn(rows, params)


def field_power(
    potential_fn: Callable[..., Array],
    rows: Array,
    masses: Array,
    params: Any,
    t: Array,
) -> Array:
    """``sum_i m_i dPhi/dt(x_i, t)``: the rate the field does work on the particles.

    The partial derivative in ``t`` at fixed positions, by one forward-mode
    derivative of ``t -> sum_i m_i Phi(x_i, t)``. Summed in ``float64`` where
    x64 is enabled (as the runner's energy sums are), else in the state's dtype.

    Parameters
    ----------
    potential_fn : Callable[..., Array]
        ``potential_fn(rows, params, t) -> [N]``, the potential per unit mass.
    rows : Array
        ``[N, 2, 3]``.
    masses : Array
        ``[N]``.
    params : Any
        The potential's parameters.
    t : Array
        The time, a scalar.

    Returns
    -------
    Array
        A scalar.
    """
    wide = jnp.float64 if jax.config.jax_enable_x64 else jnp.asarray(t).dtype

    def energy(t_in: Array) -> Array:
        phi = jnp.asarray(potential_fn(rows, params, t_in))
        return jnp.sum(jnp.asarray(masses).astype(wide) * phi.astype(wide))

    t = jnp.asarray(t)
    return jax.jvp(energy, (t,), (jnp.ones_like(t),))[1]
