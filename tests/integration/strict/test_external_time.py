"""Time-dependent external fields: ``external_acceleration_fn(state, params, t)`` (#538).

The field takes the time when a call passes ``external_time``
(:mod:`jaccpot.runtime.external_time`); without it every program is the one it
was. Gated here:

* the two-argument form is untouched: a three-argument field that ignores ``t``
  gives the two-argument trajectory bit for bit -- ``strict_run_v2``'s particle
  and state carries and every checkpoint mode of ``differentiable_rollout`` --
  so the clock adds no arithmetic to the state;
* ``differentiable_rollout(external_time=...)`` over ``FusedForceProvider.step``
  is ``strict_run_v2(carry="particles", external_time=...)``, bitwise, in every
  checkpoint mode, with a traced ``dt`` and traced field parameters;
* the integer step index makes the clock independent of the segmentation: two
  chained calls ``(t_anchor, 0)`` and ``(t_anchor, 2)`` are one call of 4 steps,
  bit for bit, the handle's total reused;
* a rigidly rotating quadrupole conserves the Jacobi energy ``E - Omega L_z`` to
  ``O(dt^2)`` while ``E`` itself changes by percents (direct sum, float64);
* the strict lane's work ledger (``external_potential_fn``) is ``Omega dL_z``,
  and the production runner's ``energy_drift`` subtracts it;
* gradients in the field's parameters and in the time anchor through a
  time-dependent field match central differences (measured: ``|AD - FD|`` falls
  as ``h^2`` to ~1e-10 at h = 1e-4 .. 1e-5, then rises with round-off), in
  reverse mode under ``checkpoint=None`` / ``"step"`` / ``"nested"`` and in
  forward mode (``jax.jvp``).

CPU; ``jax.default_backend`` reports ``"gpu"`` for the strict lane, as
``test_grad_rollout_on_provider.py`` does.
"""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.integration.strict import test_grad_rollout_on_provider as gp

#: the rotating quadrupole: confinement k, quadrupole strength eps < k, pattern
#: speed omega
ROT = {"k": 1.0, "eps": 0.3, "omega": 0.5}


@pytest.fixture(autouse=True)
def _lane(monkeypatch):
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    for key in gp._ENV_UNSET:
        monkeypatch.delenv(key, raising=False)


def _rotating_potential(rows, params, t):
    """``Phi = k r^2 / 2 + eps (x'^2 - y'^2) / 2`` in the frame rotating at omega."""
    x, y, z = rows[:, 0, 0], rows[:, 0, 1], rows[:, 0, 2]
    phase = params["omega"] * t
    c, s = jnp.cos(phase), jnp.sin(phase)
    xp, yp = c * x + s * y, -s * x + c * y
    return 0.5 * params["k"] * (x * x + y * y + z * z) + 0.5 * params["eps"] * (
        xp * xp - yp * yp
    )


def _rotating_field(rows, params, t):
    """``-grad Phi`` of :func:`_rotating_potential`."""
    x, y, z = rows[:, 0, 0], rows[:, 0, 1], rows[:, 0, 2]
    phase = params["omega"] * t
    c, s = jnp.cos(phase), jnp.sin(phase)
    xp, yp = c * x + s * y, -s * x + c * y
    k, eps = params["k"], params["eps"]
    ax = -k * x - eps * (xp * c + yp * s)
    ay = -k * y - eps * (xp * s - yp * c)
    return jnp.stack([ax, ay, -k * z], axis=1)


def _harmonic_ignoring_time(rows, params, t):
    del t
    return gp._harmonic_params(rows, params)


def _rot_params(dtype):
    return {key: jnp.asarray(val, dtype) for key, val in ROT.items()}


def _strict_call(solver, state, masses, **kw):
    out, handle, _ = solver.strict_run_v2(
        state=state,
        masses=masses,
        refresh_every=1,
        leaf_size=gp.LEAF,
        max_order=gp.ORDER,
        theta=gp.THETA,
        **{"num_steps": gp.STEPS, "carry": "particles", **kw},
    )
    return out, handle


def _bitwise(got, want):
    got, want = np.asarray(got), np.asarray(want)
    assert got.shape == want.shape
    return int(np.sum(got.view(np.uint8) != want.view(np.uint8)))


def _provider_rollouts(prov, state, masses, *, field, args, external_time, dt):
    """Each checkpoint mode's jitted rollout over ``prov.step``: the final state."""
    from jaccpot.runtime.grad_rollout import check_rollout, differentiable_rollout

    outs = {}
    for checkpoint, inner in gp.MODES:

        @jax.jit
        def run(x0, v0, m, dt_in, args_in):
            return differentiable_rollout(
                prov.step,
                x0,
                v0,
                m,
                dt_in,
                gp.STEPS,
                external_fn=field,
                external_args=args_in,
                external_time=external_time,
                checkpoint=checkpoint,
                inner_steps=inner,
            )

        out = run(state[:, 0], state[:, 1], masses, dt, args)
        check_rollout(out)
        outs[checkpoint] = np.asarray(
            jnp.stack([out.positions, out.velocities], axis=1)
        )
    return outs


# ---------------------------------------------------------------------------
# The two-argument form is untouched.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("carry", ["particles", "state"])
def test_a_field_that_ignores_the_time_is_the_two_argument_form_bitwise(carry):
    """The clock (traced step index, anchor, the scan's index stream) changes no
    bit of the state: the three-argument harmonic pull that ignores ``t`` is the
    two-argument one, in both carries of ``strict_run_v2``."""
    state, masses = gp._system()
    k = {"k": jnp.asarray(gp.K_EXT, jnp.float32)}
    common = dict(dt=gp.DT, add_external=True, external_params=k, carry=carry)
    two, _ = _strict_call(
        gp._solver(),
        state,
        masses,
        external_acceleration_fn=gp._harmonic_params,
        **common,
    )
    three, _ = _strict_call(
        gp._solver(),
        state,
        masses,
        external_acceleration_fn=_harmonic_ignoring_time,
        external_time=(0.37, 5),
        **common,
    )
    assert _bitwise(three, two) == 0


def test_a_field_that_ignores_the_time_is_the_two_argument_rollout_bitwise():
    """Every checkpoint mode of the rollout, against the two-argument rollout and
    against ``strict_run_v2``'s two-argument particle carry."""
    from jaccpot import FusedForceProvider

    state, masses = gp._system()
    k = {"k": jnp.asarray(gp.K_EXT, jnp.float32)}
    want, _ = _strict_call(
        gp._solver(),
        state,
        masses,
        dt=gp.DT,
        add_external=True,
        external_acceleration_fn=gp._harmonic_params,
        external_params=k,
    )
    prov, _ = FusedForceProvider.prepare(
        gp._solver(),
        state[:, 0],
        masses,
        leaf_size=gp.LEAF,
        max_order=gp.ORDER,
        theta=gp.THETA,
    )
    common = dict(args=k, dt=gp.DT)
    two = _provider_rollouts(
        prov,
        state,
        masses,
        field=gp._harmonic_params,
        external_time=None,
        **common,
    )
    three = _provider_rollouts(
        prov,
        state,
        masses,
        field=_harmonic_ignoring_time,
        external_time=0.37,
        **common,
    )
    for mode in two:
        assert _bitwise(two[mode], want) == 0, mode
        assert _bitwise(three[mode], want) == 0, mode


# ---------------------------------------------------------------------------
# The rollout is the particle carry, with the clock.
# ---------------------------------------------------------------------------


def test_the_timed_rollout_is_the_particle_carry():
    """A rotating quadrupole, its parameters, ``dt`` and the anchor traced, the
    start ``k0 = 3`` steps after the anchor: the same field times in both lanes,
    so the same trajectory, bit for bit, in every checkpoint mode."""
    from jaccpot import FusedForceProvider

    state, masses = gp._system()
    params = _rot_params(jnp.float32)
    clock = (jnp.asarray(0.25, jnp.float32), 3)
    dt = jnp.asarray(gp.DT, jnp.float32)
    want, _ = _strict_call(
        gp._solver(),
        state,
        masses,
        dt=dt,
        add_external=True,
        external_acceleration_fn=_rotating_field,
        external_params=params,
        external_time=clock,
    )
    prov, _ = FusedForceProvider.prepare(
        gp._solver(),
        state[:, 0],
        masses,
        leaf_size=gp.LEAF,
        max_order=gp.ORDER,
        theta=gp.THETA,
    )
    got = _provider_rollouts(
        prov,
        state,
        masses,
        field=_rotating_field,
        args=params,
        external_time=clock,
        dt=dt,
    )
    for mode, out in got.items():
        differ = _bitwise(out, want)
        assert differ == 0, f"checkpoint={mode!r}: {differ} bytes differ"
    # and the time matters: another anchor is another trajectory
    other, _ = _strict_call(
        gp._solver(),
        state,
        masses,
        dt=dt,
        add_external=True,
        external_acceleration_fn=_rotating_field,
        external_params=params,
        external_time=(jnp.asarray(1.25, jnp.float32), 3),
    )
    assert _bitwise(other, want) > 0


def test_segments_see_the_times_of_one_call():
    """Two chained calls, ``(t_anchor, 0)`` for 2 steps and ``(t_anchor, 2)`` for 2
    more through the handle (its total reused: same field, parameters and clock),
    are one call of 4 steps, bit for bit; a handle continued at another time
    evaluates the field again instead of reusing its total."""
    state, masses = gp._system()
    params = _rot_params(jnp.float32)
    common = dict(
        dt=gp.DT,
        add_external=True,
        external_acceleration_fn=_rotating_field,
        external_params=params,
        carry_total_acceleration=True,
    )
    solver = gp._solver()
    whole, _ = _strict_call(
        solver, state, masses, num_steps=4, external_time=(0.5, 0), **common
    )
    solver = gp._solver()
    half, handle = _strict_call(
        solver, state, masses, num_steps=2, external_time=(0.5, 0), **common
    )
    assert handle.acceleration is not None
    from jaccpot.runtime.strict_carry import external_field_key

    assert handle.external_key == external_field_key(_rotating_field, (params, 0.5, 2))
    rest, _ = _strict_call(
        solver,
        half,
        masses,
        num_steps=2,
        external_time=(0.5, 2),
        prepared_state=handle,
        **common,
    )
    assert _bitwise(rest, whole) == 0


# ---------------------------------------------------------------------------
# Energy: the Jacobi integral, and the work ledger.
# ---------------------------------------------------------------------------

#: the strict system's masses scaled so the field, not the blobs' self-gravity,
#: sets the dynamics. ``W_t = Omega dL_z`` needs a torque-free self-gravity, and the
#: FMM's is not exactly: measured |W_t - Omega dL_z| / |Omega dL_z| = 3.6e-3,
#: 3.0e-5, 3.1e-7 at mass scales 1e-4, 1e-6, 1e-8 (linear in the self-gravity, flat
#: in dt from 0.02 to 0.005), so at 1e-6 the ledger is checked to 3e-4
WEAK_SELF_GRAVITY = 1e-6
LEDGER_REL = 3e-4

#: the direct-sum system of the energy and gradient tests
N_DIRECT, G_DIRECT, SOFT_DIRECT = 32, 1.0, 0.2


def _direct_system():
    rng = np.random.default_rng(1)
    x = 0.5 * rng.normal(size=(N_DIRECT, 3))
    v = 0.3 * rng.normal(size=(N_DIRECT, 3))
    m = np.full(N_DIRECT, 1.0 / N_DIRECT)
    return tuple(jnp.asarray(a, jnp.float64) for a in (x, v, m))


def _direct_step():
    from jaccpot.runtime.grad_rollout import direct_sum_step_fn

    return direct_sum_step_fn(
        G=G_DIRECT, softening=SOFT_DIRECT, softening_kernel="plummer"
    )


def _energies(x, v, m, t, params):
    """``(E, E_J)``: ``K + W_self + W_ext`` and ``E - Omega L_z`` (fp64)."""
    kin = 0.5 * jnp.sum(m[:, None] * v * v)
    d = x[:, None, :] - x[None, :, :]
    r = jnp.sqrt(jnp.sum(d * d, -1) + SOFT_DIRECT**2)
    off = 1.0 - jnp.eye(m.shape[0])
    w_self = -0.5 * G_DIRECT * jnp.sum(m[:, None] * m[None, :] / r * off)
    w_ext = jnp.sum(m * _rotating_potential(jnp.stack([x, v], 1), params, t))
    lz = jnp.sum(m * (x[:, 0] * v[:, 1] - x[:, 1] * v[:, 0]))
    e = kin + w_self + w_ext
    return float(e), float(e - params["omega"] * lz)


def _jacobi_drift(dt: float, total_time: float = 20.0, segments: int = 20):
    """Max relative change of ``E`` and of ``E_J`` over ``total_time``, sampled at
    the ends of ``segments`` chained rollouts (each continuing the last one's
    acceleration at its own step index)."""
    from jaccpot.runtime.grad_rollout import differentiable_rollout

    x, v, m = _direct_system()
    params = _rot_params(jnp.float64)
    step = _direct_step()
    seg = int(round(total_time / dt / segments))
    run = jax.jit(
        lambda x_in, v_in, a_in, k0: differentiable_rollout(
            step,
            x_in,
            v_in,
            m,
            dt,
            seg,
            acceleration=a_in,
            external_fn=_rotating_field,
            external_args=params,
            external_time=(0.0, k0),
            checkpoint=None,
        ),
        static_argnums=3,
    )
    a = step(x, m)[0] + _rotating_field(jnp.stack([x, v], 1), params, 0.0)
    e0, j0 = _energies(x, v, m, 0.0, params)
    de, dj = 0.0, 0.0
    for i in range(segments):
        out = run(x, v, a, i * seg)
        x, v, a = out.positions, out.velocities, out.acceleration
        e, j = _energies(x, v, m, (i + 1) * seg * dt, params)
        de, dj = max(de, abs(e - e0) / abs(e0)), max(dj, abs(j - j0) / abs(j0))
    return de, dj


def test_the_jacobi_energy_of_a_rotating_field_is_conserved():
    """Over 20 time units (~1.6 pattern turns): ``E`` moves by ~8 % (the field
    does work), ``E_J`` by 8.5e-4 at dt = 0.01 and four times less at dt = 0.005
    -- the integrator's ``O(dt^2)``, so the field saw the right times. A clock off
    by one step (the field a step late) would leave an ``O(dt)`` drift."""
    de, dj = _jacobi_drift(1e-2)
    de_half, dj_half = _jacobi_drift(5e-3)
    assert de > 0.05 and de_half > 0.05
    assert dj < 2e-3, dj
    assert 3.0 < dj / dj_half < 5.0, (dj, dj_half)
    assert de / dj > 50


def test_the_work_ledger_is_omega_times_the_change_in_lz():
    """``strict_run_v2(external_potential_fn=...)``: for a rigidly rotating field
    ``dE/dt = sum m dPhi/dt = Omega dL_z/dt`` (self-gravity exerts no net torque),
    so the scan's trapezoid ``W_t`` is ``Omega (L_z - L_z0)`` up to the step's
    ``O(dt^2)`` and the FMM's torque error (:data:`WEAK_SELF_GRAVITY`)."""
    state, masses = gp._system()
    masses = masses * WEAK_SELF_GRAVITY
    params = _rot_params(jnp.float32)
    num_steps = 40
    out, handle = _strict_call(
        gp._solver(),
        state,
        masses,
        num_steps=num_steps,
        dt=1e-2,
        add_external=True,
        external_acceleration_fn=_rotating_field,
        external_params=params,
        external_time=0.0,
        external_potential_fn=_rotating_potential,
    )
    assert handle.external_work is not None

    def lz(s):
        s = np.asarray(s, np.float64)
        m = np.asarray(masses, np.float64)
        return float(np.sum(m * (s[:, 0, 0] * s[:, 1, 1] - s[:, 0, 1] * s[:, 1, 0])))

    work = float(handle.external_work)
    want = ROT["omega"] * (lz(out) - lz(state))
    assert abs(want) > 1e-8  # 3.7e-7: the field does work
    assert abs(work - want) <= LEDGER_REL * abs(want), (work, want)


# ---------------------------------------------------------------------------
# Gradients through the time-dependent field.
# ---------------------------------------------------------------------------

STEPS_GRAD, DT_GRAD = 40, 1e-2


def _grad_loss(checkpoint, inner=None, ad_mode=None):
    from jaccpot.runtime.grad_rollout import differentiable_rollout

    x, v, m = _direct_system()
    step = _direct_step()
    w = jnp.asarray(np.random.default_rng(5).normal(size=(N_DIRECT, 3)))

    def loss(params, t_anchor):
        out = differentiable_rollout(
            step,
            x,
            v,
            m,
            DT_GRAD,
            STEPS_GRAD,
            external_fn=_rotating_field,
            external_args=params,
            external_time=(t_anchor, 2),
            checkpoint=checkpoint,
            inner_steps=inner,
            ad_mode=ad_mode,
        )
        return jnp.sum(w * out.positions) + jnp.sum(w * out.velocities)

    return loss


#: tests/conftest.py turns XLA:CPU's LLVM loop vectorizer off (a jax 0.11.2 compile
#: stall); under that flag the plain scan's reverse (checkpoint=None) returns a wrong
#: gradient in ``eps`` -- PRE-EXISTING: a two-argument field at a fixed time gives
#: the same wrong number on origin/main (b08cfca, jax 0.10.2, CPU), and "step" /
#: "nested" and the vectorizer left on are right
_VECTORIZER_OFF = "-vectorize-loops=false" in os.environ.get("XLA_FLAGS", "")


@pytest.mark.parametrize(
    "checkpoint,inner",
    [
        pytest.param(
            None,
            None,
            marks=pytest.mark.xfail(
                _VECTORIZER_OFF,
                reason="checkpoint=None's reverse under -vectorize-loops=false "
                "(pre-existing, two-argument fields too)",
                strict=False,
            ),
        ),
        ("step", None),
        ("nested", 7),
    ],
)
def test_gradients_through_a_timed_field_match_finite_differences(checkpoint, inner):
    """``d loss / d(k, eps, omega, t_anchor)`` against central differences at
    h = 1e-5 (measured: |AD - FD| = 1e-10 .. 3e-10 there, 6e-9 .. 4e-8 at
    h = 1e-3, rising again below 1e-6), gate 1e-8 absolute on gradients of
    O(0.1 .. 2)."""
    loss = _grad_loss(checkpoint, inner)
    params = _rot_params(jnp.float64)
    t_anchor = jnp.asarray(0.3, jnp.float64)
    g_params, g_t = jax.jit(jax.grad(loss, argnums=(0, 1)))(params, t_anchor)
    value = jax.jit(loss)
    h = 1e-5
    for name in ROT:
        plus = {**params, name: params[name] + h}
        minus = {**params, name: params[name] - h}
        fd = (value(plus, t_anchor) - value(minus, t_anchor)) / (2 * h)
        assert abs(float(g_params[name]) - float(fd)) < 1e-8, name
    fd_t = (value(params, t_anchor + h) - value(params, t_anchor - h)) / (2 * h)
    assert abs(float(g_t) - float(fd_t)) < 1e-8
    assert abs(float(g_params["omega"])) > 1e-2 and abs(float(g_t)) > 1e-2


def test_the_forward_mode_lane_inherits_the_clock():
    """``ad_mode="forward"`` (``jax.jvp`` through the plain scan): the clock's
    step index is an integer beside the aux, so the tangent lane needs nothing new;
    its directional derivative is the reverse gradient's, to round-off."""
    params = _rot_params(jnp.float64)
    t_anchor = jnp.asarray(0.3, jnp.float64)
    tangent = {
        key: jnp.asarray(val, jnp.float64) for key, val in zip(ROT, (0.3, -0.7, 1.1))
    }
    t_tangent = jnp.asarray(0.9, jnp.float64)
    _, jvp = jax.jit(
        lambda p, t: jax.jvp(
            _grad_loss(None, ad_mode="forward"), (p, t), (tangent, t_tangent)
        )
    )(params, t_anchor)
    g_params, g_t = jax.jit(jax.grad(_grad_loss("step"), argnums=(0, 1)))(
        params, t_anchor
    )
    want = sum(float(g_params[k]) * float(tangent[k]) for k in ROT) + float(
        g_t
    ) * float(t_tangent)
    assert abs(float(jvp) - want) <= 1e-12 * max(1.0, abs(want))


# ---------------------------------------------------------------------------
# The production runner and its gradient plan.
# ---------------------------------------------------------------------------


def _timed_runner(segment, **kw):
    from jaccpot.production import ProductionRunner
    from tests.integration.strict import test_production_runner as tpr

    return ProductionRunner(
        tpr._solver(),
        settings=tpr.SETTINGS,
        segment=segment,
        external_acceleration_fn=_rotating_field,
        external_time_dependent=True,
        **kw,
    )


def test_the_runners_segments_are_one_timed_call():
    """3 x 2 segments from ``t0 = 0.3`` (traced dt and parameters, the runner's
    default) are ONE ``strict_run_v2`` call of 6 steps with ``external_time=0.3``,
    bit for bit; a run continued from the 4-step result finishes on it too."""
    from jaccpot import ForceParams
    from jaccpot.production import SegmentConfig
    from tests.integration.strict import test_production_runner as tpr

    state, masses = tpr._system()
    want, _, _ = tpr._solver().strict_run_v2(
        state=state,
        masses=masses,
        dt=jnp.asarray(tpr.DT, jnp.float32),
        num_steps=6,
        refresh_every=1,
        leaf_size=tpr.LEAF,
        max_order=tpr.ORDER,
        carry="particles",
        add_external=True,
        external_acceleration_fn=_rotating_field,
        external_params=_rot_params(jnp.float32),
        force_params=ForceParams(
            G=jnp.asarray(1.0, jnp.float32),
            eps2=jnp.asarray(tpr.SOFTENING**2, jnp.float32),
        ),
        external_time=0.3,
    )
    segment = SegmentConfig(steps=2, diagnostics_every=0)
    res = _timed_runner(segment).run(
        state, masses, dt=tpr.DT, num_steps=6, t0=0.3, external_params=dict(ROT)
    )
    assert _bitwise(res.state, want) == 0
    runner = _timed_runner(segment)
    part = runner.run(
        state, masses, dt=tpr.DT, num_steps=4, t0=0.3, external_params=dict(ROT)
    )
    rest = runner.run(
        dt=tpr.DT, num_steps=6, restart_from=part, external_params=dict(ROT)
    )
    assert _bitwise(rest.state, want) == 0


def test_the_runners_energy_drift_subtracts_the_fields_work():
    """With the potential and the energy at every edge, each row reports the
    ledger's ``external_work`` and ``energy_drift = (E - W_t - E0) / |E0|``: the
    field pumps ``E`` by far more than that drift, and ``W_t`` is ``Omega dL_z``
    (``test_the_work_ledger_is_omega_times_the_change_in_lz``)."""
    from jaccpot.production import SegmentConfig
    from tests.integration.strict import test_production_runner as tpr

    state, masses = tpr._system()
    masses = masses * WEAK_SELF_GRAVITY
    runner = _timed_runner(
        SegmentConfig(steps=5, diagnostics_every=1, diagnostics_every_energy=1),
        external_potential_fn=_rotating_potential,
    )
    res = runner.run(
        state, masses, dt=1e-2, num_steps=20, t0=0.0, external_params=dict(ROT)
    )
    last = res.edges[-1].diagnostics
    assert last["energy_ok"]
    e0 = res.baselines["energy"]
    work = last["external_work"]
    assert work == res.baselines["external_work"]
    assert last["energy_drift"] == (last["energy"] - work - e0) / abs(e0)
    raw = abs(last["energy"] - e0) / abs(e0)
    assert raw > 20 * abs(last["energy_drift"]), (raw, last["energy_drift"])
    lz = [e.diagnostics["angular_momentum"][2] for e in (res.edges[0], res.edges[-1])]
    assert work == pytest.approx(ROT["omega"] * (lz[1] - lz[0]), rel=LEDGER_REL)


def test_the_gradient_plans_forward_through_a_timed_field_is_the_runners():
    """``gradient_plan`` with ``external_time_dependent``: every segment's rollout
    takes ``(t_anchor, step - step_anchor)`` from the plan's ``clock``, and the
    jitted chain ends on the runner's state and total acceleration
    (``test_runner_gradient_mode.py``'s G1 with the clock; its lane and system,
    3 segments of 2 steps from ``t0 = 0.7``).

    To round-off, not bit for bit (#540): the runner evaluates a segment's start
    total EAGERLY (``strict_run_v2``'s ``_initial_acceleration``), the plan inside
    its jitted program, and XLA contracts multiply-adds into FMAs there -- both the
    start time's ``anchor + index * dt`` (``field_time``'s barrier does not survive
    fusion on CPU) and the rotating field's ``c * x + s * y``. Measured: 1 byte of
    the final state differed with this field, 6 with an FMA-free one (the time).
    The check still pins the clock: one step off moves the end's field phase by
    ``omega dt = 5e-4``, its total acceleration by ``~eps omega dt |x| ~ 1e-4``."""
    from jaccpot.production import ProductionRunner, SegmentConfig
    from jaccpot.runtime.grad_rollout import check_rollout
    from tests.integration.strict import test_grad_rollout_differentiable as g
    from tests.integration.strict import test_runner_gradient_mode as rg

    with pytest.MonkeyPatch.context() as patch:
        for key, value in g._ENV.items():
            patch.setenv(key, value)
        runner = ProductionRunner(
            g._solver(),
            settings=rg._settings("dehnen"),
            segment=SegmentConfig(steps=2, diagnostics_every=0),
            external_acceleration_fn=_rotating_field,
            external_time_dependent=True,
        )
        x, v, m, _ = g._system()
        plan = runner.gradient_plan(
            jnp.stack([x, v], axis=1),
            m,
            dt=g.DT,
            num_steps=6,
            t0=0.7,
            external_params=dict(ROT),
        )
        assert plan.clock == (0.7, 0)
        out = jax.jit(lambda inputs: plan.rollout(inputs))(plan.inputs())
        check_rollout(out, gradient=True)
        got = jnp.stack([out.positions, out.velocities], axis=1)
        np.testing.assert_allclose(got, plan.forward.state, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(
            out.acceleration,
            plan.forward.handle.acceleration,
            rtol=1e-12,
            atol=1e-14,
        )
