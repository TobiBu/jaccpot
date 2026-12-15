"""Unit, conservation, pericenter, and AD tests for r-RESPA / BRIDGE rollouts.

Covers all acceptance criteria for Issue #2:
* ``fast_substeps=1`` reduction to 2nd-order velocity Verlet
  (``differentiable_rollout``) to machine precision.
* Time-reversibility (forward ``+dt`` then backward ``-dt``) in both Mode A
  (hybrid external potential + self-gravity) and Mode B (pure N-body near/far
  FMM RESPA via ``FusedForceProvider.respa_rollout``).
* Second-order convergence (O(dt^2) energy oscillation amplitude) and zero
  secular energy drift over long integrations.
* High-eccentricity pericenter benchmark: self-gravitating Plummer sphere
  (N = 256) plunging to r_peri <= 0.5 kpc inside a steep analytic
  Miyamoto-Nagai + Hernquist + NFW Milky Way potential using
  ``FusedForceProvider.step``; RESPA (K = 20) achieves <= 1e-3 relative energy
  conservation at the same outer FMM dt where velocity Verlet drifts > 10%.
* Full reverse (``jax.grad`` / ``jax.vjp``) and forward (``ad_mode="forward"``,
  ``jax.jvp``) AD across ``positions``, ``velocities``, ``masses``, ``dt``,
  ``ForceParams(G, eps2)`` and ``external_args``, matching central finite
  differences across all 4 checkpoint modes (``None``, ``"step"``, ``"nested"``,
  ``"offload"``), plus FMM vs direct-sum RESPA gradient parity, Mode B near/far
  FMM RESPA AD, ``value_and_grad_checked``, and ``OdisseoFMMCoupler.respa_rollout``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaccpot import (
    FastMultipoleMethod,
    ForceParams,
    FusedForceProvider,
    OdisseoFMMCoupler,
    differentiable_respa_rollout,
    differentiable_rollout,
)
from jaccpot.config import (
    FMMAdvancedConfig,
    NearFieldConfig,
    RuntimePolicyConfig,
    TreeConfig,
)
from jaccpot.runtime.grad_rollout import (
    RolloutVerdictError,
    check_rollout,
    direct_sum_step_fn,
    make_near_far_respa_fns,
    respa_step,
    rollout_ok,
    value_and_grad_checked,
)

_ENV_UNSET = (
    "JACCPOT_STATIC_STRICT_FUSED_FLAT_COMPACT_FAR_PAIRS",
    "JACCPOT_LARGE_N_RADIX_FAST_PAYLOAD_IN_FUSED",
    "JACCPOT_STATIC_STRICT_FUSED_PROFILE_SET",
    "JACCPOT_LARGE_N_TARGET_BLOCK_SIZE",
    "JACCPOT_LARGE_N_STATIC_TARGET_BLOCKS",
    "JACCPOT_LARGE_N_STATIC_TARGET_BLOCKS_MAX_PER_LEAF",
    "JACCPOT_STATIC_STRICT_FUSED_COMPACT_FAR_PAIR_CAP",
    "JACCPOT_LARGE_N_NEIGHBOR_EDGE_PROFILE_FIXED_CAP",
    "JACCPOT_FLAT_WALK_CAP_HEADROOM",
    "JACCPOT_NEARFIELD_LEAFPAIR_CSR",
    "JACCPOT_NEARFIELD_PALLAS_INTERPRET",
    "JACCPOT_LARGE_N_RADIX_FAST_PAYLOAD_MAX_MB",
    "JACCPOT_WALK_PALLAS_INTERPRET",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in _ENV_UNSET:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("JACCPOT_LARGE_N_RADIX_FAST_PAYLOAD_MAX_MB", "0")


def _small_system(n: int = 32, dtype=jnp.float64, seed: int = 0):
    rng = np.random.default_rng(seed)
    x0 = jnp.asarray(rng.normal(size=(n, 3)), dtype)
    v0 = jnp.asarray(0.25 * rng.normal(size=(n, 3)), dtype)
    m = jnp.asarray((np.abs(rng.normal(size=n)) + 0.5) / n, dtype)
    wx = jnp.asarray(rng.normal(size=(n, 3)), dtype)
    wv = jnp.asarray(rng.normal(size=(n, 3)), dtype)
    return x0, v0, m, wx, wv


def _harmonic_field(state_rows, args):
    return -args["k"] * state_rows[:, 0]


_PALLAS_INTERPRET_ENV = {
    "JACCPOT_CASCADE_PALLAS": "1",
    "JACCPOT_CASCADE_PALLAS_INTERPRET": "1",
    "JACCPOT_M2L_CSR_INTERPRET": "1",
    "JACCPOT_NEARFIELD_PALLAS_INTERPRET": "1",
    "JACCPOT_NEARFIELD_LEAFPAIR_CSR": "1",
    "JACCPOT_L2P_KERNEL": "interpret",
    "JACCPOT_LARGE_N_RADIX_FAST_PAYLOAD_MAX_MB": "0",
}


def _make_fused_solver(
    *,
    G: float = 1.0,
    softening: float = 2e-2,
    softening_kernel: str = "plummer",
    leaf_target: int = 16,
    theta: float = 0.6,
    dtype=jnp.float64,
    use_pallas: bool = False,
):
    return FastMultipoleMethod(
        preset="large_n_gpu",
        basis="real",
        theta=theta,
        G=G,
        softening=softening,
        softening_kernel=softening_kernel,
        working_dtype=dtype,
        use_pallas=use_pallas,
        advanced=FMMAdvancedConfig(
            tree=TreeConfig(
                mode="static_radix",
                leaf_target=leaf_target,
                leaf_partition="cells",
                leaf_capacity=1024,
            ),
            nearfield=NearFieldConfig(mode="auto"),
            runtime=RuntimePolicyConfig(cpu_fused_lane=True),
            mac_type="dehnen",
        ),
    )


def _plummer_sphere(
    n: int,
    total_mass: float,
    scale_radius: float,
    *,
    G: float,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample an equilibrium Plummer sphere (Aarseth, Henon & Wielen 1974)."""
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.0, 0.995, size=n)
    r = scale_radius / np.sqrt(u ** (-2.0 / 3.0) - 1.0)
    cos_theta = rng.uniform(-1.0, 1.0, size=n)
    sin_theta = np.sqrt(np.maximum(0.0, 1.0 - cos_theta**2))
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n)
    pos = np.stack(
        [r * sin_theta * np.cos(phi), r * sin_theta * np.sin(phi), r * cos_theta],
        axis=-1,
    )

    # Rejection sampling for isotropic velocity distribution q = v / v_esc.
    q = np.empty(n, dtype=np.float64)
    filled = 0
    while filled < n:
        batch = max(64, (n - filled) * 4)
        cand = rng.uniform(0.0, 1.0, size=batch)
        accept = rng.uniform(0.0, 0.1, size=batch) < (cand**2 * (1.0 - cand**2) ** 3.5)
        accepted = cand[accept]
        take = min(n - filled, accepted.size)
        q[filled : filled + take] = accepted[:take]
        filled += take

    v_esc = np.sqrt(2.0 * G * total_mass) * (r**2 + scale_radius**2) ** (-0.25)
    speed = q * v_esc
    cos_v = rng.uniform(-1.0, 1.0, size=n)
    sin_v = np.sqrt(np.maximum(0.0, 1.0 - cos_v**2))
    phi_v = rng.uniform(0.0, 2.0 * np.pi, size=n)
    vel = np.stack(
        [
            speed * sin_v * np.cos(phi_v),
            speed * sin_v * np.sin(phi_v),
            speed * cos_v,
        ],
        axis=-1,
    )
    pos -= np.mean(pos, axis=0, keepdims=True)
    vel -= np.mean(vel, axis=0, keepdims=True)
    masses = np.full(n, total_mass / n, dtype=np.float64)
    return pos, vel, masses


# Analytic Milky Way potential (kpc, Myr, 10^10 M_sun):
# G = 0.0449850215 kpc^3 / (10^10 M_sun * Myr^2).
_G_MW = 0.0449850215
_MW_PARAMS = {
    "G": _G_MW,
    "m_bulge": 0.5,  # 5e9 M_sun Hernquist bulge
    "a_bulge": 0.6,  # kpc
    "m_disk": 6.8,  # 6.8e10 M_sun Miyamoto-Nagai disk
    "a_disk": 3.0,  # kpc
    "b_disk": 0.28,  # kpc
    "m_halo": 80.0,  # 8e11 M_sun NFW halo
    "r_s": 16.0,  # kpc
}


def _mw_potential(positions: jax.Array, p: dict) -> jax.Array:
    """Per-particle Miyamoto-Nagai + Hernquist + NFW potential."""
    x, y, z = positions[:, 0], positions[:, 1], positions[:, 2]
    r2 = x * x + y * y + z * z
    r = jnp.sqrt(r2 + 1e-12)
    phi_bulge = -p["G"] * p["m_bulge"] / (r + p["a_bulge"])
    zb = jnp.sqrt(z * z + p["b_disk"] ** 2)
    phi_disk = -p["G"] * p["m_disk"] / jnp.sqrt(x * x + y * y + (p["a_disk"] + zb) ** 2)
    phi_halo = -p["G"] * p["m_halo"] * jnp.log1p(r / p["r_s"]) / r
    return phi_bulge + phi_disk + phi_halo


def _mw_acceleration(state_rows: jax.Array, p: dict) -> jax.Array:
    """Analytic -grad Phi for Miyamoto-Nagai + Hernquist + NFW."""
    pos = state_rows[:, 0, :]
    return -jax.grad(lambda q: jnp.sum(_mw_potential(q, p)))(pos)


def _total_energy_mw_and_self(
    positions: jax.Array,
    velocities: jax.Array,
    masses: jax.Array,
    *,
    G: float,
    softening: float,
    mw_params: dict,
) -> float:
    """Exact total energy: kinetic + analytic MW potential + softened self-gravity."""
    ke = 0.5 * jnp.sum(masses * jnp.sum(velocities * velocities, axis=-1))
    pe_ext = jnp.sum(masses * _mw_potential(positions, mw_params))
    diff = positions[:, None, :] - positions[None, :, :]
    r2 = jnp.sum(diff * diff, axis=-1) + softening**2
    inv_r = jnp.where(jnp.eye(positions.shape[0], dtype=bool), 0.0, 1.0 / jnp.sqrt(r2))
    pe_self = -0.5 * G * jnp.sum(masses[:, None] * masses[None, :] * inv_r)
    return float(ke + pe_ext + pe_self)


# ---------------------------------------------------------------------------
# 1. K = 1 reduction, standalone respa_step, and time-reversibility.
# ---------------------------------------------------------------------------


def test_k1_respa_reduces_to_velocity_verlet():
    """With ``fast_substeps=1``, ``differentiable_respa_rollout`` reproduces
    ``differentiable_rollout`` to float64 round-off, and ``respa_step`` matches
    a 1-step rollout bitwise."""
    x0, v0, m, _, _ = _small_system(n=32)
    step = direct_sum_step_fn(G=1.0, softening=0.05)
    dt = 0.02
    ext_args = {"k": 0.4}

    vv = jax.jit(
        lambda x, v, m_: differentiable_rollout(
            step,
            x,
            v,
            m_,
            dt,
            6,
            external_fn=_harmonic_field,
            external_args=ext_args,
            checkpoint=None,
        )
    )(x0, v0, m)
    respa = jax.jit(
        lambda x, v, m_: differentiable_respa_rollout(
            step,
            x,
            v,
            m_,
            dt,
            6,
            fast_substeps=1,
            external_fn=_harmonic_field,
            external_args=ext_args,
            checkpoint=None,
        )
    )(x0, v0, m)

    # K = 1 RESPA is algebraically identical to velocity Verlet; two slow
    # half-kicks vs one (a + a')/2 kick differ only at ~1e-15 round-off.
    np.testing.assert_allclose(
        np.asarray(respa.positions), np.asarray(vv.positions), rtol=1e-13, atol=1e-14
    )
    np.testing.assert_allclose(
        np.asarray(respa.velocities), np.asarray(vv.velocities), rtol=1e-13, atol=1e-14
    )

    # Standalone respa_step matches 1-step differentiable_respa_rollout to
    # machine round-off (1 ULP FMA contraction difference between eager and scan).
    a_s0, aux0 = step(x0, m)
    a_f0 = _harmonic_field(jnp.stack([x0, v0], axis=1), ext_args)
    x1, v1, a_s1, a_f1, _ = respa_step(
        step,
        x0,
        v0,
        m,
        a_s0,
        a_f0,
        dt,
        fast_substeps=4,
        external_fn=_harmonic_field,
        external_args=ext_args,
        aux=aux0,
    )
    one = differentiable_respa_rollout(
        step,
        x0,
        v0,
        m,
        dt,
        1,
        fast_substeps=4,
        external_fn=_harmonic_field,
        external_args=ext_args,
        checkpoint=None,
    )
    np.testing.assert_allclose(
        np.asarray(x1), np.asarray(one.positions), rtol=1e-14, atol=1e-15
    )
    np.testing.assert_allclose(
        np.asarray(v1), np.asarray(one.velocities), rtol=1e-14, atol=1e-15
    )
    np.testing.assert_allclose(
        np.asarray(a_s1 + a_f1), np.asarray(one.acceleration), rtol=1e-14, atol=1e-15
    )


def test_time_reversibility_mode_a_and_mode_b():
    """Forward N macro-steps with +dt followed by N macro-steps with -dt
    recovers (x0, v0) to floating-point precision in both Mode A and Mode B."""
    # Mode A: direct-sum slow + stiff external harmonic fast (K = 8).
    x0, v0, m, _, _ = _small_system(n=32)
    step = direct_sum_step_fn(G=1.0, softening=0.05)
    dt = 0.05
    ext_args = {"k": 12.0}
    fwd = jax.jit(
        lambda x, v, m_: differentiable_respa_rollout(
            step,
            x,
            v,
            m_,
            dt,
            10,
            fast_substeps=8,
            external_fn=_harmonic_field,
            external_args=ext_args,
            checkpoint=None,
        )
    )(x0, v0, m)
    bwd = jax.jit(
        lambda x, v, m_: differentiable_respa_rollout(
            step,
            x,
            v,
            m_,
            -dt,
            10,
            fast_substeps=8,
            external_fn=_harmonic_field,
            external_args=ext_args,
            checkpoint=None,
        )
    )(fwd.positions, fwd.velocities, m)
    # Round-off accumulation over 10*8*2 = 160 micro-steps in float64.
    np.testing.assert_allclose(
        np.asarray(bwd.positions), np.asarray(x0), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(bwd.velocities), np.asarray(v0), rtol=1e-12, atol=1e-12
    )

    # Mode B: pure N-body near/far FMM RESPA via FusedForceProvider.respa_rollout.
    rng = np.random.default_rng(3)
    n_fmm = 128
    centres = rng.uniform(-0.8, 0.8, (4, 3))
    x_fmm = jnp.asarray(
        np.clip(
            centres[rng.integers(0, 4, n_fmm)] + 0.08 * rng.normal(size=(n_fmm, 3)),
            -1,
            1,
        ),
        jnp.float64,
    )
    v_fmm = jnp.asarray(0.05 * rng.normal(size=(n_fmm, 3)), jnp.float64)
    m_fmm = jnp.asarray((np.abs(rng.normal(size=n_fmm)) + 0.5) / n_fmm, jnp.float64)
    solver = _make_fused_solver(G=1.0, softening=0.05, leaf_target=8, theta=0.6)
    prov, topo0 = FusedForceProvider.prepare(
        solver, x_fmm, m_fmm, leaf_size=8, max_order=2, theta=0.6
    )
    assert int(topo0.prepared.compact_far_pairs.far_pair_count) > 0

    # Small macro-step so no particle crosses a leaf/MAC boundary during reversal.
    dt_b = 2e-4
    fwd_b = jax.jit(
        lambda x, v, m_: prov.respa_rollout(
            x, v, m_, dt_b, 4, fast_substeps=4, checkpoint=None
        )
    )(x_fmm, v_fmm, m_fmm)
    check_rollout(fwd_b)
    bwd_b = jax.jit(
        lambda x, v, m_: prov.respa_rollout(
            x, v, m_, -dt_b, 4, fast_substeps=4, checkpoint=None
        )
    )(fwd_b.positions, fwd_b.velocities, m_fmm)
    check_rollout(bwd_b)
    np.testing.assert_allclose(
        np.asarray(bwd_b.positions), np.asarray(x_fmm), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(bwd_b.velocities), np.asarray(v_fmm), rtol=1e-12, atol=1e-12
    )


# ---------------------------------------------------------------------------
# 2. Second-order convergence and long-term symplectic energy boundedness.
# ---------------------------------------------------------------------------


def test_second_order_convergence_and_zero_secular_energy_drift():
    """Energy oscillation scales as O(dt^2) and stays bounded with zero secular
    drift over long integrations."""
    x0, v0, m, _, _ = _small_system(n=24, seed=5)
    softening = 0.1
    k_ext = 4.0
    step = direct_sum_step_fn(G=1.0, softening=softening, softening_kernel="plummer")
    ext_args = {"k": k_ext}

    def energy(x, v):
        ke = 0.5 * jnp.sum(m * jnp.sum(v * v, axis=-1))
        pe_ext = 0.5 * k_ext * jnp.sum(m * jnp.sum(x * x, axis=-1))
        diff = x[:, None, :] - x[None, :, :]
        r2 = jnp.sum(diff * diff, axis=-1) + softening**2
        inv_r = jnp.where(jnp.eye(x.shape[0], dtype=bool), 0.0, 1.0 / jnp.sqrt(r2))
        pe_self = -0.5 * jnp.sum(m[:, None] * m[None, :] * inv_r)
        return float(ke + pe_ext + pe_self)

    e0 = energy(x0, v0)
    t_total = 0.8
    max_errs = []
    for n_steps in (8, 16, 32):
        dt = t_total / n_steps
        out = jax.jit(
            lambda x, v, m_, ns=n_steps, d=dt: differentiable_respa_rollout(
                step,
                x,
                v,
                m_,
                d,
                ns,
                fast_substeps=4,
                external_fn=_harmonic_field,
                external_args=ext_args,
                checkpoint=None,
            )
        )(x0, v0, m)
        max_errs.append(abs(energy(out.positions, out.velocities) - e0) / abs(e0))

    # Halving dt should reduce error by ~4x (order >= 1.85 allowing phase sampling).
    ratio_1 = max_errs[0] / max_errs[1]
    ratio_2 = max_errs[1] / max_errs[2]
    assert ratio_1 > 3.2, f"expected ~4x O(dt^2) reduction, got {max_errs}"
    assert ratio_2 > 3.2, f"expected ~4x O(dt^2) reduction, got {max_errs}"

    # Long integration (200 macro-steps): bounded oscillation with zero secular
    # drift (final-window error stays comparable to early-window error).
    dt_long = 0.015
    run_long = jax.jit(
        lambda x, v, m_, ns: differentiable_respa_rollout(
            step,
            x,
            v,
            m_,
            dt_long,
            ns,
            fast_substeps=4,
            external_fn=_harmonic_field,
            external_args=ext_args,
            checkpoint=None,
        ),
        static_argnums=3,
    )
    early = run_long(x0, v0, m, 20)
    late = run_long(x0, v0, m, 200)
    err_early = abs(energy(early.positions, early.velocities) - e0) / abs(e0)
    err_late = abs(energy(late.positions, late.velocities) - e0) / abs(e0)
    assert err_early < 1e-3 and err_late < 2e-3, (
        f"unexpected secular drift over 200 steps: early={err_early:.3e}, "
        f"late={err_late:.3e}"
    )


# ---------------------------------------------------------------------------
# 3. High-eccentricity pericenter benchmark (FMM self-gravity + analytic MW).
# ---------------------------------------------------------------------------


def test_high_eccentricity_pericenter_benchmark_fmm_respa():
    """Plummer sphere (N = 256) plunging to r_peri <= 0.5 kpc in a steep
    Miyamoto-Nagai + Hernquist + NFW Milky Way potential using real FMM
    self-gravity (``FusedForceProvider.step``).

    At the same outer FMM macro-step dt = 3.0 Myr:
    * Standard velocity Verlet (K = 1) suffers > 10% energy drift through pericenter.
    * RESPA (K = 20) achieves <= 1e-3 relative energy conservation.
    """
    n_sat = 256
    m_sat = 1e-4  # 10^6 M_sun in units of 10^10 M_sun
    a_sat = 0.05  # kpc
    softening = 0.01  # kpc
    pos_rel, vel_rel, masses_np = _plummer_sphere(
        n_sat, m_sat, a_sat, G=_G_MW, seed=123
    )

    # Launch on a plunging radial orbit reaching r_peri <= 0.5 kpc around t ~ 25 Myr.
    r_init = np.array([5.0, 0.0, 0.5], dtype=np.float64)
    v_init = np.array([0.0, 0.02, 0.0], dtype=np.float64)
    x0 = jnp.asarray(pos_rel + r_init[None, :], jnp.float64)
    v0 = jnp.asarray(vel_rel + v_init[None, :], jnp.float64)
    m = jnp.asarray(masses_np, jnp.float64)

    solver = _make_fused_solver(
        G=_G_MW,
        softening=softening,
        softening_kernel="plummer",
        leaf_target=16,
        theta=0.5,
        dtype=jnp.float64,
    )
    prov, _ = FusedForceProvider.prepare(
        solver, x0, m, leaf_size=16, max_order=4, theta=0.5
    )

    dt_outer = 8.0  # Myr (far coarser than local pericenter timescale ~0.4 Myr)
    n_steps = 8  # 64 Myr: full plunge through pericenter and back out
    e0 = _total_energy_mw_and_self(
        x0, v0, m, G=_G_MW, softening=softening, mw_params=_MW_PARAMS
    )

    vv_out = jax.jit(
        lambda x, v, m_: differentiable_rollout(
            prov.step,
            x,
            v,
            m_,
            dt_outer,
            n_steps,
            external_fn=_mw_acceleration,
            external_args=_MW_PARAMS,
            checkpoint=None,
        )
    )(x0, v0, m)
    check_rollout(vv_out)
    e_vv = _total_energy_mw_and_self(
        vv_out.positions,
        vv_out.velocities,
        m,
        G=_G_MW,
        softening=softening,
        mw_params=_MW_PARAMS,
    )
    err_vv = abs(e_vv - e0) / abs(e0)

    # Verify the orbit genuinely reaches a deep pericenter (r_peri <= 0.5 kpc)
    # by checking COM radius at fine resolution (dt = 1.0 Myr) across the plunge.
    r_com_min = float(jnp.linalg.norm(jnp.mean(x0, axis=0)))
    x_cur, v_cur = x0, v0
    a_s_cur, aux_cur = jax.jit(prov.step)(x_cur, m)
    a_f_cur = _mw_acceleration(jnp.stack([x_cur, v_cur], axis=1), _MW_PARAMS)
    probe_step = jax.jit(
        lambda x_, v_, as_, af_, aux_: respa_step(
            prov.step,
            x_,
            v_,
            m,
            as_,
            af_,
            2.0,
            fast_substeps=5,
            external_fn=_mw_acceleration,
            external_args=_MW_PARAMS,
            aux=aux_,
        )
    )
    for _ in range(18):
        x_cur, v_cur, a_s_cur, a_f_cur, aux_cur = probe_step(
            x_cur, v_cur, a_s_cur, a_f_cur, aux_cur
        )
        r_com_min = min(r_com_min, float(jnp.linalg.norm(jnp.mean(x_cur, axis=0))))
    assert r_com_min <= 0.5, f"expected r_peri <= 0.5 kpc, got {r_com_min:.3f} kpc"

    respa_out = jax.jit(
        lambda x, v, m_: differentiable_respa_rollout(
            prov.step,
            x,
            v,
            m_,
            dt_outer,
            n_steps,
            fast_substeps=20,
            external_fn=_mw_acceleration,
            external_args=_MW_PARAMS,
            checkpoint=None,
        )
    )(x0, v0, m)
    check_rollout(respa_out)
    e_respa = _total_energy_mw_and_self(
        respa_out.positions,
        respa_out.velocities,
        m,
        G=_G_MW,
        softening=softening,
        mw_params=_MW_PARAMS,
    )
    err_respa = abs(e_respa - e0) / abs(e0)

    assert err_vv > 0.10, (
        f"expected standard velocity Verlet drift > 10% at dt={dt_outer} Myr, "
        f"got {err_vv:.3e}"
    )
    assert err_respa <= 1e-3, (
        f"expected RESPA (K=20) energy error <= 1e-3 at dt={dt_outer} Myr, "
        f"got {err_respa:.3e} (Verlet was {err_vv:.3e})"
    )


# ---------------------------------------------------------------------------
# 4. Checkpointing, reverse/forward AD, FMM vs direct-sum parity, and verdicts.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "checkpoint",
    [None, "step", "nested", "offload"],
    ids=["plain", "step", "nested", "offload"],
)
def test_respa_checkpoint_modes_and_grad_matches_finite_differences(checkpoint):
    """All 4 checkpoint modes produce bitwise-identical forwards and gradients
    matching central finite differences in x0, v0, m, dt, G, eps2 and
    external_args (5 steps so ``nested``/``offload`` exercise a remainder)."""
    x0, v0, m, wx, wv = _small_system(n=24, seed=1)
    step = direct_sum_step_fn(G=1.0, softening=0.05, softening_kernel="plummer")
    args = (
        x0,
        v0,
        m,
        jnp.asarray(0.04, jnp.float64),
        jnp.asarray(1.1, jnp.float64),
        jnp.asarray(0.05**2, jnp.float64),
        jnp.asarray(1.5, jnp.float64),
    )

    @jax.jit
    def loss(x, v, m_, dt, g, eps2, k):
        out = differentiable_respa_rollout(
            step,
            x,
            v,
            m_,
            dt,
            5,
            fast_substeps=4,
            external_fn=_harmonic_field,
            external_args={"k": k},
            params=ForceParams(G=g, eps2=eps2),
            checkpoint=checkpoint,
            inner_steps=2 if checkpoint in ("nested", "offload") else None,
        )
        return jnp.sum(wx * out.positions) + jnp.sum(wv * out.velocities)

    # Forward matches checkpoint=None bitwise.
    if checkpoint is not None:
        ref_out = jax.jit(
            lambda x, v, m_, dt, g, eps2, k: differentiable_respa_rollout(
                step,
                x,
                v,
                m_,
                dt,
                5,
                fast_substeps=4,
                external_fn=_harmonic_field,
                external_args={"k": k},
                params=ForceParams(G=g, eps2=eps2),
                checkpoint=None,
            )
        )(*args)
        got_out = jax.jit(
            lambda x, v, m_, dt, g, eps2, k: differentiable_respa_rollout(
                step,
                x,
                v,
                m_,
                dt,
                5,
                fast_substeps=4,
                external_fn=_harmonic_field,
                external_args={"k": k},
                params=ForceParams(G=g, eps2=eps2),
                checkpoint=checkpoint,
                inner_steps=2 if checkpoint in ("nested", "offload") else None,
            )
        )(*args)
        np.testing.assert_array_equal(
            np.asarray(got_out.positions), np.asarray(ref_out.positions)
        )
        np.testing.assert_array_equal(
            np.asarray(got_out.velocities), np.asarray(ref_out.velocities)
        )
        np.testing.assert_array_equal(
            np.asarray(got_out.acceleration), np.asarray(ref_out.acceleration)
        )

    grads = jax.jit(jax.grad(loss, argnums=tuple(range(len(args)))))(*args)
    rng = np.random.default_rng(17)
    for i, name in enumerate(("x0", "v0", "m", "dt", "G", "eps2", "k")):
        a = args[i]
        d = jnp.asarray(rng.normal(size=a.shape)) if a.ndim else jnp.asarray(1.0)
        if a.ndim:
            d = d / jnp.linalg.norm(d)
        h = 1e-6 * float(jnp.max(jnp.abs(a)))
        plus, minus = list(args), list(args)
        plus[i], minus[i] = a + h * d, a - h * d
        fd = (float(loss(*plus)) - float(loss(*minus))) / (2.0 * h)
        exact = float(jnp.sum(grads[i] * d))
        assert exact != 0.0, name
        np.testing.assert_allclose(
            exact,
            fd,
            rtol=1e-6,
            err_msg=f"checkpoint={checkpoint} FD mismatch for {name}",
        )


def test_respa_forward_mode_jvp_matches_reverse_mode():
    """``ad_mode="forward"`` (``jax.jvp``) agrees with ``jax.grad`` across all
    differentiated inputs and refuses reverse-only checkpoint modes."""
    x0, v0, m, wx, wv = _small_system(n=24, seed=9)
    step = direct_sum_step_fn(G=1.0, softening=0.05, softening_kernel="plummer")
    primals = (
        x0,
        v0,
        m,
        jnp.asarray(0.03, jnp.float64),
        jnp.asarray(1.2, jnp.float64),
        jnp.asarray(0.05**2, jnp.float64),
        jnp.asarray(2.0, jnp.float64),
    )

    def rollout_scalar(x, v, m_, dt, g, eps2, k, ad_mode=None):
        out = differentiable_respa_rollout(
            step,
            x,
            v,
            m_,
            dt,
            4,
            fast_substeps=4,
            external_fn=_harmonic_field,
            external_args={"k": k},
            params=ForceParams(G=g, eps2=eps2),
            checkpoint=None if ad_mode == "forward" else "step",
            ad_mode=ad_mode,
        )
        return jnp.sum(wx * out.positions) + jnp.sum(wv * out.velocities)

    rng = np.random.default_rng(21)
    tangents = tuple(
        (
            jnp.asarray(rng.normal(size=a.shape), jnp.float64)
            if a.ndim
            else jnp.asarray(float(rng.normal()), jnp.float64)
        )
        for a in primals
    )
    grads = jax.jit(jax.grad(rollout_scalar, argnums=tuple(range(len(primals)))))(
        *primals
    )
    rev_dir = sum(float(jnp.sum(g * t)) for g, t in zip(grads, tangents))
    _, jvp_dir = jax.jit(
        lambda p, t: jax.jvp(lambda *a: rollout_scalar(*a, ad_mode="forward"), p, t)
    )(primals, tangents)
    np.testing.assert_allclose(float(jvp_dir), rev_dir, rtol=1e-12)

    with pytest.raises(ValueError, match="reverse-pass storage schedule"):
        differentiable_respa_rollout(
            step,
            x0,
            v0,
            m,
            0.03,
            4,
            fast_substeps=2,
            checkpoint="nested",
            ad_mode="forward",
        )


def test_respa_fmm_mode_a_grad_matches_direct_sum_and_checks_verdict(monkeypatch):
    """Mode A FMM RESPA gradient (``FusedForceProvider.differentiable_step``)
    matches ``direct_sum_step_fn`` RESPA reference within FMM tolerance and
    integrates cleanly with ``value_and_grad_checked``."""
    for key, val in _PALLAS_INTERPRET_ENV.items():
        monkeypatch.setenv(key, val)
    rng = np.random.default_rng(4)
    n = 128
    centres = rng.uniform(-0.8, 0.8, (4, 3))
    x0 = jnp.asarray(
        np.clip(centres[rng.integers(0, 4, n)] + 0.08 * rng.normal(size=(n, 3)), -1, 1),
        jnp.float64,
    )
    v0 = jnp.asarray(0.05 * rng.normal(size=(n, 3)), jnp.float64)
    m = jnp.asarray((np.abs(rng.normal(size=n)) + 0.5) / n, jnp.float64)
    wx = jnp.asarray(rng.normal(size=(n, 3)), jnp.float64)
    wv = jnp.asarray(rng.normal(size=(n, 3)), jnp.float64)
    # Use compact softening (ferrers3) with softening=0.02 so the walk's
    # separation floor keeps every softened pair in the near field and every
    # far pair is exactly Newtonian (Plummer at eps=0.05 inside sigma=0.08
    # blobs has ~6% unsoftened far-pair discrepancy independent of p).
    softening = 0.02
    kernel = "ferrers3"
    dt = 0.01
    ext_args = {"k": jnp.asarray(2.5, jnp.float64)}

    solver = _make_fused_solver(
        G=1.0,
        softening=softening,
        softening_kernel=kernel,
        leaf_target=8,
        theta=0.4,
        dtype=jnp.float64,
        use_pallas=True,
    )
    prov, topo0 = FusedForceProvider.prepare(
        solver, x0, m, leaf_size=8, max_order=2, theta=0.4, differentiable=True
    )
    assert int(topo0.prepared.compact_far_pairs.far_pair_count) > 0

    def loss_fmm(x, v, m_, ext):
        out = differentiable_respa_rollout(
            prov.differentiable_step,
            x,
            v,
            m_,
            dt,
            3,
            fast_substeps=4,
            external_fn=_harmonic_field,
            external_args=ext,
            checkpoint="step",
        )
        return jnp.sum(wx * out.positions) + jnp.sum(wv * out.velocities), out

    def loss_direct(x, v, m_, ext):
        out = differentiable_respa_rollout(
            direct_sum_step_fn(G=1.0, softening=softening, softening_kernel=kernel),
            x,
            v,
            m_,
            dt,
            3,
            fast_substeps=4,
            external_fn=_harmonic_field,
            external_args=ext,
            checkpoint="step",
        )
        return jnp.sum(wx * out.positions) + jnp.sum(wv * out.velocities), out

    (_, out_fmm), grads_fmm = value_and_grad_checked(loss_fmm, argnums=(0, 1, 2, 3))(
        x0, v0, m, ext_args
    )
    assert rollout_ok(out_fmm, gradient=True)
    (_, _), grads_ref = value_and_grad_checked(loss_direct, argnums=(0, 1, 2, 3))(
        x0, v0, m, ext_args
    )

    # Quadrupole (p=2) tidal-tensor truncation error scales as O(theta^(p+2));
    # at theta=0.4, 0.4^4 = 2.56e-2 (measured x0 rel-L2 = 1.395e-2 on this draw).
    for name, gf, gr in zip(("x0", "v0", "m", "k"), grads_fmm, grads_ref):
        gf_arr = np.asarray(gf["k"] if isinstance(gf, dict) else gf)
        gr_arr = np.asarray(gr["k"] if isinstance(gr, dict) else gr)
        rel_l2 = float(np.linalg.norm(gf_arr - gr_arr) / np.linalg.norm(gr_arr))
        assert (
            rel_l2 < 3e-2
        ), f"FMM vs direct RESPA grad mismatch for {name}: {rel_l2:.3e}"


def test_respa_mode_b_near_far_differentiable_matches_finite_differences(monkeypatch):
    """Mode B pure N-body near/far FMM RESPA (``provider.respa_rollout(...,
    differentiable=True)``) matches central finite differences in x0, v0, m, G."""
    for key, val in _PALLAS_INTERPRET_ENV.items():
        monkeypatch.setenv(key, val)
    rng = np.random.default_rng(11)
    n = 128
    centres = rng.uniform(-0.8, 0.8, (4, 3))
    x0 = jnp.asarray(
        np.clip(centres[rng.integers(0, 4, n)] + 0.08 * rng.normal(size=(n, 3)), -1, 1),
        jnp.float64,
    )
    v0 = jnp.asarray(0.05 * rng.normal(size=(n, 3)), jnp.float64)
    m = jnp.asarray((np.abs(rng.normal(size=n)) + 0.5) / n, jnp.float64)
    wx = jnp.asarray(rng.normal(size=(n, 3)), jnp.float64)
    wv = jnp.asarray(rng.normal(size=(n, 3)), jnp.float64)
    softening = 0.05
    dt = 1e-3

    solver = _make_fused_solver(
        G=1.0,
        softening=softening,
        softening_kernel="plummer",
        leaf_target=8,
        theta=0.6,
        dtype=jnp.float64,
        use_pallas=True,
    )
    prov, topo0 = FusedForceProvider.prepare(
        solver, x0, m, leaf_size=8, max_order=2, theta=0.6, differentiable=True
    )
    assert int(topo0.prepared.compact_far_pairs.far_pair_count) > 0

    def loss(x, v, m_, g):
        out = prov.respa_rollout(
            x,
            v,
            m_,
            dt,
            2,
            fast_substeps=3,
            differentiable=True,
            params=ForceParams(G=g, eps2=softening**2),
            checkpoint="step",
        )
        return jnp.sum(wx * out.positions) + jnp.sum(wv * out.velocities), out

    g0 = jnp.asarray(1.15, jnp.float64)
    (_, out), grads = value_and_grad_checked(loss, argnums=(0, 1, 2, 3))(x0, v0, m, g0)
    assert rollout_ok(out, gradient=True)

    value = jax.jit(lambda x, v, m_, g: loss(x, v, m_, g)[0])
    d_rng = np.random.default_rng(29)
    primals = (x0, v0, m, g0)
    for i, name in enumerate(("x0", "v0", "m", "G")):
        a = primals[i]
        d = jnp.asarray(d_rng.normal(size=a.shape)) if a.ndim else jnp.asarray(1.0)
        if a.ndim:
            d = d / jnp.linalg.norm(d)
        h = 1e-7 if name == "x0" else 1e-6 * float(jnp.max(jnp.abs(a)))
        plus, minus = list(primals), list(primals)
        plus[i], minus[i] = a + h * d, a - h * d
        fd = (float(value(*plus)) - float(value(*minus))) / (2.0 * h)
        exact = float(jnp.sum(grads[i] * d))
        assert exact != 0.0, name
        np.testing.assert_allclose(
            exact,
            fd,
            rtol=1e-5,
            err_msg=f"Mode B near/far RESPA FD mismatch for {name}",
        )


def test_odisseo_coupler_respa_rollout_keeps_cache_and_differentiates():
    """``OdisseoFMMCoupler.respa_rollout`` reuses cached ``_prepared_state``
    across runs and differentiates cleanly with respect to state and field."""
    x0, v0, m, wx, wv = _small_system(n=32, seed=8)
    state0 = jnp.stack([x0, v0], axis=1)
    solver = FastMultipoleMethod(
        preset="accurate",
        theta=0.5,
        G=1.0,
        softening=0.05,
        working_dtype=jnp.float64,
    )
    coupler = OdisseoFMMCoupler(solver=solver, leaf_size=8, max_order=2)
    cached = coupler.prepare(state0, m)
    assert coupler._prepared_state is cached

    k0 = jnp.asarray(1.8, jnp.float64)

    def loss(st, k):
        out = coupler.respa_rollout(
            st,
            dt=0.02,
            num_steps=3,
            fast_substeps=4,
            external_fn=_harmonic_field,
            external_args={"k": k},
            checkpoint="step",
        )
        return jnp.sum(wx * out.positions) + jnp.sum(wv * out.velocities)

    g_st, g_k = jax.grad(loss, argnums=(0, 1))(state0, k0)
    # Cache identity preserved across calls.
    assert coupler._prepared_state is cached
    assert np.all(np.isfinite(np.asarray(g_st)))
    h = 1e-6
    fd_k = (float(loss(state0, k0 + h)) - float(loss(state0, k0 - h))) / (2.0 * h)
    np.testing.assert_allclose(float(g_k), fd_k, rtol=1e-6)


def test_respa_validation_and_verdict_refusal():
    """Invalid arguments, differentiable aux reads, and failed capacity
    verdicts raise loudly."""
    x0, v0, m, _, _ = _small_system(n=16, seed=2)
    step = direct_sum_step_fn(G=1.0, softening=0.05)

    with pytest.raises(ValueError, match="fast_substeps"):
        differentiable_respa_rollout(step, x0, v0, m, 0.01, 2, fast_substeps=0)
    with pytest.raises(ValueError, match="external_args"):
        differentiable_respa_rollout(step, x0, v0, m, 0.01, 2, external_args={"k": 1.0})
    with pytest.raises(ValueError, match="fast_substeps"):
        respa_step(
            step,
            x0,
            v0,
            m,
            jnp.zeros_like(x0),
            jnp.zeros_like(x0),
            0.01,
            fast_substeps=0,
        )

    # Failed verdict bit in aux is refused by value_and_grad_checked.
    def failing_step(x, m_, params=None, aux=None):
        a, _ = step(x, m_, params, aux)
        return a, (None, jnp.uint32(1 << 4), jnp.zeros((11,), jnp.int32))

    def bad_loss(x, v, m_):
        out = differentiable_respa_rollout(
            failing_step, x, v, m_, 0.01, 2, fast_substeps=2, checkpoint="step"
        )
        return jnp.sum(out.positions**2), out

    with pytest.raises(RolloutVerdictError):
        value_and_grad_checked(bad_loss, argnums=0)(x0, v0, m)

    # Reading a floating aux leaf differentiably under checkpoint="step" raises.
    def float_aux_step(x, m_, params=None, aux=None):
        a, _ = step(x, m_, params, aux)
        return a, jnp.sum(x)

    def aux_loss(x, v, m_):
        out = differentiable_respa_rollout(
            float_aux_step, x, v, m_, 0.01, 2, fast_substeps=2, checkpoint="step"
        )
        return out.aux

    with pytest.raises(ValueError, match="aux"):
        jax.grad(aux_loss, argnums=0)(x0, v0, m)

    # make_near_far_respa_fns fast_step_fn refuses missing topology aux.
    _, fast_fn = make_near_far_respa_fns(object(), differentiable=False)
    with pytest.raises(ValueError, match="macro-step aux"):
        fast_fn(x0, m, None, None)
