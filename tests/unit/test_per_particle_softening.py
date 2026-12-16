"""Unit and integration tests for per-particle / per-species gravitational softening."""

from __future__ import annotations

import os
from contextlib import contextmanager

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaccpot
from jaccpot import (
    FastMultipoleMethod,
    FMMAdvancedConfig,
    ForceParams,
    FusedForceProvider,
    OdisseoFMMCoupler,
    RuntimePolicyConfig,
    TreeConfig,
    direct_sum_gravitational_acceleration,
    softening_from_species,
)
from jaccpot.mutual.force import build_mutual_state, mutual_weighted_accelerations
from jaccpot.mutual.topology import build_mutual_topology
from jaccpot.pallas.nearfield_fused_leaf import (
    nearfield_fused_leaf_jax,
    nearfield_fused_leaf_pallas,
    nearfield_leafpair_jax,
    nearfield_leafpair_pallas,
)
from jaccpot.pallas.nearfield_leafpair_csr import (
    build_leafpair_chunk_table,
    leafpair_chunk_capacity,
    nearfield_leafpair_csr_pallas,
    nearfield_leafpair_csr_pallas_cvjp,
    nearfield_leafpair_csr_sorted_direct_pallas,
)
from jaccpot.pallas.nearfield_leafpair_csr_direct_vjp import (
    nearfield_leafpair_csr_sorted_direct_pallas_cvjp,
)
from jaccpot.pallas.nearfield_mutual import (
    mutual_leafpair_block_per_particle_cvjp,
    mutual_leafpair_block_per_particle_pallas,
)
from jaccpot.runtime.fused_topology import OVERFLOW_PARAMS
from jaccpot.softening import SOFTENING_COMBINES, SOFTENING_KERNELS, support_factor


@contextmanager
def _env_vars(**updates: str):
    old = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            os.environ[k] = v
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _two_species_system(
    seed: int = 0,
    n_dm: int = 24,
    n_star: int = 40,
    eps_dm: float = 0.3,
    eps_star: float = 0.02,
    m_dm: float = 10.0,
    m_star: float = 0.2,
    dtype=jnp.float64,
):
    """Build a compact two-species galaxy-like test system (heavy DM + light stars)."""
    rng = np.random.default_rng(seed)
    pos_dm = rng.normal(0.0, 1.2, size=(n_dm, 3))
    pos_star = rng.normal(0.0, 0.35, size=(n_star, 3))
    positions = jnp.asarray(np.concatenate([pos_dm, pos_star], axis=0), dtype=dtype)
    species = jnp.asarray(
        np.concatenate(
            [np.zeros(n_dm, dtype=np.int32), np.ones(n_star, dtype=np.int32)]
        )
    )
    masses = jnp.asarray(
        np.concatenate(
            [
                np.full(n_dm, m_dm, dtype=np.float64),
                np.full(n_star, m_star, dtype=np.float64),
            ]
        ),
        dtype=dtype,
    )
    softening = softening_from_species(species, [eps_dm, eps_star], dtype=dtype)
    return positions, masses, softening, species


def _central_fd_scalar(fn, x, eps=1e-6):
    x_np = np.asarray(x, dtype=np.float64)
    grad = np.zeros_like(x_np)
    it = np.nditer(x_np, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        xp = x_np.copy()
        xm = x_np.copy()
        xp[idx] += eps
        xm[idx] -= eps
        grad[idx] = (float(fn(jnp.asarray(xp))) - float(fn(jnp.asarray(xm)))) / (
            2.0 * eps
        )
        it.iternext()
    return grad


def _assert_directional_fd(
    fn,
    x,
    grad_x,
    *,
    seed: int = 0,
    n_dirs: int = 2,
    eps: float = 1e-6,
    rtol: float = 1e-5,
    atol: float = 1e-6,
):
    rng = np.random.default_rng(seed)
    x_np = np.asarray(x, dtype=np.float64)
    g_np = np.asarray(grad_x, dtype=np.float64)
    assert np.all(np.isfinite(g_np))
    for _ in range(n_dirs):
        d = rng.normal(0.0, 1.0, size=x_np.shape)
        d = d / (np.linalg.norm(d) + 1e-12)
        fd = (
            float(fn(jnp.asarray(x_np + eps * d)))
            - float(fn(jnp.asarray(x_np - eps * d)))
        ) / (2.0 * eps)
        ad = float(np.sum(g_np * d))
        assert ad == pytest.approx(fd, rel=rtol, abs=atol)


# ---------------------------------------------------------------------------
# 1. API helpers, validation, and explicit NotImplementedError guards
# ---------------------------------------------------------------------------


def test_softening_from_species_and_validation():
    species = jnp.array([0, 1, 0, 2, 1], dtype=jnp.int32)
    soft = softening_from_species(species, [0.3, 0.02, 0.05], dtype=jnp.float64)
    np.testing.assert_allclose(np.asarray(soft), [0.3, 0.02, 0.3, 0.05, 0.02])

    with pytest.raises(ValueError, match=">= 0|non-negative"):
        softening_from_species(species, [0.3, -0.01, 0.05])
    with pytest.raises(ValueError, match="out of bounds|out of range"):
        softening_from_species(jnp.array([0, 3], dtype=jnp.int32), [0.3, 0.02])
    with pytest.raises(ValueError, match=">= 0|non-negative"):
        FastMultipoleMethod(softening=jnp.array([0.1, -0.2]))
    with pytest.raises(ValueError, match="scalar or a 1D|scalar or 1D"):
        FastMultipoleMethod(softening=jnp.ones((2, 2)))
    with pytest.raises(ValueError, match="softening_combine"):
        FastMultipoleMethod(softening=0.1, softening_combine="harmonic")

    pos, mass, soft_ok, _ = _two_species_system(n_dm=8, n_star=8)
    solver = FastMultipoleMethod(
        preset="accurate", softening=jnp.ones((len(pos) + 1,), dtype=jnp.float64) * 0.1
    )
    with pytest.raises(ValueError, match="shape|length"):
        solver.prepare_state(pos, mass, leaf_size=8, max_order=2)


def test_distributed_and_derivatives_explicitly_refuse_per_particle():
    from jaccpot.distributed.cross import (
        cross_near_acceleration,
        cross_near_acceleration_direct,
    )
    from jaccpot.distributed.cross_vjp import cross_near_direct_cvjp

    soft_1d = jnp.array([0.1, 0.2, 0.3, 0.4], dtype=jnp.float64)
    dummy_near = {
        "particles": jnp.zeros((1, 4)),
        "row_start": jnp.zeros((1,), dtype=jnp.int32),
        "row_count": jnp.zeros((1,), dtype=jnp.int32),
    }
    with pytest.raises(NotImplementedError, match="per-particle"):
        cross_near_acceleration(
            dummy_near,
            jnp.zeros((1, 4, 3)),
            jnp.ones((1, 4)),
            jnp.ones((1, 4), dtype=bool),
            jnp.zeros((1, 4), dtype=jnp.int32),
            4,
            0,
            softening_sq=soft_1d,
            G=jnp.asarray(1.0),
        )
    with pytest.raises(NotImplementedError, match="per-particle"):
        cross_near_acceleration_direct(
            dummy_near,
            jnp.zeros((4, 3)),
            jnp.ones((4,)),
            jnp.zeros((1, 2), dtype=jnp.int32),
            jnp.arange(4, dtype=jnp.int32),
            0,
            leaf_width=4,
            softening_sq=soft_1d,
            G=jnp.asarray(1.0),
        )
    with pytest.raises(NotImplementedError, match="per-particle"):
        cross_near_direct_cvjp(
            jnp.zeros((4, 3)),
            jnp.ones((4,)),
            jnp.zeros((1, 4)),
            jnp.zeros((1,), dtype=jnp.int32),
            jnp.zeros((1,), dtype=jnp.int32),
            jnp.zeros((1,), dtype=jnp.int32),
            jnp.zeros((2,), dtype=jnp.int32),
            jnp.zeros((1,), dtype=jnp.int32),
            jnp.zeros((1,), dtype=jnp.int32),
            jnp.zeros((1,), dtype=bool),
            jnp.zeros((1,), dtype=jnp.int32),
            softening_sq=soft_1d,
            G=jnp.asarray(1.0),
            num_target_leaves=1,
            leaf_width=4,
            chunk=4,
            recv_particle_cap=1,
            axis_name="x",
        )

    pos, mass, soft, _ = _two_species_system(n_dm=6, n_star=10)
    vel = jnp.zeros_like(pos)
    solver = FastMultipoleMethod(
        preset="accurate", softening=soft, softening_kernel="ferrers3", precision="fp64"
    )
    with pytest.raises(NotImplementedError, match="per-particle"):
        solver.compute_accelerations_and_jerk(pos, mass, vel, leaf_size=8, max_order=2)


# ---------------------------------------------------------------------------
# 2. Uniform per-particle array == scalar to machine precision across all lanes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kernel", SOFTENING_KERNELS)
@pytest.mark.parametrize("combine", SOFTENING_COMBINES)
def test_uniform_array_matches_scalar_direct_and_fmm(kernel, combine):
    if not jax.config.jax_enable_x64:
        pytest.skip("requires JAX_ENABLE_X64=1")
    pos, mass, _, _ = _two_species_system(seed=3, n_dm=16, n_star=24)
    eps = 0.08
    eps_arr = jnp.full((pos.shape[0],), eps, dtype=jnp.float64)

    a_ref, p_ref = direct_sum_gravitational_acceleration(
        pos, mass, G=1.3, softening=eps, softening_kernel=kernel, return_potential=True
    )
    a_arr, p_arr = direct_sum_gravitational_acceleration(
        pos,
        mass,
        G=1.3,
        softening=eps_arr,
        softening_kernel=kernel,
        softening_combine=combine,
        return_potential=True,
    )
    np.testing.assert_allclose(
        np.asarray(a_arr), np.asarray(a_ref), rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        np.asarray(p_arr), np.asarray(p_ref), rtol=1e-13, atol=1e-13
    )

    fmm_scalar = FastMultipoleMethod(
        preset="accurate",
        G=1.3,
        theta=0.45,
        softening=eps,
        softening_kernel=kernel,
        precision="fp64",
    )
    fmm_vec = FastMultipoleMethod(
        preset="accurate",
        G=1.3,
        theta=0.45,
        softening=eps_arr,
        softening_kernel=kernel,
        softening_combine=combine,
        precision="fp64",
    )
    af_s, pf_s = fmm_scalar.compute_accelerations(
        pos, mass, leaf_size=8, max_order=4, return_potential=True
    )
    af_v, pf_v = fmm_vec.compute_accelerations(
        pos, mass, leaf_size=8, max_order=4, return_potential=True
    )
    np.testing.assert_allclose(
        np.asarray(af_v), np.asarray(af_s), rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        np.asarray(pf_v), np.asarray(pf_s), rtol=1e-13, atol=1e-13
    )


@pytest.mark.parametrize("kernel", SOFTENING_KERNELS)
@pytest.mark.parametrize("combine", SOFTENING_COMBINES)
def test_pallas_nearfield_kernels_interpret_parity(kernel, combine):
    """Verify all Pallas near-field kernels match pure-JAX references in interpret mode."""
    if not jax.config.jax_enable_x64:
        pytest.skip("requires JAX_ENABLE_X64=1")
    rng = np.random.default_rng(11)
    L, W = 3, 4
    leaf_pos = jnp.asarray(rng.normal(0.0, 0.5, size=(L, W, 3)), dtype=jnp.float64)
    leaf_mass = jnp.asarray(rng.uniform(0.5, 2.0, size=(L, W)), dtype=jnp.float64)
    leaf_mask = jnp.ones((L, W), dtype=bool).at[2, 3].set(False)
    leaf_soft = jnp.asarray(rng.uniform(0.03, 0.35, size=(L, W)), dtype=jnp.float64)
    leaf_soft_sq = leaf_soft * leaf_soft
    src_ids = jnp.asarray([[1, 2], [0, 2], [0, 1]], dtype=jnp.int32)
    src_valid = jnp.ones((L, 2), dtype=bool)
    G = jnp.asarray(1.2, dtype=jnp.float64)

    # 1. nearfield_fused_leaf_pallas vs nearfield_fused_leaf_jax
    src_pos = leaf_pos[src_ids].reshape(L, 2 * W, 3)
    src_mass = leaf_mass[src_ids].reshape(L, 2 * W)
    src_mask = leaf_mask[src_ids].reshape(L, 2 * W)
    src_soft_sq = leaf_soft_sq[src_ids].reshape(L, 2 * W)
    ref_fused = nearfield_fused_leaf_jax(
        leaf_pos,
        leaf_mask,
        src_pos,
        src_mass,
        src_mask,
        softening_sq=jnp.asarray(0.0, dtype=jnp.float64),
        softening_kernel=kernel,
        G=G,
        target_softening_sq=leaf_soft_sq,
        source_softening_sq=src_soft_sq,
        softening_combine=combine,
    )
    pal_fused = nearfield_fused_leaf_pallas(
        leaf_pos,
        leaf_mask,
        src_pos,
        src_mass,
        src_mask,
        softening_sq=jnp.asarray(0.0, dtype=jnp.float64),
        softening_kernel=kernel,
        G=G,
        interpret=True,
        target_softening_sq=leaf_soft_sq,
        source_softening_sq=src_soft_sq,
        softening_combine=combine,
    )
    np.testing.assert_allclose(
        np.asarray(pal_fused), np.asarray(ref_fused), rtol=1e-12, atol=1e-12
    )

    # 2. nearfield_leafpair_pallas vs nearfield_leafpair_jax (with include_self=True)
    ref_lp = nearfield_leafpair_jax(
        leaf_pos,
        leaf_mass,
        leaf_mask,
        src_ids,
        src_valid,
        softening_sq=leaf_soft_sq,
        softening_kernel=kernel,
        softening_combine=combine,
        G=G,
        include_self=True,
    )
    pal_lp = nearfield_leafpair_pallas(
        leaf_pos,
        leaf_mass,
        leaf_mask,
        src_ids,
        src_valid,
        softening_sq=leaf_soft_sq,
        softening_kernel=kernel,
        softening_combine=combine,
        G=G,
        interpret=True,
        include_self=True,
    )
    np.testing.assert_allclose(
        np.asarray(pal_lp), np.asarray(ref_lp), rtol=1e-12, atol=1e-12
    )

    # 3. Table CSR Pallas + CVJP vs leafpair reference
    offsets = jnp.asarray([0, 2, 4, 6], dtype=jnp.int32)
    counts = jnp.asarray([2, 2, 2], dtype=jnp.int32)
    neighbors = jnp.asarray([1, 2, 0, 2, 0, 1], dtype=jnp.int32)
    cap = leafpair_chunk_capacity(6, L, chunk=4)
    table = build_leafpair_chunk_table(offsets, counts, chunk=4, capacity=cap)
    pal_csr = nearfield_leafpair_csr_pallas(
        leaf_pos,
        leaf_mass,
        leaf_mask,
        neighbors,
        table,
        softening_sq=leaf_soft_sq,
        softening_kernel=kernel,
        softening_combine=combine,
        G=G,
        chunk=4,
        interpret=True,
        include_self=True,
    )
    np.testing.assert_allclose(
        np.asarray(pal_csr), np.asarray(ref_lp), rtol=1e-12, atol=1e-12
    )

    # 4. Sorted direct CSR Pallas vs direct_sum (all pairs in neighbors + self)
    flat_pos = leaf_pos[leaf_mask]
    flat_mass = leaf_mass[leaf_mask]
    flat_soft = leaf_soft[leaf_mask]
    flat_soft_sq = flat_soft * flat_soft
    leaf_start = jnp.asarray([0, 4, 8], dtype=jnp.int32)
    leaf_count = jnp.asarray([4, 4, 3], dtype=jnp.int32)
    acc_dir, pot_dir = nearfield_leafpair_csr_sorted_direct_pallas(
        flat_pos,
        flat_mass,
        leaf_start,
        leaf_count,
        neighbors,
        offsets,
        counts,
        leaf_width=W,
        softening_sq=flat_soft_sq,
        softening_kernel=kernel,
        softening_combine=combine,
        G=G,
        chunk=4,
        interpret=True,
        with_potential=True,
    )
    acc_ref, pot_ref = direct_sum_gravitational_acceleration(
        flat_pos,
        flat_mass,
        G=G,
        softening=flat_soft,
        softening_kernel=kernel,
        softening_combine=combine,
        return_potential=True,
    )
    np.testing.assert_allclose(
        np.asarray(acc_dir), np.asarray(acc_ref), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(pot_dir), np.asarray(pot_ref), rtol=1e-12, atol=1e-12
    )


# ---------------------------------------------------------------------------
# 3. Two-species conservation, force-potential consistency, and FMM accuracy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kernel", SOFTENING_KERNELS)
@pytest.mark.parametrize("combine", SOFTENING_COMBINES)
def test_two_species_force_potential_consistency_and_fmm_accuracy(kernel, combine):
    if not jax.config.jax_enable_x64:
        pytest.skip("requires JAX_ENABLE_X64=1")
    pos, mass, soft, _ = _two_species_system(seed=7, n_dm=18, n_star=30)

    # Exact conservative force-potential consistency: a_i = -grad_{x_i}(U) / m_i
    def total_potential_energy(x):
        _, phi = direct_sum_gravitational_acceleration(
            x,
            mass,
            G=1.0,
            softening=soft,
            softening_kernel=kernel,
            softening_combine=combine,
            return_potential=True,
        )
        return 0.5 * jnp.sum(mass * phi)

    acc_direct, pot_direct = direct_sum_gravitational_acceleration(
        pos,
        mass,
        G=1.0,
        softening=soft,
        softening_kernel=kernel,
        softening_combine=combine,
        return_potential=True,
    )
    grad_U = jax.grad(total_potential_energy)(pos)
    acc_from_U = -grad_U / mass[:, None]
    np.testing.assert_allclose(
        np.asarray(acc_direct), np.asarray(acc_from_U), rtol=1e-12, atol=1e-12
    )

    # Exact pairwise momentum conservation in direct sum
    net_force = jnp.sum(mass[:, None] * acc_direct, axis=0)
    force_scale = jnp.sum(mass * jnp.linalg.norm(acc_direct, axis=-1))
    assert float(jnp.linalg.norm(net_force) / force_scale) < 1e-14

    # FMM accuracy vs direct sum for both forces and potentials
    solver = FastMultipoleMethod(
        preset="accurate",
        theta=0.4,
        G=1.0,
        softening=soft,
        softening_kernel=kernel,
        softening_combine=combine,
        precision="fp64",
    )
    acc_fmm, pot_fmm = solver.compute_accelerations(
        pos, mass, leaf_size=8, max_order=6, return_potential=True
    )
    rel_acc = float(jnp.linalg.norm(acc_fmm - acc_direct) / jnp.linalg.norm(acc_direct))
    rel_pot = float(jnp.linalg.norm(pot_fmm - pot_direct) / jnp.linalg.norm(pot_direct))
    assert rel_acc < 1e-4, f"{kernel}/{combine} FMM accel rel err {rel_acc}"
    assert rel_pot < 1e-4, f"{kernel}/{combine} FMM pot rel err {rel_pot}"


@pytest.mark.parametrize("kernel", SOFTENING_KERNELS)
@pytest.mark.parametrize("combine", SOFTENING_COMBINES)
@pytest.mark.parametrize("use_pallas", [False, True])
def test_mutual_lane_exact_momentum_conservation_and_pallas(
    kernel, combine, use_pallas
):
    """Mutual lane preserves exact Newton's 3rd law for 50x mass & 15x softening contrast."""
    if not jax.config.jax_enable_x64:
        pytest.skip("requires JAX_ENABLE_X64=1")
    pos, mass, soft, _ = _two_species_system(seed=19, n_dm=16, n_star=24)
    topo, _ = build_mutual_topology(
        pos,
        mass,
        theta=0.5,
        leaf_size=8,
        order=6,
        separation_floor=support_factor(kernel) * float(jnp.max(soft)),
    )
    state = build_mutual_state(
        topo,
        G=1.0,
        softening=soft,
        softening_kernel=kernel,
        softening_combine=combine,
        use_pallas=use_pallas,
        pallas_interpret=use_pallas,
    )
    with _env_vars(JACCPOT_NEARFIELD_PALLAS_INTERPRET="1"):
        acc_mut = mutual_weighted_accelerations(state, pos, mass)
    acc_ref = direct_sum_gravitational_acceleration(
        pos,
        mass,
        G=1.0,
        softening=soft,
        softening_kernel=kernel,
        softening_combine=combine,
    )
    # Exact momentum conservation: ||sum m_i a_i|| / sum m_i |a_i| ~ 0
    net_p = jnp.sum(mass[:, None] * acc_mut, axis=0)
    scale_p = jnp.sum(mass * jnp.linalg.norm(acc_mut, axis=-1))
    assert float(jnp.linalg.norm(net_p) / scale_p) < 1e-13
    rel_err = float(jnp.linalg.norm(acc_mut - acc_ref) / jnp.linalg.norm(acc_ref))
    assert (
        rel_err < 1e-3
    ), f"mutual {kernel}/{combine} use_pallas={use_pallas}: {rel_err}"


# ---------------------------------------------------------------------------
# 4. Compact-kernel softening_floor separation & FusedForceProvider rollout
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kernel", ["ferrers3", "wendland_c2"])
def test_compact_kernel_softening_floor_prevents_far_field_overlap(kernel):
    if not jax.config.jax_enable_x64:
        pytest.skip("requires JAX_ENABLE_X64=1")
    pos, mass, soft, _ = _two_species_system(
        seed=23, n_dm=20, n_star=36, eps_dm=0.45, eps_star=0.02
    )
    solver = FastMultipoleMethod(
        preset="accurate",
        theta=0.7,
        G=1.0,
        softening=soft,
        softening_kernel=kernel,
        precision="fp64",
    )
    expected_floor = support_factor(kernel) * 0.45
    assert solver._impl._walk_separation_floor() == pytest.approx(expected_floor)

    state = solver.prepare_state(pos, mass, leaf_size=8, max_order=5)
    # Verify every accepted far-field pair has box/sphere gap >= expected_floor
    interactions = state.interactions
    assert interactions is not None
    if int(interactions.sources.shape[0]) > 0:
        geom = state.upward.geometry
        centers = np.asarray(geom.center)
        radii = np.asarray(geom.radius)
        src = np.asarray(interactions.sources)
        tgt = np.asarray(interactions.targets)
        dist = np.linalg.norm(centers[src] - centers[tgt], axis=-1)
        gap = dist - radii[src] - radii[tgt]
        assert float(np.min(gap)) >= expected_floor - 1e-12

    acc_fmm = solver.evaluate_prepared_state(state)
    acc_ref = direct_sum_gravitational_acceleration(
        pos, mass, G=1.0, softening=soft, softening_kernel=kernel
    )
    rel_err = float(jnp.linalg.norm(acc_fmm - acc_ref) / jnp.linalg.norm(acc_ref))
    assert rel_err < 1e-3


def test_fused_provider_two_species_pallas_csr_and_leapfrog_energy():
    """FusedForceProvider with per-particle softening in Pallas CSR interpret mode."""
    if not jax.config.jax_enable_x64:
        pytest.skip("requires JAX_ENABLE_X64=1")
    pos, mass, soft, _ = _two_species_system(
        seed=31, n_dm=16, n_star=32, eps_dm=0.25, eps_star=0.03
    )
    rng = np.random.default_rng(32)
    vel = jnp.asarray(rng.normal(0.0, 0.2, size=pos.shape), dtype=jnp.float64)

    solver = FastMultipoleMethod(
        preset="large_n_gpu",
        theta=0.35,
        G=1.0,
        softening=soft,
        softening_kernel="ferrers3",
        softening_combine="max",
        precision="fp64",
        use_pallas=True,
        advanced=FMMAdvancedConfig(
            tree=TreeConfig(leaf_partition="cells", leaf_capacity=64),
            runtime=RuntimePolicyConfig(cpu_fused_lane=True),
        ),
    )

    with _env_vars(
        JACCPOT_NEARFIELD_PALLAS_INTERPRET="1",
        JACCPOT_NEARFIELD_LEAFPAIR_CSR="1",
    ):
        provider, topo = FusedForceProvider.prepare(
            solver, pos, mass, leaf_size=8, max_order=5, differentiable=True
        )
        acc_f = provider.accelerations(topo)
        pot_f = provider.potential(topo)

        acc_ref, pot_ref = direct_sum_gravitational_acceleration(
            pos,
            mass,
            G=1.0,
            softening=soft,
            softening_kernel="ferrers3",
            softening_combine="max",
            return_potential=True,
        )
        assert float(jnp.linalg.norm(acc_f - acc_ref) / jnp.linalg.norm(acc_ref)) < 1e-3
        assert float(jnp.linalg.norm(pot_f - pot_ref) / jnp.linalg.norm(pot_ref)) < 1e-3

        # params_overflow trips when ANY particle's live eps2 > walk_eps2
        limit = provider.walk_eps2()
        assert limit is not None
        ok_params = ForceParams(G=jnp.asarray(1.0), eps2=soft * soft)
        bad_eps2 = (soft * soft).at[0].set(limit * 1.5)
        bad_params = ForceParams(G=jnp.asarray(1.0), eps2=bad_eps2)
        assert int(provider.params_overflow(ok_params)) == 0
        assert int(provider.params_overflow(bad_params)) == OVERFLOW_PARAMS

        # Short leapfrog rollout checks energy conservation
        def total_energy(x, v, t):
            phi = provider.potential(t)
            return float(
                0.5 * jnp.sum(mass * jnp.sum(v * v, axis=-1))
                + 0.5 * jnp.sum(mass * phi)
            )

        e0 = total_energy(pos, vel, topo)
        dt = 2e-3
        x, v = pos, vel
        a = acc_f
        for _ in range(10):
            v_half = v + 0.5 * dt * a
            x = x + dt * v_half
            topo = provider.rebuild(x, mass)
            a = provider.accelerations(topo)
            v = v_half + 0.5 * dt * a
        e1 = total_energy(x, v, topo)
        assert abs(e1 - e0) / abs(e0) < 1e-3


# ---------------------------------------------------------------------------
# 5. Float64 central-FD autodiff verification across all lanes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kernel", SOFTENING_KERNELS)
@pytest.mark.parametrize("combine", SOFTENING_COMBINES)
def test_direct_sum_autodiff_and_tie_subgradient_fd(kernel, combine):
    if not jax.config.jax_enable_x64:
        pytest.skip("requires JAX_ENABLE_X64=1")
    rng = np.random.default_rng(41)
    pos = jnp.asarray(rng.normal(0.0, 0.4, size=(6, 3)), dtype=jnp.float64)
    mass = jnp.asarray(rng.uniform(0.5, 2.0, size=(6,)), dtype=jnp.float64)
    soft = jnp.asarray([0.35, 0.22, 0.14, 0.08, 0.30, 0.05], dtype=jnp.float64)
    weights = jnp.asarray(rng.normal(0.0, 1.0, size=(6, 3)), dtype=jnp.float64)

    def loss(p, m, g, s):
        acc = direct_sum_gravitational_acceleration(
            p, m, G=g, softening=s, softening_kernel=kernel, softening_combine=combine
        )
        return jnp.sum(acc * weights)

    g_pos, g_mass, g_G, g_soft = jax.grad(loss, argnums=(0, 1, 2, 3))(
        pos, mass, jnp.asarray(1.25), soft
    )
    np.testing.assert_allclose(
        np.asarray(g_pos),
        _central_fd_scalar(lambda p: loss(p, mass, jnp.asarray(1.25), soft), pos),
        rtol=1e-6,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        np.asarray(g_mass),
        _central_fd_scalar(lambda m: loss(pos, m, jnp.asarray(1.25), soft), mass),
        rtol=1e-6,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        np.asarray(g_soft),
        _central_fd_scalar(lambda s: loss(pos, mass, jnp.asarray(1.25), s), soft),
        rtol=1e-6,
        atol=1e-7,
    )
    fd_G = (
        float(loss(pos, mass, jnp.asarray(1.25 + 1e-6), soft))
        - float(loss(pos, mass, jnp.asarray(1.25 - 1e-6), soft))
    ) / 2e-6
    assert float(g_G) == pytest.approx(fd_G, rel=1e-7)

    # Tie subgradient check: for uniform array eps_arr = full(N, eps0), sum(dL/deps_i) == dL/d(eps0)
    eps0 = jnp.asarray(0.2, dtype=jnp.float64)
    g_scalar = float(jax.grad(lambda e: loss(pos, mass, jnp.asarray(1.25), e))(eps0))
    g_tied = jax.grad(lambda s: loss(pos, mass, jnp.asarray(1.25), s))(
        jnp.full((6,), eps0)
    )
    assert float(jnp.sum(g_tied)) == pytest.approx(g_scalar, rel=1e-11, abs=1e-11)


@pytest.mark.parametrize("combine", SOFTENING_COMBINES)
def test_fmm_and_odisseo_differentiable_per_particle_fd(combine):
    if not jax.config.jax_enable_x64:
        pytest.skip("requires JAX_ENABLE_X64=1")
    rng = np.random.default_rng(51)
    pos = jnp.asarray(rng.normal(0.0, 0.5, size=(12, 3)), dtype=jnp.float64)
    mass = jnp.asarray(rng.uniform(0.5, 2.0, size=(12,)), dtype=jnp.float64)
    soft = jnp.asarray(np.linspace(0.04, 0.32, 12), dtype=jnp.float64)
    weights = jnp.asarray(rng.normal(0.0, 1.0, size=(12, 3)), dtype=jnp.float64)

    solver = FastMultipoleMethod(
        preset="accurate",
        theta=0.5,
        G=1.0,
        softening=soft,
        softening_kernel="ferrers3",
        softening_combine=combine,
        precision="fp64",
    )
    state = solver.prepare_state(pos, mass, leaf_size=4, max_order=3)

    def loss_fmm(p, m, s):
        acc = solver.differentiable_accelerations(state, p, m, softening=s)
        return jnp.sum(acc * weights)

    g_p, g_m, g_s = jax.grad(loss_fmm, argnums=(0, 1, 2))(pos, mass, soft)
    _assert_directional_fd(
        lambda p: loss_fmm(p, mass, soft), pos, g_p, seed=52, rtol=1e-5, atol=1e-6
    )
    _assert_directional_fd(
        lambda m: loss_fmm(pos, m, soft), mass, g_m, seed=53, rtol=1e-5, atol=1e-6
    )
    _assert_directional_fd(
        lambda s: loss_fmm(pos, mass, s), soft, g_s, seed=54, rtol=1e-5, atol=1e-6
    )

    # OdisseoFMMCoupler with per-particle softening (forward + differentiable)
    coupler = OdisseoFMMCoupler(solver=solver, leaf_size=4, max_order=3)
    od_state = jnp.stack([pos, jnp.zeros_like(pos)], axis=1)
    coupler.prepare(od_state, mass, softening=soft)
    acc_od = coupler.accelerations(od_state)
    acc_ref = solver.evaluate_prepared_state(state)
    np.testing.assert_allclose(
        np.asarray(acc_od), np.asarray(acc_ref), rtol=1e-12, atol=1e-12
    )

    g_od_s = jax.grad(
        lambda s: jnp.sum(
            coupler.accelerations(od_state, differentiable=True, softening=s) * weights
        )
    )(soft)
    np.testing.assert_allclose(
        np.asarray(g_od_s), np.asarray(g_s), rtol=1e-11, atol=1e-11
    )


@pytest.mark.parametrize(
    "kernel,combine", [("ferrers3", "max"), ("plummer", "mean"), ("wendland_c2", "max")]
)
def test_pallas_csr_direct_vjp_and_jvp_fd(kernel, combine):
    """Verify Pallas CSR direct custom_vjp AND forward-mode custom_jvp gradients vs FD."""
    if not jax.config.jax_enable_x64:
        pytest.skip("requires JAX_ENABLE_X64=1")
    rng = np.random.default_rng(61)
    n = 10
    pos = jnp.asarray(rng.normal(0.0, 0.4, size=(n, 3)), dtype=jnp.float64)
    mass = jnp.asarray(rng.uniform(0.5, 2.0, size=(n,)), dtype=jnp.float64)
    soft_sq = jnp.asarray(np.linspace(0.04, 0.35, n) ** 2, dtype=jnp.float64)
    weights = jnp.asarray(rng.normal(0.0, 1.0, size=(n, 3)), dtype=jnp.float64)
    leaf_start = jnp.asarray([0, 4, 8], dtype=jnp.int32)
    leaf_count = jnp.asarray([4, 4, 2], dtype=jnp.int32)
    neighbors = jnp.asarray([1, 2, 0, 2, 0, 1], dtype=jnp.int32)
    offsets = jnp.asarray([0, 2, 4, 6], dtype=jnp.int32)
    counts = jnp.asarray([2, 2, 2], dtype=jnp.int32)

    def loss_rev(p, m, s2, g):
        acc, _ = nearfield_leafpair_csr_sorted_direct_pallas_cvjp(
            p,
            m,
            leaf_start,
            leaf_count,
            neighbors,
            offsets,
            counts,
            leaf_width=4,
            softening_sq=s2,
            softening_kernel=kernel,
            softening_combine=combine,
            G=g,
            chunk=4,
            interpret=True,
        )
        return jnp.sum(acc * weights)

    g_val = jnp.asarray(1.1, dtype=jnp.float64)
    gp, gm, gs2, gG = jax.grad(loss_rev, argnums=(0, 1, 2, 3))(
        pos, mass, soft_sq, g_val
    )
    _assert_directional_fd(
        lambda p: loss_rev(p, mass, soft_sq, g_val),
        pos,
        gp,
        seed=62,
        rtol=1e-5,
        atol=1e-6,
    )
    _assert_directional_fd(
        lambda m: loss_rev(pos, m, soft_sq, g_val),
        mass,
        gm,
        seed=63,
        rtol=1e-5,
        atol=1e-6,
    )
    _assert_directional_fd(
        lambda s2: loss_rev(pos, mass, s2, g_val),
        soft_sq,
        gs2,
        seed=64,
        rtol=1e-5,
        atol=1e-6,
    )
    fd_G = (
        float(loss_rev(pos, mass, soft_sq, g_val + 1e-6))
        - float(loss_rev(pos, mass, soft_sq, g_val - 1e-6))
    ) / 2e-6
    assert float(gG) == pytest.approx(fd_G, rel=1e-6)

    # Also test forward-mode custom_jvp (Pallas tangent kernel in interpret mode)
    from jaccpot.runtime._forward_seams import (
        nearfield_leafpair_csr_sorted_direct_forward,
    )

    def fn_fwd(p, m, s2, g):
        acc, _ = nearfield_leafpair_csr_sorted_direct_forward(
            p,
            m,
            leaf_start,
            leaf_count,
            neighbors,
            offsets,
            counts,
            leaf_width=4,
            softening_sq=s2,
            softening_kernel=kernel,
            softening_combine=combine,
            G=g,
            chunk=4,
            interpret=True,
        )
        return acc

    tp = jnp.asarray(rng.normal(0.0, 1.0, size=pos.shape), dtype=jnp.float64)
    tm = jnp.asarray(rng.normal(0.0, 1.0, size=mass.shape), dtype=jnp.float64)
    ts2 = jnp.asarray(rng.normal(0.0, 1.0, size=soft_sq.shape), dtype=jnp.float64)
    tg = jnp.asarray(0.7, dtype=jnp.float64)
    _, t_out = jax.jvp(fn_fwd, (pos, mass, soft_sq, g_val), (tp, tm, ts2, tg))
    jvp_dot = float(jnp.sum(t_out * weights))
    vjp_dot = float(jnp.sum(gp * tp) + jnp.sum(gm * tm) + jnp.sum(gs2 * ts2) + gG * tg)
    assert jvp_dot == pytest.approx(vjp_dot, rel=1e-10, abs=1e-10)


@pytest.mark.parametrize(
    "kernel,combine", [("ferrers3", "max"), ("wendland_c2", "mean")]
)
def test_pallas_mutual_and_table_csr_vjp_fd(kernel, combine):
    """Verify Pallas mutual CVJP and table CSR CVJP gradients vs FD."""
    if not jax.config.jax_enable_x64:
        pytest.skip("requires JAX_ENABLE_X64=1")
    rng = np.random.default_rng(71)
    L, W = 3, 4
    leaf_pos = jnp.asarray(rng.normal(0.0, 0.4, size=(L, W, 3)), dtype=jnp.float64)
    leaf_mass = jnp.asarray(rng.uniform(0.5, 2.0, size=(L, W)), dtype=jnp.float64)
    leaf_mask = jnp.ones((L, W), dtype=bool)
    leaf_soft = jnp.asarray(
        np.linspace(0.05, 0.35, L * W).reshape(L, W), dtype=jnp.float64
    )
    leaf_soft_sq = leaf_soft * leaf_soft
    weights = jnp.asarray(rng.normal(0.0, 1.0, size=(L, W, 3)), dtype=jnp.float64)

    # Mutual Pallas CVJP on leaf pairs (0,1), (1,2)
    xa0 = leaf_pos[jnp.asarray([0, 1], dtype=jnp.int32)]
    ma0 = leaf_mass[jnp.asarray([0, 1], dtype=jnp.int32)]
    va0 = leaf_mask[jnp.asarray([0, 1], dtype=jnp.int32)].astype(jnp.float64)
    xb0 = leaf_pos[jnp.asarray([1, 2], dtype=jnp.int32)]
    mb0 = leaf_mass[jnp.asarray([1, 2], dtype=jnp.int32)]
    vb0 = leaf_mask[jnp.asarray([1, 2], dtype=jnp.int32)].astype(jnp.float64)
    sa0 = leaf_soft_sq[jnp.asarray([0, 1], dtype=jnp.int32)]
    sb0 = leaf_soft_sq[jnp.asarray([1, 2], dtype=jnp.int32)]
    rung0 = jnp.zeros_like(ma0)
    lw0 = jnp.ones((1,), dtype=jnp.float64)
    wa = jnp.asarray(rng.normal(0.0, 1.0, size=xa0.shape), dtype=jnp.float64)
    wb = jnp.asarray(rng.normal(0.0, 1.0, size=xb0.shape), dtype=jnp.float64)

    def loss_mutual(xa, ma, xb, mb, sa, sb, g):
        fa, fb = mutual_leafpair_block_per_particle_cvjp(
            xa,
            ma,
            va0,
            xb,
            mb,
            vb0,
            rung0,
            rung0,
            lw0,
            sa,
            sb,
            g,
            0,
            False,
            True,
            True,
            kernel,
            combine,
        )
        return jnp.sum(fa * wa) + jnp.sum(fb * wb)

    g_mut = jnp.asarray(1.1, dtype=jnp.float64)
    gxa, gma, gxb, gmb, gsa, gsb, gg = jax.grad(
        loss_mutual, argnums=(0, 1, 2, 3, 4, 5, 6)
    )(xa0, ma0, xb0, mb0, sa0, sb0, g_mut)
    _assert_directional_fd(
        lambda x: loss_mutual(x, ma0, xb0, mb0, sa0, sb0, g_mut),
        xa0,
        gxa,
        seed=72,
        rtol=1e-5,
        atol=1e-6,
    )
    _assert_directional_fd(
        lambda m: loss_mutual(xa0, m, xb0, mb0, sa0, sb0, g_mut),
        ma0,
        gma,
        seed=73,
        rtol=1e-5,
        atol=1e-6,
    )
    _assert_directional_fd(
        lambda x: loss_mutual(xa0, ma0, x, mb0, sa0, sb0, g_mut),
        xb0,
        gxb,
        seed=74,
        rtol=1e-5,
        atol=1e-6,
    )
    _assert_directional_fd(
        lambda s: loss_mutual(xa0, ma0, xb0, mb0, s, sb0, g_mut),
        sa0,
        gsa,
        seed=78,
        rtol=1e-5,
        atol=1e-6,
    )
    _assert_directional_fd(
        lambda s: loss_mutual(xa0, ma0, xb0, mb0, sa0, s, g_mut),
        sb0,
        gsb,
        seed=79,
        rtol=1e-5,
        atol=1e-6,
    )
    fd_gg = (
        float(loss_mutual(xa0, ma0, xb0, mb0, sa0, sb0, g_mut + 1e-6))
        - float(loss_mutual(xa0, ma0, xb0, mb0, sa0, sb0, g_mut - 1e-6))
    ) / 2e-6
    assert float(gg) == pytest.approx(fd_gg, rel=1e-5)
    assert np.all(np.isfinite(np.asarray(gmb)))

    # Table CSR Pallas CVJP
    offsets = jnp.asarray([0, 2, 4, 6], dtype=jnp.int32)
    counts = jnp.asarray([2, 2, 2], dtype=jnp.int32)
    neighbors = jnp.asarray([1, 2, 0, 2, 0, 1], dtype=jnp.int32)
    cap = leafpair_chunk_capacity(6, L, chunk=4)
    table = build_leafpair_chunk_table(offsets, counts, chunk=4, capacity=cap)

    def loss_table(p, m, s2, g):
        out = nearfield_leafpair_csr_pallas_cvjp(
            p,
            m,
            leaf_mask,
            neighbors,
            table,
            s2,
            g,
            4,
            None,
            1,
            None,
            True,
            "input",
            True,
            None,
            kernel,
            combine,
        )
        return jnp.sum(out[..., :3] * weights)

    g_val = jnp.asarray(1.2, dtype=jnp.float64)
    tp, tm, ts2, tg = jax.grad(loss_table, argnums=(0, 1, 2, 3))(
        leaf_pos, leaf_mass, leaf_soft_sq, g_val
    )
    _assert_directional_fd(
        lambda s2: loss_table(leaf_pos, leaf_mass, s2, g_val),
        leaf_soft_sq,
        ts2,
        seed=75,
        rtol=1e-5,
        atol=1e-6,
    )
    _assert_directional_fd(
        lambda p: loss_table(p, leaf_mass, leaf_soft_sq, g_val),
        leaf_pos,
        tp,
        seed=76,
        rtol=1e-5,
        atol=1e-6,
    )
    _assert_directional_fd(
        lambda m: loss_table(leaf_pos, m, leaf_soft_sq, g_val),
        leaf_mass,
        tm,
        seed=77,
        rtol=1e-5,
        atol=1e-6,
    )
    assert np.isfinite(float(tg))


def test_fused_provider_differentiable_step_per_particle_fd():
    """End-to-end FusedForceProvider.differentiable_step FD check w.r.t. pos, mass, G, eps2."""
    if not jax.config.jax_enable_x64:
        pytest.skip("requires JAX_ENABLE_X64=1")
    rng = np.random.default_rng(81)
    n = 16
    pos = jnp.asarray(rng.normal(0.0, 0.6, size=(n, 3)), dtype=jnp.float64)
    mass = jnp.asarray(rng.uniform(0.5, 2.0, size=(n,)), dtype=jnp.float64)
    soft_init = jnp.full((n,), 0.35, dtype=jnp.float64)
    soft_live = jnp.asarray(np.linspace(0.05, 0.30, n), dtype=jnp.float64)
    weights = jnp.asarray(rng.normal(0.0, 1.0, size=(n, 3)), dtype=jnp.float64)

    solver = FastMultipoleMethod(
        preset="large_n_gpu",
        theta=0.5,
        G=1.0,
        softening=soft_init,
        softening_kernel="ferrers3",
        softening_combine="max",
        precision="fp64",
        use_pallas=True,
        advanced=FMMAdvancedConfig(
            tree=TreeConfig(leaf_partition="cells", leaf_capacity=32),
            runtime=RuntimePolicyConfig(cpu_fused_lane=True),
        ),
    )

    with _env_vars(
        JACCPOT_NEARFIELD_PALLAS_INTERPRET="1",
        JACCPOT_NEARFIELD_LEAFPAIR_CSR="1",
    ):
        provider, _ = FusedForceProvider.prepare(
            solver, pos, mass, leaf_size=4, max_order=4, differentiable=True
        )

        def loss_step(p, m, g, eps2):
            acc, _ = provider.differentiable_step(
                p, m, params=ForceParams(G=g, eps2=eps2)
            )
            return jnp.sum(acc * weights)

        g_val = jnp.asarray(1.15, dtype=jnp.float64)
        eps2_val = soft_live * soft_live
        gp, gm, gG, geps2 = jax.grad(loss_step, argnums=(0, 1, 2, 3))(
            pos, mass, g_val, eps2_val
        )
        _assert_directional_fd(
            lambda p: loss_step(p, mass, g_val, eps2_val),
            pos,
            gp,
            seed=82,
            rtol=1e-4,
            atol=1e-5,
        )
        _assert_directional_fd(
            lambda m: loss_step(pos, m, g_val, eps2_val),
            mass,
            gm,
            seed=83,
            rtol=1e-4,
            atol=1e-5,
        )
        _assert_directional_fd(
            lambda e2: loss_step(pos, mass, g_val, e2),
            eps2_val,
            geps2,
            seed=84,
            rtol=1e-4,
            atol=1e-5,
        )
        fd_G = (
            float(loss_step(pos, mass, g_val + 1e-6, eps2_val))
            - float(loss_step(pos, mass, g_val - 1e-6, eps2_val))
        ) / 2e-6
        assert float(gG) == pytest.approx(fd_G, rel=1e-5)


def test_preset_galaxy_per_particle_softening_smoke():
    """Verify preset='galaxy' runs cleanly with two-species per-particle softening."""
    from dataclasses import replace

    from jaccpot.production import GALAXY_SETTINGS
    from jaccpot.solver import _galaxy_advanced

    pos, mass, soft, _ = _two_species_system(
        seed=91, n_dm=16, n_star=32, eps_dm=0.25, eps_star=0.03, dtype=jnp.float32
    )
    adv = _galaxy_advanced(
        replace(GALAXY_SETTINGS, cell_min_level=0, leaf_capacity=64, leaf_size=8)
    )
    solver = FastMultipoleMethod(
        preset="galaxy",
        G=1.0,
        softening=soft,
        softening_combine="max",
        use_pallas=False,
        advanced=adv,
    )
    acc = solver.compute_accelerations(pos, mass, leaf_size=8, max_order=6)
    acc_ref = direct_sum_gravitational_acceleration(
        pos,
        mass,
        G=1.0,
        softening=soft,
        softening_kernel=solver._impl.softening_kernel,
        softening_combine="max",
    )
    rel_err = float(jnp.linalg.norm(acc - acc_ref) / jnp.linalg.norm(acc_ref))
    assert np.all(np.isfinite(np.asarray(acc)))
    assert rel_err < 1e-3
