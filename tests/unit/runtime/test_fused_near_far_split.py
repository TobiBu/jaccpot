"""Unit, conservation, and AD tests for near/far split on ``FusedForceProvider``.

Covers:
* Exact additive identity ``a_near + a_far == provider.accelerations(topo, params)``
  in both ``"input"`` and ``"tree"`` order, float64 and float32, and bitwise
  agreement between ``split_accelerations`` and the individual split calls.
* Non-trivial far-field coverage (asserted ``far_pair_count > 0`` per
  ``NUMERICS_AND_JAX.md``).
* Exact fixed-pair-list semantics of ``nearfield_accelerations(..., positions=x_drifted,
  masses=m_new)`` verified against an explicit direct sum over the topology's
  frozen leaf-neighbour CSR, plus exact pairwise momentum conservation
  ``sum_i m_i a_{i,near} == 0`` at both original and drifted positions.
* Overflow, parameter validation, ``params_overflow`` and ``_gradient_gate``
  gating (asymmetric near list -> NaN reverse gradient on the Pallas CSR lane).
* Reverse (``jax.grad`` / ``jax.vjp``) and forward (``jax.jvp``) autodiff for
  ``differentiable_nearfield_accelerations`` (including updated ``positions``,
  ``masses`` and traced ``ForceParams(G, eps2)``) and
  ``differentiable_farfield_accelerations`` (both L2P-only in ``params`` and
  full far chain in ``positions``, ``masses``, ``params``), verified against
  central finite differences in float64 and float32.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaccpot import FastMultipoleMethod, ForceParams, FusedForceProvider
from jaccpot.config import (
    FMMAdvancedConfig,
    NearFieldConfig,
    RuntimePolicyConfig,
    TreeConfig,
)
from jaccpot.runtime.fused_topology import OVERFLOW_PARAMS, overflow_ok
from jaccpot.runtime.grad_options import ad_mode_override

N = 256
LEAF, ORDER, THETA, SOFTENING = 8, 4, 0.6, 2e-2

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
    # Prepacked source-leaf layout so the differentiable large-N plan accepts
    # small-N CPU test states without materialising per-particle pairs.
    monkeypatch.setenv("JACCPOT_LARGE_N_RADIX_FAST_PAYLOAD_MAX_MB", "0")


def _make_system(dtype=jnp.float64, seed: int = 0):
    rng = np.random.default_rng(seed)
    centres = rng.uniform(-0.8, 0.8, (4, 3))
    pos = np.clip(
        centres[rng.integers(0, 4, N)] + 0.08 * rng.normal(size=(N, 3)), -1.0, 1.0
    )
    vel = 0.1 * rng.normal(size=(N, 3))
    masses = (np.abs(rng.normal(size=N)) + 0.5) / N
    weight = rng.normal(size=(N, 3))
    return tuple(jnp.asarray(arr, dtype) for arr in (pos, vel, masses, weight))


def _make_solver(
    *,
    dtype=jnp.float64,
    softening_kernel: str = "plummer",
    mac_type: str = "dehnen",
    use_pallas: bool = False,
):
    criterion = (
        dict(
            adaptive_eps=1e-5,
            adaptive_error_model="dehnen_paper",
            mac_force_scale_mode="paper_fb",
        )
        if mac_type == "dehnen_error"
        else {}
    )
    return FastMultipoleMethod(
        preset="large_n_gpu",
        basis="real",
        theta=THETA,
        G=1.0,
        softening=SOFTENING,
        softening_kernel=softening_kernel,
        working_dtype=dtype,
        use_pallas=use_pallas,
        advanced=FMMAdvancedConfig(
            tree=TreeConfig(
                mode="static_radix",
                leaf_target=LEAF,
                leaf_partition="cells",
                leaf_capacity=1024,
            ),
            nearfield=NearFieldConfig(mode="auto"),
            runtime=RuntimePolicyConfig(cpu_fused_lane=True),
            mac_type=mac_type,
        ),
        **criterion,
    )


def _direct_nearfield_from_csr(
    topology,
    positions: np.ndarray,
    masses: np.ndarray,
    *,
    G: float = 1.0,
    eps2: float = SOFTENING**2,
) -> np.ndarray:
    """Explicit O(N_near) Plummer P2P oracle over topology's frozen CSR near list."""
    prepared = topology.prepared
    perm = np.asarray(prepared.tree.particle_indices, dtype=np.int64)
    pos_sorted = np.asarray(positions, dtype=np.float64)[perm]
    m_sorted = np.asarray(masses, dtype=np.float64)[perm]

    nl = prepared.neighbor_list
    leaf_nodes = np.asarray(nl.leaf_indices, dtype=np.int64)
    node_ranges = np.asarray(prepared.tree.node_ranges, dtype=np.int64)
    offsets = np.asarray(nl.offsets, dtype=np.int64)
    neighbors = np.asarray(nl.neighbors, dtype=np.int64)
    first_leaf = int(leaf_nodes[0])

    acc_sorted = np.zeros_like(pos_sorted)
    for t_leaf, t_node in enumerate(leaf_nodes):
        t0, t1 = int(node_ranges[t_node, 0]), int(node_ranges[t_node, 1]) + 1
        if t1 <= t0:
            continue
        t_pos = pos_sorted[t0:t1]
        # Gather self leaf + every valid neighbour leaf in this CSR row.
        src_leaves = [t_leaf]
        for edge in range(int(offsets[t_leaf]), int(offsets[t_leaf + 1])):
            s_node = int(neighbors[edge])
            if s_node >= first_leaf:
                s_leaf = s_node - first_leaf
                if s_leaf != t_leaf:
                    src_leaves.append(s_leaf)
        for s_leaf in src_leaves:
            s_node = int(leaf_nodes[s_leaf])
            s0, s1 = int(node_ranges[s_node, 0]), int(node_ranges[s_node, 1]) + 1
            if s1 <= s0:
                continue
            diff = pos_sorted[s0:s1][None, :, :] - t_pos[:, None, :]
            r2 = np.sum(diff * diff, axis=-1) + eps2
            inv_r3 = 1.0 / (r2 * np.sqrt(r2))
            if s_leaf == t_leaf:
                np.fill_diagonal(inv_r3, 0.0)
            acc_sorted[t0:t1] += G * np.einsum(
                "ij,j,ijk->ik", inv_r3, m_sorted[s0:s1], diff
            )

    acc_input = np.zeros_like(acc_sorted)
    acc_input[perm] = acc_sorted
    return acc_input


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32], ids=["f64", "f32"])
@pytest.mark.parametrize("order", ["input", "tree"])
def test_split_accelerations_exact_additive_identity(dtype, order):
    """``a_near + a_far`` matches ``provider.accelerations`` bitwise when
    ``input_dtype == working_dtype``, with non-trivial far-field pairs."""
    x0, _, m0, _ = _make_system(dtype)
    solver = _make_solver(dtype=dtype)
    prov, topo = FusedForceProvider.prepare(
        solver, x0, m0, leaf_size=LEAF, max_order=ORDER, theta=THETA
    )
    # Guard against vacuous shallow-tree tests: far field must be active.
    far_count = int(topo.prepared.compact_far_pairs.far_pair_count)
    assert far_count > 0

    total = prov.accelerations(topo, order=order)
    a_near_split, a_far_split = prov.split_accelerations(topo, order=order)
    a_near = prov.nearfield_accelerations(topo, order=order)
    a_far = prov.farfield_accelerations(topo, order=order)

    # Individual calls match split_accelerations bitwise on CPU.
    assert np.array_equal(np.asarray(a_near), np.asarray(a_near_split))
    assert np.array_equal(np.asarray(a_far), np.asarray(a_far_split))

    # Both components are non-trivial.
    assert float(jnp.linalg.norm(a_near)) > 0.0
    assert float(jnp.linalg.norm(a_far)) > 0.0

    # Exact additive identity: same dtype, same P2P/L2P expressions, bijective
    # scatter permutation -> agrees to 0 ULP on CPU (within 1e-14 / 1e-6 under
    # any XLA FMA fusion difference).
    summed = a_near + a_far
    rtol = 1e-14 if dtype == jnp.float64 else 1e-6
    np.testing.assert_allclose(np.asarray(summed), np.asarray(total), rtol=rtol, atol=0)
    assert np.array_equal(np.asarray(summed), np.asarray(total))


def test_nearfield_positions_and_masses_override_and_momentum_conservation():
    """``nearfield_accelerations(..., positions=x_drifted, masses=m_new)`` evaluates
    the frozen P2P CSR at updated coordinates/masses and conserves momentum."""
    x0, v0, m0, _ = _make_system(jnp.float64)
    solver = _make_solver(dtype=jnp.float64)
    prov, topo = FusedForceProvider.prepare(
        solver, x0, m0, leaf_size=LEAF, max_order=ORDER, theta=THETA
    )
    assert int(topo.prepared.compact_far_pairs.far_pair_count) > 0

    # 1. Momentum conservation of both components at original positions.
    a_near0, a_far0 = prov.split_accelerations(topo)
    scale_near0 = float(jnp.sum(jnp.abs(m0[:, None] * a_near0)))
    scale_far0 = float(jnp.sum(jnp.abs(m0[:, None] * a_far0)))
    # Symmetric near list: exact pairwise antisymmetry -> round-off (~1e-15).
    mom_near0 = float(jnp.linalg.norm(jnp.sum(m0[:, None] * a_near0, axis=0)))
    assert mom_near0 <= 1e-13 * scale_near0
    # Far field momentum cancels to FMM truncation error at p=4, theta=0.6.
    mom_far0 = float(jnp.linalg.norm(jnp.sum(m0[:, None] * a_far0, axis=0)))
    assert mom_far0 <= 1e-3 * scale_far0

    # 2. Drifted positions + perturbed masses on the SAME frozen topology.
    x_drifted = x0 + 0.03 * v0
    m_new = m0 * jnp.linspace(0.8, 1.2, N, dtype=jnp.float64)
    params = ForceParams(G=1.7, eps2=(1.5 * SOFTENING) ** 2)

    a_near_drifted = prov.nearfield_accelerations(
        topo, params, positions=x_drifted, masses=m_new
    )
    oracle = _direct_nearfield_from_csr(
        topo,
        np.asarray(x_drifted),
        np.asarray(m_new),
        G=1.7,
        eps2=(1.5 * SOFTENING) ** 2,
    )
    # Matches exact CSR direct-sum oracle to fp64 round-off (~1e-14).
    np.testing.assert_allclose(
        np.asarray(a_near_drifted), oracle, rtol=1e-12, atol=1e-13
    )

    # Pairwise antisymmetry still holds to round-off at drifted positions!
    mom_drifted = float(
        jnp.linalg.norm(jnp.sum(m_new[:, None] * a_near_drifted, axis=0))
    )
    scale_drifted = float(jnp.sum(jnp.abs(m_new[:, None] * a_near_drifted)))
    assert mom_drifted <= 1e-13 * scale_drifted


def test_split_validation_and_params_overflow():
    """Public boundary checks fail loudly and ``params_overflow`` / ``capacity_ok``
    behave identically to ``accelerations``."""
    x0, _, m0, _ = _make_system(jnp.float64)
    solver = _make_solver(dtype=jnp.float64, softening_kernel="ferrers3")
    prov, topo = FusedForceProvider.prepare(
        solver, x0, m0, leaf_size=LEAF, max_order=ORDER, theta=THETA
    )
    assert bool(prov.capacity_ok(topo))
    assert bool(overflow_ok(topo.overflow_bits()))

    with pytest.raises(ValueError, match="order must be"):
        prov.farfield_accelerations(topo, order="bad")
    with pytest.raises(ValueError, match="order must be"):
        prov.nearfield_accelerations(topo, order="bad")
    with pytest.raises(ValueError, match="order must be"):
        prov.split_accelerations(topo, order="bad")
    with pytest.raises(ValueError, match="positions must have shape"):
        prov.nearfield_accelerations(topo, positions=jnp.zeros((N, 2)))
    with pytest.raises(ValueError, match="masses must have shape"):
        prov.nearfield_accelerations(topo, masses=jnp.zeros((N + 1,)))

    # Compact kernel (ferrers3): eps2 beyond walk_eps2 sets OVERFLOW_PARAMS.
    walk_limit = prov.walk_eps2()
    assert walk_limit is not None
    huge_params = ForceParams(G=jnp.asarray(1.0), eps2=jnp.asarray(10.0 * walk_limit))
    assert int(prov.params_overflow(huge_params)) == OVERFLOW_PARAMS


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32], ids=["f64", "f32"])
def test_differentiable_nearfield_grad_vjp_jvp_matches_finite_differences(dtype):
    """``jax.grad``, ``jax.vjp`` and ``jax.jvp`` through
    ``differentiable_nearfield_accelerations`` with updated ``positions``,
    ``masses`` and traced ``ForceParams(G, eps2)`` match central differences."""
    x0, v0, m0, w = _make_system(dtype)
    solver = _make_solver(dtype=dtype)
    prov, topo = FusedForceProvider.prepare(
        solver, x0, m0, leaf_size=LEAF, max_order=ORDER, theta=THETA
    )
    x_drifted = x0 + jnp.asarray(0.02, dtype) * v0
    g0 = jnp.asarray(1.3, dtype)
    e0 = jnp.asarray(SOFTENING**2, dtype)

    def near_fn(x, m, g, eps2):
        return prov.differentiable_nearfield_accelerations(
            topo,
            ForceParams(G=g, eps2=eps2),
            positions=x,
            masses=m,
        )

    def loss(x, m, g, eps2):
        return jnp.sum(w * near_fn(x, m, g, eps2))

    # Forward matches nearfield_accelerations bitwise.
    np.testing.assert_array_equal(
        np.asarray(near_fn(x_drifted, m0, g0, e0)),
        np.asarray(
            prov.nearfield_accelerations(
                topo, ForceParams(G=g0, eps2=e0), positions=x_drifted, masses=m0
            )
        ),
    )

    # Reverse-mode: jax.grad and jax.vjp agree.
    grads = jax.jit(jax.grad(loss, argnums=(0, 1, 2, 3)))(x_drifted, m0, g0, e0)
    _, pullback = jax.vjp(near_fn, x_drifted, m0, g0, e0)
    vjp_grads = pullback(w)
    vjp_rtol = 1e-13 if dtype == jnp.float64 else 1e-5
    for g_grad, g_vjp in zip(grads, vjp_grads):
        np.testing.assert_allclose(
            np.asarray(g_grad), np.asarray(g_vjp), rtol=vjp_rtol, atol=0
        )

    # Forward-mode: jax.jvp matches reverse-mode directional derivative.
    rng = np.random.default_rng(11)
    tx = jnp.asarray(rng.normal(size=(N, 3)), dtype)
    tm = jnp.asarray(rng.normal(size=(N,)), dtype)
    tg = jnp.asarray(0.4, dtype)
    te = jnp.asarray(0.1 * SOFTENING**2, dtype)

    _, tangent = jax.jvp(near_fn, (x_drifted, m0, g0, e0), (tx, tm, tg, te))
    jvp_dir = float(jnp.sum(w * tangent))
    rev_dir = float(
        jnp.sum(grads[0] * tx) + jnp.sum(grads[1] * tm) + grads[2] * tg + grads[3] * te
    )
    jvp_rtol = 1e-12 if dtype == jnp.float64 else 1e-4
    np.testing.assert_allclose(jvp_dir, rev_dir, rtol=jvp_rtol)

    # Central finite differences in each argument.
    value_near = jax.jit(loss)
    h_scale = 1e-6 if dtype == jnp.float64 else 1e-3
    fd_rtol = 1e-6 if dtype == jnp.float64 else 2e-2
    primals = (x_drifted, m0, g0, e0)
    dirs = (tx, tm, jnp.asarray(1.0, dtype), jnp.asarray(1.0, dtype))
    steps = (
        h_scale,
        h_scale * float(jnp.max(jnp.abs(m0))),
        h_scale,
        h_scale * float(e0),
    )
    for idx, (name, d, h) in enumerate(zip(("x", "m", "G", "eps2"), dirs, steps)):
        plus, minus = list(primals), list(primals)
        plus[idx] = primals[idx] + jnp.asarray(h, dtype) * d
        minus[idx] = primals[idx] - jnp.asarray(h, dtype) * d
        fd = (float(value_near(*plus)) - float(value_near(*minus))) / (2.0 * h)
        exact = float(jnp.sum(grads[idx] * d))
        assert exact != 0.0, f"{name} gradient unexpectedly zero"
        np.testing.assert_allclose(
            exact,
            fd,
            rtol=fd_rtol,
            err_msg=f"nearfield {dtype} FD mismatch for {name}",
        )


def test_differentiable_farfield_l2p_params_grad_and_jvp_f32():
    """Two-arg L2P-only ``differentiable_farfield_accelerations`` differentiates
    cleanly in ``ForceParams(G, eps2)`` in float32 under ``grad``, ``vjp`` and
    ``jvp``."""
    dtype = jnp.float32
    x0, _, m0, w = _make_system(dtype)
    solver = _make_solver(dtype=dtype)
    prov, topo = FusedForceProvider.prepare(
        solver, x0, m0, leaf_size=LEAF, max_order=ORDER, theta=THETA
    )
    assert int(topo.prepared.compact_far_pairs.far_pair_count) > 0
    g0 = jnp.asarray(1.25, dtype)
    e0 = jnp.asarray(SOFTENING**2, dtype)

    def far_params_only(g, eps2):
        return prov.differentiable_farfield_accelerations(
            topo, ForceParams(G=g, eps2=eps2)
        )

    def loss_params(g, eps2):
        return jnp.sum(w * far_params_only(g, eps2))

    dg, de = jax.grad(loss_params, argnums=(0, 1))(g0, e0)
    _, pullback = jax.vjp(far_params_only, g0, e0)
    dg_vjp, de_vjp = pullback(w)
    _, t_g = jax.jvp(
        far_params_only, (g0, e0), (jnp.asarray(1.0, dtype), jnp.asarray(0.0, dtype))
    )
    # loss_params is exact linear in G, so h_g = 1e-1 has zero truncation error
    # and avoids float32 subtraction cancellation (h_g = 1e-3 loses ~3 digits).
    h_g = 1e-1
    fd_g = (float(loss_params(g0 + h_g, e0)) - float(loss_params(g0 - h_g, e0))) / (
        2.0 * h_g
    )
    assert np.isfinite(float(dg)) and float(dg) != 0.0
    assert float(de) == 0.0 and float(de_vjp) == 0.0
    np.testing.assert_allclose(float(dg), float(dg_vjp), rtol=1e-5)
    np.testing.assert_allclose(float(dg), float(jnp.sum(w * t_g)), rtol=1e-5)
    np.testing.assert_allclose(float(dg), fd_g, rtol=1e-4)


def test_differentiable_farfield_grad_vjp_jvp_and_additive_grad():
    """``differentiable_farfield_accelerations`` matches central differences in
    ``positions``, ``masses`` and ``G`` (reverse and forward AD) in float64,
    and its gradient plus nearfield's equals ``differentiable_accelerations``'s.

    Uses ``max_order=2`` (matching ``test_fused_differentiable_step.py``) with
    ``far_pair_count > 0`` asserted explicitly so the full P2M/M2M/M2L/L2L/L2P
    chain is exercised while keeping CPU reverse compilation fast.
    """
    dtype = jnp.float64
    order_ad = 2
    x0, _, m0, w = _make_system(dtype)
    solver = _make_solver(dtype=dtype)
    prov, topo = FusedForceProvider.prepare(
        solver,
        x0,
        m0,
        leaf_size=LEAF,
        max_order=order_ad,
        theta=THETA,
        differentiable=True,
    )
    assert int(topo.prepared.compact_far_pairs.far_pair_count) > 0
    g0 = jnp.asarray(1.25, dtype)
    e0 = jnp.asarray(SOFTENING**2, dtype)

    # 1. Two-arg L2P-only call: differentiable in params.G (and 0 in eps2).
    def far_params_only(g, eps2):
        return prov.differentiable_farfield_accelerations(
            topo, ForceParams(G=g, eps2=eps2)
        )

    dg_l2p, de_l2p = jax.grad(lambda g, e: jnp.sum(w * far_params_only(g, e)), (0, 1))(
        g0, e0
    )
    _, t_l2p = jax.jvp(
        far_params_only, (g0, e0), (jnp.asarray(1.0, dtype), jnp.asarray(0.0, dtype))
    )
    np.testing.assert_allclose(float(dg_l2p), float(jnp.sum(w * t_l2p)), rtol=1e-12)
    assert float(de_l2p) == 0.0

    # 2. Full far-field chain with live positions, masses and params.
    plan, symmetric = prov.grad_plan(topo)
    assert bool(symmetric)

    def far_live(x, m, g, eps2):
        return prov.differentiable_farfield_accelerations(
            topo,
            ForceParams(G=g, eps2=eps2),
            positions=x,
            masses=m,
            plan=plan,
        )

    def loss_far(x, m, g, eps2):
        return jnp.sum(w * far_live(x, m, g, eps2))

    # Reverse-mode: jax.grad and jax.vjp agree.
    grads_far = jax.jit(jax.grad(loss_far, argnums=(0, 1, 2, 3)))(x0, m0, g0, e0)

    @jax.jit
    def run_vjp(x, m, g, eps2, cotangent):
        _, pullback = jax.vjp(far_live, x, m, g, eps2)
        return pullback(cotangent)

    vjp_far = run_vjp(x0, m0, g0, e0, w)
    for g_grad, g_vjp in zip(grads_far, vjp_far):
        assert np.all(np.isfinite(np.asarray(g_grad)))
        scale = float(np.max(np.abs(np.asarray(g_grad))))
        np.testing.assert_allclose(
            np.asarray(g_grad),
            np.asarray(g_vjp),
            rtol=1e-12,
            atol=1e-12 * max(scale, 1.0),
        )
    assert float(grads_far[3]) == 0.0

    # Forward-mode (ad_mode="forward") agrees with reverse-mode directional deriv.
    # Jitted so inner donated M2L buffers stay inside one XLA compilation.
    rng = np.random.default_rng(19)
    tx = jnp.asarray(rng.normal(size=(N, 3)), dtype)
    tm = jnp.asarray(rng.normal(size=(N,)), dtype)
    tg = jnp.asarray(0.3, dtype)
    te = jnp.asarray(0.0, dtype)

    @jax.jit
    def run_jvp(x, m, g, eps2, dx, dm, dg, de):
        with ad_mode_override("forward"):
            return jax.jvp(far_live, (x, m, g, eps2), (dx, dm, dg, de))

    _, tangent = run_jvp(x0, m0, g0, e0, tx, tm, tg, te)
    jvp_dir = float(jnp.sum(w * tangent))
    rev_dir = float(
        jnp.sum(grads_far[0] * tx) + jnp.sum(grads_far[1] * tm) + grads_far[2] * tg
    )
    np.testing.assert_allclose(jvp_dir, rev_dir, rtol=1e-11)

    # Central finite differences in x, m, G.
    value_far = jax.jit(loss_far)
    h_scale = 1e-6
    primals = (x0, m0, g0, e0)
    dirs = (tx, tm, jnp.asarray(1.0, dtype))
    steps = (h_scale, h_scale * float(jnp.max(jnp.abs(m0))), h_scale)
    for idx, (name, d, h) in enumerate(zip(("x", "m", "G"), dirs, steps)):
        plus, minus = list(primals), list(primals)
        plus[idx] = primals[idx] + jnp.asarray(h, dtype) * d
        minus[idx] = primals[idx] - jnp.asarray(h, dtype) * d
        fd = (float(value_far(*plus)) - float(value_far(*minus))) / (2.0 * h)
        exact = float(jnp.sum(grads_far[idx] * d))
        assert exact != 0.0, f"farfield {name} gradient unexpectedly zero"
        np.testing.assert_allclose(
            exact,
            fd,
            rtol=1e-6,
            err_msg=f"farfield f64 FD mismatch for {name}",
        )

    # 3. Additive gradient identity: grad(near) + grad(far) == grad(total).
    grads_near = jax.jit(
        jax.grad(
            lambda x, m, g, e: jnp.sum(
                w
                * prov.differentiable_nearfield_accelerations(
                    topo, ForceParams(G=g, eps2=e), positions=x, masses=m
                )
            ),
            argnums=(0, 1, 2, 3),
        )
    )(x0, m0, g0, e0)
    grads_total = jax.jit(
        jax.grad(
            lambda x, m, g, e: jnp.sum(
                w
                * prov.differentiable_accelerations(
                    topo, x, m, ForceParams(G=g, eps2=e), plan=plan
                )
            ),
            argnums=(0, 1, 2, 3),
        )
    )(x0, m0, g0, e0)
    for g_n, g_f, g_t in zip(grads_near, grads_far, grads_total):
        scale = float(np.max(np.abs(np.asarray(g_t))))
        np.testing.assert_allclose(
            np.asarray(g_n + g_f),
            np.asarray(g_t),
            rtol=1e-12,
            atol=1e-12 * max(scale, 1.0),
        )


def test_differentiable_nearfield_gradient_gate_on_asymmetric_csr(monkeypatch):
    """On the Pallas CSR lane, an asymmetric near list gates the reverse gradient
    to NaN via ``_gradient_gate``, matching ``differentiable_step``."""
    from jaccpot.runtime import _large_n_grad

    monkeypatch.setenv("JACCPOT_NEARFIELD_PALLAS_INTERPRET", "1")
    monkeypatch.setenv("JACCPOT_NEARFIELD_LEAFPAIR_CSR", "1")

    x0, _, m0, w = _make_system(jnp.float64)
    solver = _make_solver(dtype=jnp.float64, use_pallas=True)
    prov, topo = FusedForceProvider.prepare(
        solver, x0, m0, leaf_size=LEAF, max_order=ORDER, theta=THETA
    )

    monkeypatch.setattr(
        _large_n_grad,
        "_near_list_symmetric_on_device",
        lambda neighbor_list: jnp.asarray(False),
    )

    def loss(x, m):
        acc = prov.differentiable_nearfield_accelerations(topo, positions=x, masses=m)
        return jnp.sum(w * acc)

    dx, dm = jax.grad(loss, argnums=(0, 1))(x0, m0)
    assert np.all(np.isnan(np.asarray(dx)))
    assert np.all(np.isnan(np.asarray(dm)))
