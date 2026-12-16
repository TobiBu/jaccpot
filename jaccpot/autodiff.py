"""Autodiff helpers for Jaccpot."""

from __future__ import annotations

from typing import Optional, Tuple, Union

import jax.numpy as jnp
from jax import lax
from jaxtyping import Array, Float

from jaccpot.softening import (
    combine_pair_softening_params,
    masked_pair_factors,
    per_particle_softening_params,
    resolve_softening_combine,
    resolve_softening_kernel,
    softening_params,
    validate_softening,
)


def direct_sum_gravitational_acceleration(
    positions: Float[Array, "n 3"],
    masses: Float[Array, "n"],
    *,
    theta: float = 0.6,
    G: float = 1.0,
    softening: Union[float, Array] = 1e-3,
    bounds: Optional[Tuple[Float[Array, "3"], Float[Array, "3"]]] = None,
    leaf_size: int = 16,
    max_order: int = 4,
    softening_kernel: Optional[str] = None,
    softening_combine: Optional[str] = None,
    return_potential: bool = False,
) -> Union[Array, Tuple[Array, Array]]:
    """Gravitational accelerations by direct O(N^2) summation, differentiably.

    Renamed from ``differentiable_gravitational_acceleration`` (audit 2.4). The old
    name read as "the differentiable version of jaccpot's acceleration", which it is
    not -- that is
    :meth:`jaccpot.FastMultipoleMethod.differentiable_accelerations`, the FMM itself,
    end-to-end differentiable at fixed topology. The distinguishing fact here is
    **direct sum**, not differentiability: everything in this library is
    differentiable. ARCHITECTURE sections 2 and 6 and this docstring each used to
    spend a paragraph disclaiming the old name; the name now carries it.

    Retained as the simple exact-gradient reference and as the **gradient oracle**
    for tests: ``jax.grad`` of the FMM must match ``jax.grad`` of this sum to the
    FMM's own force accuracy.

    It deliberately accepts the same FMM-shaped keyword arguments (``theta``,
    ``bounds``, ``leaf_size``, ``max_order``) purely for drop-in signature
    compatibility with the FMM call -- they do not apply to direct summation and
    are ignored. Only ``G`` and ``softening`` affect the result.

    Parameters
    ----------
    positions : Float[Array, 'n 3']
        Particle positions ``[N, 3]``. Any order; unlike the FMM there is no Morton
        sort, so the output is aligned with the input.
    masses : Float[Array, 'n']
        Particle masses ``[N]``.
    theta : float
        **Ignored.** Accepted for signature compatibility with the FMM.
    G : float
        Gravitational constant, applied as a plain multiplier.
    softening : Union[float, Array]
        Plummer-equivalent softening length, either a scalar or a 1D array of
        shape ``(N,)`` for per-particle softening.
    bounds : Optional[Tuple[Float[Array, '3'], Float[Array, '3']]]
        **Ignored.** Accepted for signature compatibility with the FMM.
    leaf_size : int
        **Ignored.** Accepted for signature compatibility with the FMM.
    max_order : int
        **Ignored.** There is no expansion here, so there is no truncation error --
        which is precisely what makes this a usable oracle.

    softening_kernel : Optional[str]
        The pair kernel (:mod:`jaccpot.softening`); ``None`` gives the default.
        ``softening`` is the Plummer-equivalent length for every kernel.
    softening_combine : Optional[str]
        Symmetric pairwise combining rule when ``softening`` is 1D
        (``"max"`` or ``"mean"``; ``None`` gives ``"max"``).
    return_potential : bool
        When ``True``, also return per-particle potentials ``[N]`` computed with
        the exact same pair kernel and combining rule (self excluded).

    Returns
    -------
    Union[Array, Tuple[Array, Array]]
        Accelerations ``[N, 3]`` in input order, or ``(accelerations, potential)``
        when ``return_potential=True``.

    Notes
    -----
    Differentiable in ``positions``, ``masses`` and ``G``; not in ``softening``
    (it is squared into a constant) and not in the ignored arguments.

    ``O(N^2)`` in time and memory -- the ``[N, N, 3]`` pairwise difference tensor is
    materialised, so this is for gradient work at modest ``N``, not evaluation at
    scale. Self-interaction is removed by a diagonal mask rather than by skipping,
    which keeps the computation dense and jittable.

    fp32 matmul precision is pinned to ``lax.Precision.HIGHEST`` in the final
    contraction, for the same reason it is pinned across the operators: XLA
    otherwise lowers fp32 matmuls to TF32 on Ampere+ and an oracle with a ~6e-04
    accuracy floor cannot validate anything below that floor.
    """

    # FMM-shaped args accepted for API parity only; direct sum ignores them.
    del theta, bounds, leaf_size, max_order

    n = int(positions.shape[0])
    per_particle = validate_softening(softening, num_particles=n)
    combine = resolve_softening_combine(softening_combine)
    diffs = positions[:, None, :] - positions[None, :, :]
    kernel = resolve_softening_kernel(softening_kernel)

    if not per_particle and not return_potential:
        if kernel == "plummer":
            dist2 = jnp.sum(diffs * diffs, axis=-1) + softening**2
            inv_dist = jnp.where(dist2 > 0, jnp.power(dist2, -0.5), 0.0)
            inv_dist3 = inv_dist**3
        else:
            r2 = jnp.sum(diffs * diffs, axis=-1)
            params = softening_params(kernel, softening, positions.dtype)
            inv_dist3 = masked_pair_factors(r2, r2 > 0, params, kernel)[0]
        weights = masses[None, :] * inv_dist3
        weights = weights * (1.0 - jnp.eye(n, dtype=positions.dtype))
        return -G * jnp.einsum(
            "ij,ijk->ik", weights, diffs, precision=lax.Precision.HIGHEST
        )

    r2 = jnp.sum(diffs * diffs, axis=-1)
    off_diag = ~jnp.eye(n, dtype=bool)
    if per_particle:
        pp = per_particle_softening_params(
            kernel, softening, combine=combine, dtype=positions.dtype
        )
        params = combine_pair_softening_params(
            pp[:, None, 0],
            pp[:, None, 1],
            pp[None, :, 0],
            pp[None, :, 1],
            kernel,
            combine,
        )
    else:
        params = softening_params(kernel, softening, positions.dtype)
    active = off_diag & ((r2 > 0.0) | (params[0] > 0.0))
    inv_dist3, psi, _ = masked_pair_factors(
        r2, active, params, kernel, potential=bool(return_potential)
    )
    weights = masses[None, :] * inv_dist3
    acc = -G * jnp.einsum("ij,ijk->ik", weights, diffs, precision=lax.Precision.HIGHEST)
    if not return_potential:
        return acc
    pot = -G * jnp.einsum("ij,j->i", psi, masses, precision=lax.Precision.HIGHEST)
    return acc, pot


__all__ = ["direct_sum_gravitational_acceleration"]
