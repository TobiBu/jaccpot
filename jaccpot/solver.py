"""Preset-first FMM solver facade for Jaccpot."""

from __future__ import annotations

import dataclasses
import warnings
from dataclasses import replace
from typing import (
    Any,
    Callable,
    Literal,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
    overload,
)

import jax
import jax.numpy as jnp
from jaxtyping import Array, DTypeLike, Float, Int

from .basis import BasisInterface, RealSHBasis
from .config import (
    Basis,
    FarFieldConfig,
    FMMAdvancedConfig,
    FMMPreset,
    GradConfig,
    NearFieldConfig,
    RuntimePolicyConfig,
    TreeConfig,
)
from .production import GALAXY_SETTINGS, GalaxySettings
from .runtime._large_n_types import LargeNPreparedState
from .runtime.dtypes import require_x64
from .runtime.fmm import FMMEngine as _RuntimeFMM
from .runtime.fmm import FMMPreparedState
from .runtime.fmm_constants import _LARGE_N_GPU_UPWARD_LEAF_BATCH_SIZE
from .runtime.fused_topology import ForceParams, _is_static
from .runtime.strict_carry import StrictParticleCarry
from .softening import resolve_softening_kernel


def _default_advanced_for_preset(preset: FMMPreset) -> FMMAdvancedConfig:
    """Return default advanced overrides for a high-level preset.

    Parameters
    ----------
    preset : FMMPreset
        Normalized preset. Any value other than the four named below falls
        through to ``ACCURATE``, which is therefore the default rather than an
        error case.

    Returns
    -------
    FMMAdvancedConfig
        A fresh config; the caller may pass its own ``advanced=`` instead, in
        which case this is never called.
    """
    if preset is FMMPreset.FAST:
        return FMMAdvancedConfig()
    if preset is FMMPreset.LARGE_N_GPU:
        cfg = FMMAdvancedConfig()
        return replace(
            cfg,
            tree=replace(
                cfg.tree,
                tree_type="radix",
                mode="static_radix",
                leaf_target=64,
                refine_local=False,
                max_refine_levels=0,
                aspect_threshold=16.0,
            ),
            farfield=replace(
                cfg.farfield,
                m2l_chunk_size=None,
                l2l_chunk_size=None,
                streamed_far_pairs=True,
                mixed_order=False,
                mixed_order_min_order=None,
            ),
            nearfield=replace(
                cfg.nearfield,
                mode="bucketed",
                edge_chunk_size=256,
                precompute_scatter_schedules=False,
            ),
            runtime=replace(
                cfg.runtime,
                host_refine_mode="off",
                jit_tree=True,
                jit_traversal=True,
                memory_objective="minimum_memory",
                traversal_config=None,
                max_pair_queue=None,
                pair_process_block=None,
                enable_interaction_cache=False,
                retain_traversal_result=False,
                retain_interactions=False,
                upward_leaf_batch_size=_LARGE_N_GPU_UPWARD_LEAF_BATCH_SIZE,
            ),
            mac_type="dehnen",
            dehnen_radius_scale=1.0,
        )
    if preset is FMMPreset.GALAXY:
        return _galaxy_advanced(GALAXY_SETTINGS)
    if preset is FMMPreset.BALANCED:
        cfg = FMMAdvancedConfig()
        return replace(
            cfg,
            nearfield=replace(cfg.nearfield, mode="bucketed", edge_chunk_size=512),
        )
    # ACCURATE
    cfg = FMMAdvancedConfig()
    return replace(
        cfg,
        tree=replace(cfg.tree, mode="lbvh", refine_local=True, max_refine_levels=1),
        # "auto", not "baseline". This preset's accuracy comes from the tree
        # (refine_local + an extra refinement level) and from the expansion, not
        # from how the near field is traversed: baseline and bucketed visit the
        # same leaf pairs and agree to one ulp at fp64 (4.2e-16 rel-L2 at
        # N=8192). Pinning "baseline" only forced the per-pair reference scan,
        # which on an A100 cost 507x at N=4096 and made this preset 139x slower
        # than large_n_gpu. On a CPU "auto" still resolves to baseline here, so
        # this changes the GPU answer only.
        nearfield=replace(cfg.nearfield, mode="auto"),
        runtime=replace(cfg.runtime, host_refine_mode="on"),
    )


def _galaxy_advanced(settings: GalaxySettings) -> FMMAdvancedConfig:
    """The advanced config of ``preset="galaxy"``, from its settings.

    Field for field what ``bench/fused_memory_budget.py --cubic-bounds --mac-type
    dehnen_error`` passes -- built on :class:`FMMAdvancedConfig`'s defaults, not on
    ``LARGE_N_GPU``'s, and with the near field ``"auto"``, not that preset's
    ``"bucketed"`` -- so the preset compiles the programs the production rows are
    measured with (S3 R7b, ``bench/provider_hlo_identity.py``'s ``galaxy_*`` pair).
    The engine's ``large_n_gpu`` profile canonicalizes the rest; the MAC's target,
    estimator and force scale are constructor arguments
    (:func:`_default_criterion_for_preset`).

    Parameters
    ----------
    settings : GalaxySettings
        The constructor half is read here: leaf size (as the leaf target), cell
        level floor, leaf capacity and headroom, the Morton box's shape,
        expansion order (as ``fixed_order``) and MAC.

    Returns
    -------
    FMMAdvancedConfig
        A fresh config.
    """
    return FMMAdvancedConfig(
        tree=TreeConfig(
            mode="static_radix",
            leaf_target=int(settings.leaf_size),
            leaf_partition="cells",
            leaf_capacity=settings.leaf_capacity,
            cell_min_level=(
                settings.cell_min_level
                if settings.cell_min_level == "auto"
                else int(settings.cell_min_level)
            ),
            leaf_headroom=(
                float(settings.leaf_headroom)
                if settings.leaf_capacity == "auto"
                else None
            ),
            cubic_bounds=bool(settings.cubic_bounds),
        ),
        nearfield=NearFieldConfig(mode="auto"),
        runtime=RuntimePolicyConfig(fixed_order=int(settings.max_order)),
        mac_type=str(settings.mac_type),
    )


def _default_theta_for_preset(preset: FMMPreset) -> float:
    """The opening angle a preset uses when the constructor is given none.

    Parameters
    ----------
    preset : FMMPreset
        Normalized preset.

    Returns
    -------
    float
        ``GalaxySettings.theta`` (0.8) for ``GALAXY``; 0.6, the constructor's
        historical default, for every other preset.
    """
    if preset is FMMPreset.GALAXY:
        return float(GALAXY_SETTINGS.theta)
    return 0.6


def _default_criterion_for_preset(
    preset: FMMPreset,
    *,
    mac_type: str,
    adaptive_eps: Optional[float],
    adaptive_error_model: Optional[str],
    mac_force_scale_mode: Optional[str],
) -> tuple:
    """The accuracy target, error model and force scale a solver is built with.

    ``"galaxy"`` under ``mac_type="dehnen_error"`` (its default since 2026-10-21,
    :class:`~jaccpot.production.GalaxySettings`) fills what the constructor was not
    given as ``bench/fused_memory_budget.py --mac-type dehnen_error`` passes it: the
    settings' ``adaptive_eps`` (1e-4), the eq (15) estimator (``"dehnen_paper"``) and
    eq (16b)'s f_b (``"paper_fb"``). Every other preset, and ``"galaxy"`` on the
    geometric MAC, keeps the engine's defaults (``"tail_proxy"``, ``"prev"``, no
    target), so the geometric preset is the one it was.

    Parameters
    ----------
    preset : FMMPreset
        Normalized preset.
    mac_type : str
        The resolved MAC (the advanced config's, or the legacy keyword's).
    adaptive_eps : Optional[float]
        The constructor's.
    adaptive_error_model : Optional[str]
        The constructor's; ``None``: the preset's.
    mac_force_scale_mode : Optional[str]
        The constructor's; ``None``: the preset's.

    Returns
    -------
    tuple
        ``(adaptive_eps, adaptive_error_model, mac_force_scale_mode)``.
    """
    criterion = preset is FMMPreset.GALAXY and str(mac_type) == "dehnen_error"
    if criterion and adaptive_eps is None:
        adaptive_eps = GALAXY_SETTINGS.adaptive_eps
    if adaptive_error_model is None:
        adaptive_error_model = "dehnen_paper" if criterion else "tail_proxy"
    if mac_force_scale_mode is None:
        mac_force_scale_mode = "paper_fb" if criterion else "prev"
    return adaptive_eps, adaptive_error_model, mac_force_scale_mode


def _normalize_preset(preset: Union[FMMPreset, str]) -> FMMPreset:
    """Normalize user preset input to :class:`FMMPreset`.

    Parameters
    ----------
    preset : Union[FMMPreset, str]
        An enum member, or its value as a string. Strings are stripped and
        lowercased, so ``" Fast "`` is accepted.

    Returns
    -------
    FMMPreset
        The matching member. An unrecognized string raises ``ValueError`` from
        the enum lookup rather than from an explicit check here.
    """
    if isinstance(preset, FMMPreset):
        return preset
    return FMMPreset(str(preset).strip().lower())


class _BasisResolution(NamedTuple):
    """Resolved basis routing for public API and runtime backend.

    Attributes
    ----------
    public_name : str
        What ``FastMultipoleMethod.basis`` reports back to the user. Not always
        the string they passed: ``"solidfmm"`` reports ``"real"``.
    runtime_basis : Basis
        What the engine is constructed with. This is the name that selects the
        expansion algebra.
    basis_impl : Optional[BasisInterface]
        The basis object: a :class:`~jaccpot.RealSHBasis` or a caller's object
        named ``"real"``. It was ``None`` only for the Cartesian basis, removed in
        the 2026-10 cleanup (K).
    """

    public_name: str
    runtime_basis: Basis
    basis_impl: Optional[BasisInterface]


def _resolve_basis_input(basis: Union[Basis, BasisInterface, str]) -> _BasisResolution:
    """Normalize basis string/object to runtime expansion basis + metadata.

    The real spherical-harmonic basis is the only one. ``"solidfmm"`` names the
    spherical-harmonic family and is an **alias** for ``"real"``: both return the
    same runtime basis and the same :class:`~jaccpot.RealSHBasis`, so they produce
    bit-identical forces. Until the 2026-10 cleanup (C) ``"solidfmm"`` meant the
    complex basis, which agreed with the real one to round-off (4.5e-13 relative
    L2 in float64 at N=2048, p=4, theta=0.5). The complex and Cartesian bases were
    removed (C and K): their names are unknown strings.

    Parameters
    ----------
    basis : Union[Basis, BasisInterface, str]
        A basis name (stripped and lowercased) or an already-constructed
        :class:`~jaccpot.BasisInterface`. Passing an object routes it straight
        through as ``basis_impl``.

    Returns
    -------
    _BasisResolution
        Public name, runtime basis and implementation object.

    Raises
    ------
    ValueError
        If ``basis`` is a string that names no known basis, or a basis object's
        ``runtime_expansion_basis`` is not ``"solidfmm"`` or its ``name`` is not
        ``"real"``.
    TypeError
        If ``basis`` is neither a string nor a :class:`BasisInterface`.
    """
    if isinstance(basis, str):
        basis_norm = basis.strip().lower()
        if basis_norm in ("real", "solidfmm"):
            # Deliberately one branch for both spellings -- see the docstring.
            return _BasisResolution(
                public_name="real",
                runtime_basis="solidfmm",
                basis_impl=RealSHBasis(),
            )
        raise ValueError(
            f"basis must be one of 'real' or 'solidfmm' (the same basis), got '{basis}'"
        )

    if isinstance(basis, BasisInterface):
        runtime_basis = str(basis.runtime_expansion_basis).strip().lower()
        if runtime_basis != "solidfmm":
            raise ValueError("basis.runtime_expansion_basis must be 'solidfmm'")
        if str(basis.name).strip().lower() != "real":
            raise ValueError(f"basis.name must be 'real'; got {basis.name!r}")
        return _BasisResolution(
            public_name=str(basis.name),
            runtime_basis=runtime_basis,  # type: ignore[arg-type]
            basis_impl=basis,
        )

    raise TypeError("basis must be a string or BasisInterface implementation")


def _pop_legacy_common_overrides(
    *,
    basis: Union[Basis, BasisInterface, str],
    theta: float,
    G: float,
    softening: float,
    working_dtype: Optional[DTypeLike],
    legacy_kwargs: dict[str, Any],
) -> tuple[
    Union[Basis, BasisInterface, str], float, float, float, Optional[DTypeLike], bool
]:
    """Consume legacy constructor kwargs and map them to modern arguments.

    Each legacy spelling, when present, *wins* over the modern argument -- a
    caller who passes both gets the legacy value. That is deliberate: the old
    names were positional-in-spirit and explicit, whereas the modern ones carry
    defaults that a mixed call site would not have meant to select.

    Parameters
    ----------
    basis : Union[Basis, BasisInterface, str]
        Modern value, overridden by legacy ``expansion_basis``.
    theta : float
        Modern value, overridden by legacy ``theta``.
    G : float
        Modern value, overridden by legacy ``G``.
    softening : float
        Modern value, overridden by legacy ``softening``.
    working_dtype : Optional[DTypeLike]
        Modern value, overridden by legacy ``working_dtype``.
    legacy_kwargs : dict[str, Any]
        Mutated in place: every key consumed here is popped, so what remains
        after the two poppers have run is by construction unrecognized.

    Returns
    -------
    tuple[Union[Basis, BasisInterface, str], float, float, float, Optional[DTypeLike], bool]
        ``(basis, theta, G, softening, working_dtype, legacy_used)``. The final
        flag is what triggers the single ``DeprecationWarning``, so it must be
        threaded through the second popper rather than tested per argument.
    """
    used = False
    legacy_basis = legacy_kwargs.pop("expansion_basis", None)
    if legacy_basis is not None:
        basis = legacy_basis
        used = True
    legacy_theta = legacy_kwargs.pop("theta", None)
    if legacy_theta is not None:
        theta = float(legacy_theta)
        used = True
    legacy_softening = legacy_kwargs.pop("softening", None)
    if legacy_softening is not None:
        softening = float(legacy_softening)
        used = True
    legacy_g = legacy_kwargs.pop("G", None)
    if legacy_g is not None:
        G = float(legacy_g)
        used = True
    legacy_dtype = legacy_kwargs.pop("working_dtype", None)
    if legacy_dtype is not None:
        working_dtype = legacy_dtype
        used = True
    return basis, theta, G, softening, working_dtype, used


class _LegacyRuntimeOverrides(NamedTuple):
    """Runtime-facing settings after legacy kwargs have been folded in.

    Every field except the last two starts from ``advanced``/the preset and is
    then overridden if the matching legacy kwarg was supplied.

    Attributes
    ----------
    tree_type : Optional[str]
        Tree family. ``None`` here becomes ``"radix"`` at the engine call.
        Legacy name: ``tree_type``.
    tree_mode : Optional[str]
        Tree build mode. Legacy name: ``tree_build_mode``.
    target_leaf_particles : Optional[int]
        Leaf occupancy target. Legacy name: ``target_leaf_particles``.
    expanse_preset : Optional[str]
        The engine's own preset string, derived from :class:`FMMPreset`;
        ``None`` for presets the engine has no name for. Legacy name:
        ``preset``.
    mac_type : str
        Acceptance criterion; defaults to ``"dehnen"`` for the solidfmm basis
        and ``"bh"`` otherwise. Legacy name: ``mac_type``.
    nearfield_mode : str
        Near-field interaction mode. Legacy name: ``nearfield_mode``.
    nearfield_edge_chunk_size : int
        Bucketed near-field chunk size. Legacy name:
        ``nearfield_edge_chunk_size``.
    fixed_order : Optional[int]
        Resolved evaluate-stage expansion order. Modern value, overridden by
        legacy ``fixed_order``.
    fixed_max_leaf_size : Optional[int]
        Resolved evaluate-stage leaf-size cap. Modern value, overridden by legacy
        ``fixed_max_leaf_size``.
    legacy_used : bool
        Threaded in and out so both poppers contribute to one warning decision.
    """

    tree_type: Optional[str]
    tree_mode: Optional[str]
    target_leaf_particles: Optional[int]
    expanse_preset: Optional[str]
    mac_type: str
    nearfield_mode: str
    nearfield_edge_chunk_size: int
    fixed_order: Optional[int]
    fixed_max_leaf_size: Optional[int]
    legacy_used: bool


def _pop_legacy_runtime_overrides(
    *,
    preset_norm: FMMPreset,
    basis: Basis,
    advanced_cfg: FMMAdvancedConfig,
    legacy_kwargs: dict[str, Any],
    legacy_used: bool,
) -> _LegacyRuntimeOverrides:
    """Resolve runtime-facing legacy kwargs while preserving old behavior.

    Parameters
    ----------
    preset_norm : FMMPreset
        Normalized preset, used only to derive ``expanse_preset``.
    basis : Basis
        Resolved *runtime* basis, used only to pick the default ``mac_type``.
    advanced_cfg : FMMAdvancedConfig
        Supplies the starting value of every field a legacy kwarg can override.
    legacy_kwargs : dict[str, Any]
        Mutated in place; consumed keys are popped.
    legacy_used : bool
        Carried in from :func:`_pop_legacy_common_overrides` and returned
        possibly-set, so one warning covers both poppers.

    Returns
    -------
    _LegacyRuntimeOverrides
        Resolved settings, with ``legacy_used`` folded in.
    """
    tree_type = advanced_cfg.tree.tree_type
    legacy_tree_type = legacy_kwargs.pop("tree_type", None)
    if legacy_tree_type is not None:
        tree_type = str(legacy_tree_type)
        legacy_used = True

    tree_mode = advanced_cfg.tree.mode
    legacy_tree_mode = legacy_kwargs.pop("tree_build_mode", None)
    if legacy_tree_mode is not None:
        tree_mode = str(legacy_tree_mode)
        legacy_used = True

    target_leaf_particles = advanced_cfg.tree.leaf_target
    legacy_leaf_target = legacy_kwargs.pop("target_leaf_particles", None)
    if legacy_leaf_target is not None:
        target_leaf_particles = int(legacy_leaf_target)
        legacy_used = True

    if preset_norm is FMMPreset.FAST:
        expanse_preset = "fast"
    elif preset_norm in (FMMPreset.LARGE_N_GPU, FMMPreset.GALAXY):
        # galaxy runs on the large_n_gpu engine profile (its predicate,
        # `_is_large_n_gpu_production_profile`, matches this string)
        expanse_preset = "large_n_gpu"
    else:
        expanse_preset = None
    legacy_preset = legacy_kwargs.pop("preset", None)
    if legacy_preset is not None:
        if hasattr(legacy_preset, "value"):
            expanse_preset = str(legacy_preset.value)
        else:
            expanse_preset = str(legacy_preset)
        legacy_used = True

    mac_type = (
        str(advanced_cfg.mac_type)
        if advanced_cfg.mac_type is not None
        else ("dehnen" if basis == "solidfmm" else "bh")
    )
    legacy_mac_type = legacy_kwargs.pop("mac_type", None)
    if legacy_mac_type is not None:
        mac_type = str(legacy_mac_type)
        legacy_used = True

    nearfield_mode = advanced_cfg.nearfield.mode
    legacy_nearfield_mode = legacy_kwargs.pop("nearfield_mode", None)
    if legacy_nearfield_mode is not None:
        nearfield_mode = str(legacy_nearfield_mode)
        legacy_used = True

    nearfield_edge_chunk_size = advanced_cfg.nearfield.edge_chunk_size
    legacy_nf_chunk = legacy_kwargs.pop("nearfield_edge_chunk_size", None)
    if legacy_nf_chunk is not None:
        nearfield_edge_chunk_size = int(legacy_nf_chunk)
        legacy_used = True

    fixed_order = advanced_cfg.runtime.fixed_order
    legacy_fixed_order = legacy_kwargs.pop("fixed_order", None)
    if legacy_fixed_order is not None:
        fixed_order = legacy_fixed_order
        legacy_used = True
    if fixed_order is not None:
        fixed_order = int(fixed_order)

    fixed_max_leaf_size = advanced_cfg.runtime.fixed_max_leaf_size
    legacy_leaf_cap = legacy_kwargs.pop("fixed_max_leaf_size", None)
    if legacy_leaf_cap is not None:
        fixed_max_leaf_size = legacy_leaf_cap
        legacy_used = True
    if fixed_max_leaf_size is not None:
        fixed_max_leaf_size = int(fixed_max_leaf_size)

    return _LegacyRuntimeOverrides(
        tree_type=tree_type,
        tree_mode=tree_mode,
        target_leaf_particles=target_leaf_particles,
        expanse_preset=expanse_preset,
        mac_type=mac_type,
        nearfield_mode=nearfield_mode,
        nearfield_edge_chunk_size=nearfield_edge_chunk_size,
        fixed_order=fixed_order,
        fixed_max_leaf_size=fixed_max_leaf_size,
        legacy_used=legacy_used,
    )


class FastMultipoleMethod:
    """Preset-first facade over the FMM engine. The only public class.

    Construction is deliberately shallow: pick a :class:`~jaccpot.FMMPreset`, then
    override individual things through ``advanced=``
    (:class:`~jaccpot.FMMAdvancedConfig`). The keyword-only constructor arguments
    here resolve, together with the preset, into the engine's much wider argument
    set -- so this signature is the supported surface, and the exact set is frozen
    by ``test_facade_constructor_surface_is_frozen`` in
    ``tests/unit/test_public_api_surface.py``. That engine is
    ``runtime._fmm_impl.FMMEngine``, an implementation detail reached only through
    this facade; ``test_public_class_is_the_solver_facade`` pins which of the two
    ``jaccpot.FastMultipoleMethod`` resolves to.

    Every argument is keyword-only. The ones worth knowing before reading the
    per-argument docs:

    * ``basis`` defaults to ``"real"`` (Dehnen real harmonics), the only basis;
      ``"solidfmm"`` (the family name) is the same basis. Any other name raises.
      The complex basis was removed in the 2026-10 cleanup (C), and agreed with
      the real basis to round-off; the Cartesian basis was removed in K, having
      had a relative L2 force error of ~1.8e-1 *independent of expansion order*.
    * ``use_pallas=None`` resolves at construction: Pallas near field on where it
      can run (Ampere sm_80+), pure-JAX on sm_75 and CPU. An explicit ``True`` or
      ``False`` wins.
    * ``theta`` is the opening angle; smaller is more accurate and slower. Unset,
      it is the preset's: 0.8 for ``"galaxy"``, 0.6 for every other. Under
      ``mac_type="dehnen_error"`` (``"galaxy"``'s MAC) ``adaptive_eps`` decides
      the far pairs and ``theta`` none of them.

    Nothing is computed at construction: it only resolves configuration and builds
    the engine.

    Parameters
    ----------
    preset : Union[FMMPreset, str]
        Starting point for everything below. Determines the default ``advanced``
        config, and for ``"large_n_gpu"`` also forces fp32 when no dtype was
        requested, because that lane's kernels are fp32-only. ``"galaxy"`` is the
        fused lane's production configuration
        (:class:`jaccpot.production.GalaxySettings`): it also sets the defaults of
        ``theta``, ``softening_kernel`` and the precision from those settings, and
        under its MAC, ``dehnen_error``, those of ``adaptive_eps`` (1e-4),
        ``adaptive_error_model`` and ``mac_force_scale_mode``. For its geometric
        MAC pass ``advanced=`` the preset's own config with ``mac_type="dehnen"``
        (``docs/production.md``, "The MAC").
    basis : Union[Basis, BasisInterface, str]
        ``"real"`` (default) or its alias ``"solidfmm"``, as above; any other
        name raises a ``ValueError``. May also be a constructed
        :class:`~jaccpot.BasisInterface` named ``"real"``.
    m2l_impl : Optional[str]
        M2L translation implementation. ``None`` means "let the basis decide",
        which selects ``"rot_scale"`` for the real basis.
    adaptive_order : bool
        Choose the expansion order per interaction from ``p_gears`` instead of
        using ``max_order`` everywhere.
    p_gears : Optional[Sequence[int]]
        Candidate orders for ``adaptive_order``, smallest passing one wins.
        Ignored when ``adaptive_order`` is ``False``.
    use_pallas : Optional[bool]
        Near-field kernel selection; ``None`` auto-detects, as above.
    reuse_topology : bool
        Reuse the tree across calls instead of rebuilding every time. Trades
        accuracy for speed as the particles drift from the tree they were binned
        into.
    rebuild_every : int
        With ``reuse_topology``, rebuild after this many calls. Must be positive.
    mac_force_scale_mode : Optional[str]
        How the per-node force scale entering Dehnen's eq (16a) is obtained:
        ``"prev"`` reuses the previous full evaluation's accelerations,
        ``"paper"``/``"paper_fb"`` run a prepass, and the ``*_cached`` variants
        require a cached scale rather than computing one. ``None`` (default) takes
        the preset's: ``"paper_fb"`` for ``"galaxy"`` under ``dehnen_error``,
        ``"prev"`` otherwise.
    mac_force_scale_prepass_theta : Optional[float]
        Opening angle for the force-scale prepass's own traversal. ``None`` takes
        the default. Only consulted by the prepass modes.
    mac_force_scale_fb_inflation : float
        Inflates the far-field source-to-target distance so the eq (16b) scale
        stays a strict lower bound.
    mac_force_scale_floor : Optional[float]
        ``mac_type="dehnen_error"`` on the fused lane: floor each node's
        ``min_b f_b`` in eq (16a)'s threshold at this fraction, in ``(0, 1]``, of a
        certified lower bound that a correct f_b estimate always meets. It binds
        only where the carried estimate is wrong (#487). ``None`` (default): no
        floor.
    adaptive_error_model : Optional[str]
        Error estimator for adaptive acceptance: ``"tail_proxy"``,
        ``"dehnen_degree"``, or ``"dehnen_paper"`` -- the last being the eq (15)
        estimator, which also switches the node force-scale reduction from max to
        min. ``None`` (default) takes the preset's: ``"dehnen_paper"`` for
        ``"galaxy"`` under ``dehnen_error``, ``"tail_proxy"`` otherwise.
    adaptive_eps : Optional[float]
        Relative force-accuracy target of eq (16a). ``None`` takes the default:
        ``GalaxySettings.adaptive_eps`` (1e-4) for ``"galaxy"`` under
        ``dehnen_error``; none otherwise, which the paper MAC refuses.
    dehnen_geometry_mode : str
        How node centres and radii entering the Dehnen MAC are measured: ``"com"``
        (default), ``"exact"``, ``"tree"``, ``"tree_approx"`` or ``"runtime"``.
        Some modes run a host loop over nodes and warn.
    mac_theta_max : float
        Upper clamp on the opening angle the adaptive MAC may choose.
    theta : Optional[float]
        Opening angle. Smaller is more accurate and slower. ``None`` (default)
        takes the preset's: ``GalaxySettings.theta`` (0.8) for ``"galaxy"``, 0.6
        for every other preset. Under ``mac_type="dehnen_error"`` it does not
        gate acceptance (``GalaxySettings.theta``).
    G : float
        Gravitational constant.
    softening : float
        Softening length, Plummer-equivalent for every kernel (see
        :mod:`jaccpot.softening`): a compact kernel's support is
        ``support_factor(kernel) * softening``.
    softening_kernel : Optional[str]
        ``"ferrers3"``, ``"wendland_c2"`` or ``"plummer"``; ``None`` gives
        :data:`jaccpot.softening.DEFAULT_SOFTENING_KERNEL`. The compact kernels are
        exactly Newtonian past their support, and the walk then keeps every far
        pair at least that far apart (``FMMAdvancedConfig.softening_floor``), so the
        far field carries no softening error.
    precision : Optional[Literal['fp32', 'fp64']]
        Convenience spelling of ``working_dtype``. Passing both is an error unless
        they agree.
    working_dtype : Optional[DTypeLike]
        Explicit working dtype. ``None`` lets the preset decide: ``large_n_gpu``
        computes the force in float32 (the production lane); float64 there is the
        validation lane -- the same fused lane in float64, no time or memory
        budget. The state keeps the dtype it is passed in either way.
    advanced : Optional[FMMAdvancedConfig]
        Replaces the preset's advanced defaults wholesale -- it is not merged into
        them. Build it from the preset's own config if you mean to override only a
        few fields.
    **legacy_kwargs : Any
        Transitional expanse-era spellings. Any recognized key overrides its modern
        equivalent and triggers one ``DeprecationWarning``; anything left unconsumed
        is a ``TypeError``.

    Raises
    ------
    RuntimeError
        If ``jax_enable_x64`` is off (:func:`jaccpot.runtime.dtypes.require_x64`):
        every lane needs 64-bit types, whatever the working precision.
    ValueError
        If ``precision`` is not one of ``"fp32"``/``"fp64"`` or conflicts with an
        explicit ``working_dtype``.
    TypeError
        If any keyword argument was neither in the signature nor recognized as a
        legacy spelling.

    Notes
    -----
    Accuracy and gradient behaviour are properties of the *methods*, not the
    constructor, and are documented there:
    :meth:`compute_accelerations` for the forward path and
    :meth:`differentiable_accelerations` for exact fixed-topology gradients w.r.t.
    positions and masses. ``prepare_state`` is not traceable, so a ``state`` for the
    differentiable path must be built once, concretely, before ``jax.grad``.

    The differentiable path is configured through :class:`~jaccpot.GradConfig`, not
    through this constructor.
    """

    def __init__(  # noqa: DOC503 - RuntimeError is require_x64's
        self,
        *,
        preset: Union[FMMPreset, str] = FMMPreset.FAST,
        # Real (Dehnen) harmonics, the only basis; 'solidfmm' is its family name.
        basis: Union[Basis, BasisInterface, str] = "real",
        m2l_impl: Optional[str] = None,
        adaptive_order: bool = False,
        p_gears: Optional[Sequence[int]] = None,
        # None => resolve at construction: Pallas near-field ON where it can run
        # (Ampere sm_80+), pure-JAX only on sm_75/CPU. Explicit True/False wins.
        use_pallas: Optional[bool] = None,
        reuse_topology: bool = False,
        rebuild_every: int = 1,
        mac_force_scale_mode: Optional[str] = None,
        mac_force_scale_prepass_theta: Optional[float] = None,
        mac_force_scale_fb_inflation: float = 1.0,
        mac_force_scale_floor: Optional[float] = None,
        adaptive_error_model: Optional[str] = None,
        adaptive_eps: Optional[float] = None,
        dehnen_geometry_mode: str = "com",
        mac_theta_max: float = 1.0,
        theta: Optional[float] = None,
        G: float = 1.0,
        softening: float = 1e-3,
        softening_kernel: Optional[str] = None,
        precision: Optional[Literal["fp32", "fp64"]] = None,
        working_dtype: Optional[DTypeLike] = None,
        advanced: Optional[FMMAdvancedConfig] = None,
        **legacy_kwargs: Any,
    ):
        require_x64("FastMultipoleMethod")
        preset_norm = _normalize_preset(preset)
        if theta is None:
            theta = _default_theta_for_preset(preset_norm)
        if preset_norm is FMMPreset.GALAXY:
            if softening_kernel is None:
                softening_kernel = GALAXY_SETTINGS.softening_kernel
            if precision is None and working_dtype is None:
                precision = GALAXY_SETTINGS.precision
        # Transitional compatibility: allow legacy expanse-style kwargs so
        # notebooks/scripts can migrate import paths incrementally.
        legacy_kwargs = dict(legacy_kwargs)
        basis, theta, G, softening, working_dtype, legacy_used = (
            _pop_legacy_common_overrides(
                basis=basis,
                theta=theta,
                G=G,
                softening=softening,
                working_dtype=working_dtype,
                legacy_kwargs=legacy_kwargs,
            )
        )
        if precision is not None:
            precision_norm = str(precision).strip().lower()
            if precision_norm not in ("fp32", "fp64"):
                raise ValueError("precision must be one of ('fp32', 'fp64')")
            precision_dtype = jnp.float32 if precision_norm == "fp32" else jnp.float64
            if working_dtype is not None and jnp.dtype(working_dtype) != jnp.dtype(
                precision_dtype
            ):
                raise ValueError(
                    "precision conflicts with explicit working_dtype; "
                    "use only one or ensure they match"
                )
            working_dtype = precision_dtype
        basis_resolution = _resolve_basis_input(basis)
        runtime_basis = basis_resolution.runtime_basis
        resolved_m2l_impl = m2l_impl
        if resolved_m2l_impl is None and basis_resolution.public_name == "real":
            resolved_m2l_impl = "rot_scale"

        if preset_norm is FMMPreset.LARGE_N_GPU and working_dtype is None:
            # The large-N lane's production force is float32; an explicit float64
            # (precision="fp64") selects its validation lane.
            working_dtype = jnp.float32
        advanced_cfg = (
            _default_advanced_for_preset(preset_norm) if advanced is None else advanced
        )

        runtime_overrides = _pop_legacy_runtime_overrides(
            preset_norm=preset_norm,
            basis=runtime_basis,
            advanced_cfg=advanced_cfg,
            legacy_kwargs=legacy_kwargs,
            legacy_used=legacy_used,
        )
        legacy_used = runtime_overrides.legacy_used
        adaptive_eps, adaptive_error_model, mac_force_scale_mode = (
            _default_criterion_for_preset(
                preset_norm,
                mac_type=runtime_overrides.mac_type,
                adaptive_eps=adaptive_eps,
                adaptive_error_model=adaptive_error_model,
                mac_force_scale_mode=mac_force_scale_mode,
            )
        )

        traversal_config = advanced_cfg.runtime.traversal_config
        self._impl = _RuntimeFMM(
            preset=runtime_overrides.expanse_preset,
            theta=float(theta),
            G=float(G),
            softening=float(softening),
            softening_kernel=resolve_softening_kernel(softening_kernel),
            working_dtype=working_dtype,
            expansion_basis=runtime_basis,
            basis_impl=basis_resolution.basis_impl,
            m2l_impl=resolved_m2l_impl,
            adaptive_order=adaptive_order,
            p_gears=p_gears,
            use_pallas=use_pallas,
            reuse_topology=reuse_topology,
            rebuild_every=rebuild_every,
            mac_force_scale_mode=mac_force_scale_mode,
            mac_force_scale_prepass_theta=mac_force_scale_prepass_theta,
            mac_force_scale_fb_inflation=mac_force_scale_fb_inflation,
            mac_force_scale_floor=mac_force_scale_floor,
            adaptive_error_model=adaptive_error_model,
            adaptive_eps=adaptive_eps,
            dehnen_geometry_mode=dehnen_geometry_mode,
            mac_theta_max=mac_theta_max,
            farfield=FarFieldConfig(
                retain_far_pairs_for_grad=legacy_kwargs.pop(
                    "retain_far_pairs_for_grad",
                    advanced_cfg.farfield.retain_far_pairs_for_grad,
                ),
                streamed_far_pairs=legacy_kwargs.pop(
                    "streamed_far_pairs", advanced_cfg.farfield.streamed_far_pairs
                ),
                mixed_order=legacy_kwargs.pop(
                    "mixed_order_farfield", advanced_cfg.farfield.mixed_order
                ),
                mixed_order_min_order=legacy_kwargs.pop(
                    "mixed_order_min_order", advanced_cfg.farfield.mixed_order_min_order
                ),
                m2l_chunk_size=legacy_kwargs.pop(
                    "m2l_chunk_size", advanced_cfg.farfield.m2l_chunk_size
                ),
                l2l_chunk_size=legacy_kwargs.pop(
                    "l2l_chunk_size", advanced_cfg.farfield.l2l_chunk_size
                ),
            ),
            tree=TreeConfig(
                tree_type=runtime_overrides.tree_type or "radix",
                mode=runtime_overrides.tree_mode,
                leaf_target=runtime_overrides.target_leaf_particles,
                refine_local=legacy_kwargs.pop(
                    "refine_local", advanced_cfg.tree.refine_local
                ),
                max_refine_levels=legacy_kwargs.pop(
                    "max_refine_levels", advanced_cfg.tree.max_refine_levels
                ),
                aspect_threshold=legacy_kwargs.pop(
                    "aspect_threshold", advanced_cfg.tree.aspect_threshold
                ),
                leaf_partition=advanced_cfg.tree.leaf_partition,
                leaf_capacity=advanced_cfg.tree.leaf_capacity,
                cell_min_level=advanced_cfg.tree.cell_min_level,
                leaf_headroom=advanced_cfg.tree.leaf_headroom,
                cubic_bounds=advanced_cfg.tree.cubic_bounds,
            ),
            runtime_policy=dataclasses.replace(
                advanced_cfg.runtime,
                host_refine_mode=legacy_kwargs.pop(
                    "host_refine_mode", advanced_cfg.runtime.host_refine_mode
                ),
                fail_fast=bool(
                    legacy_kwargs.pop("fail_fast", advanced_cfg.runtime.fail_fast)
                ),
                memory_objective=str(
                    legacy_kwargs.pop(
                        "memory_objective", advanced_cfg.runtime.memory_objective
                    )
                ),
                memory_budget_bytes=legacy_kwargs.pop(
                    "memory_budget_bytes", advanced_cfg.runtime.memory_budget_bytes
                ),
                max_pair_queue=legacy_kwargs.pop(
                    "max_pair_queue", advanced_cfg.runtime.max_pair_queue
                ),
                pair_process_block=legacy_kwargs.pop(
                    "pair_process_block", advanced_cfg.runtime.pair_process_block
                ),
                traversal_config=legacy_kwargs.pop(
                    "traversal_config", traversal_config
                ),
                enable_interaction_cache=bool(
                    legacy_kwargs.pop(
                        "enable_interaction_cache",
                        advanced_cfg.runtime.enable_interaction_cache,
                    )
                ),
                retain_traversal_result=bool(
                    legacy_kwargs.pop(
                        "retain_traversal_result",
                        advanced_cfg.runtime.retain_traversal_result,
                    )
                ),
                retain_interactions=bool(
                    legacy_kwargs.pop(
                        "retain_interactions", advanced_cfg.runtime.retain_interactions
                    )
                ),
                prepare_stage_memory_split_enabled=legacy_kwargs.pop(
                    "prepare_stage_memory_split_enabled",
                    advanced_cfg.runtime.prepare_stage_memory_split_enabled,
                ),
                nearfield_schedule_item_cap=legacy_kwargs.pop(
                    "nearfield_schedule_item_cap",
                    advanced_cfg.runtime.nearfield_schedule_item_cap,
                ),
                upward_leaf_batch_size=legacy_kwargs.pop(
                    "upward_leaf_batch_size",
                    advanced_cfg.runtime.upward_leaf_batch_size,
                ),
            ),
            nearfield=NearFieldConfig(
                mode=runtime_overrides.nearfield_mode,
                edge_chunk_size=runtime_overrides.nearfield_edge_chunk_size,
                precompute_scatter_schedules=bool(
                    legacy_kwargs.pop(
                        "precompute_nearfield_scatter_schedules",
                        advanced_cfg.nearfield.precompute_scatter_schedules,
                    )
                ),
            ),
            dehnen_radius_scale=float(
                legacy_kwargs.pop(
                    "dehnen_radius_scale", advanced_cfg.dehnen_radius_scale
                )
            ),
            softening_floor=(
                None
                if advanced_cfg.softening_floor is None
                else float(advanced_cfg.softening_floor)
            ),
            fixed_order=runtime_overrides.fixed_order,
            fixed_max_leaf_size=runtime_overrides.fixed_max_leaf_size,
            mac_type=runtime_overrides.mac_type,
        )
        if legacy_used:
            warnings.warn(
                "Legacy expanse-style kwargs are deprecated in jaccpot.FastMultipoleMethod. "
                "Use preset/basis/advanced config objects instead.",
                DeprecationWarning,
                stacklevel=2,
            )
        if legacy_kwargs:
            unknown = ", ".join(sorted(str(k) for k in legacy_kwargs.keys()))
            raise TypeError(f"Unknown jaccpot.FastMultipoleMethod kwargs: {unknown}")
        self.preset = preset_norm
        self.basis = basis_resolution.public_name
        self.basis_impl = basis_resolution.basis_impl
        self.advanced = advanced_cfg

    # Overloads for the two shapes callers actually ask for by name. The return
    # is keyed on `return_potential` and on whether `max_acc_derivative_order` is
    # zero, so a caller writing `return_potential=True` can be handed
    # `Tuple[Array, Array]` instead of a four-member union it has to narrow.
    #
    # The third overload is the honest fallback and is not optional: when either
    # flag is a runtime value, no literal overload can be selected, and a
    # `Literal[0]` overload would then declare a derivative tuple for a call that
    # returns a bare `Array`. That is why the *internal* multi-flag producers were
    # left alone (audit E.4) -- every one of their call sites passes runtime
    # values. This surface is different: it is what downstream code calls, and
    # downstream calls with literals.
    @overload
    def compute_accelerations(
        self: "FastMultipoleMethod",
        positions: Float[Array, "n 3"],
        masses: Float[Array, "n"],
        *,
        target_indices: Optional[Int[Array, "t"]] = ...,
        bounds: Optional[Tuple[Float[Array, "3"], Float[Array, "3"]]] = ...,
        leaf_size: int = ...,
        max_order: int = ...,
        return_potential: Literal[False] = ...,
        theta: Optional[float] = ...,
        reuse_prepared_state: bool = ...,
        max_acc_derivative_order: Literal[0] = ...,
    ) -> Array: ...

    @overload
    def compute_accelerations(
        self: "FastMultipoleMethod",
        positions: Float[Array, "n 3"],
        masses: Float[Array, "n"],
        *,
        target_indices: Optional[Int[Array, "t"]] = ...,
        bounds: Optional[Tuple[Float[Array, "3"], Float[Array, "3"]]] = ...,
        leaf_size: int = ...,
        max_order: int = ...,
        return_potential: Literal[True],
        theta: Optional[float] = ...,
        reuse_prepared_state: bool = ...,
        max_acc_derivative_order: Literal[0] = ...,
    ) -> Tuple[Array, Array]: ...

    @overload
    def compute_accelerations(
        self: "FastMultipoleMethod",
        positions: Float[Array, "n 3"],
        masses: Float[Array, "n"],
        *,
        target_indices: Optional[Int[Array, "t"]] = ...,
        bounds: Optional[Tuple[Float[Array, "3"], Float[Array, "3"]]] = ...,
        leaf_size: int = ...,
        max_order: int = ...,
        return_potential: bool = ...,
        theta: Optional[float] = ...,
        reuse_prepared_state: bool = ...,
        max_acc_derivative_order: int = ...,
    ) -> Union[
        Array,
        Tuple[Array, Array],
        Tuple[Array, tuple[Array, ...]],
        Tuple[Array, Array, tuple[Array, ...]],
    ]: ...

    def compute_accelerations(
        self: "FastMultipoleMethod",
        positions: Float[Array, "n 3"],
        masses: Float[Array, "n"],
        *,
        target_indices: Optional[Int[Array, "t"]] = None,
        bounds: Optional[Tuple[Float[Array, "3"], Float[Array, "3"]]] = None,
        leaf_size: int = 16,
        max_order: int = 4,
        return_potential: bool = False,
        theta: Optional[float] = None,
        reuse_prepared_state: bool = False,
        max_acc_derivative_order: int = 0,
    ) -> Union[
        Array,
        Tuple[Array, Array],
        Tuple[Array, tuple[Array, ...]],
        Tuple[Array, Array, tuple[Array, ...]],
    ]:
        """Compute accelerations (and optional potentials) for particle data.

        When ``target_indices`` is provided, all particles remain source masses
        but outputs are returned only for the indexed target particles.

        Parameters
        ----------
        positions : Float[Array, 'n 3']
            Source and target particle positions ``[N, 3]``.
        masses : Float[Array, 'n']
            Particle masses ``[N]``, aligned with ``positions``. G=1 unless the
            solver was configured otherwise.
        target_indices : Optional[Int[Array, 't']]
            1-D indices selecting which targets to return. All particles remain
            sources.
        bounds : Optional[Tuple[Float[Array, '3'], Float[Array, '3']]]
            Explicit ``(lower, upper)`` domain bounds for tree construction.
            Defaults to the particle bounding box.
        leaf_size : int
            Target maximum particles per leaf.
        max_order : int
            Expansion order ``p`` for the upward and downward passes. Note this
            defaults to 4 here, while the underlying
            :class:`~jaccpot.runtime.fmm_evaluate.EvaluateMixin` method defaults
            to 2 -- the public default is the one that applies.
        return_potential : bool
            Also return the potential ``[N]``.
        theta : Optional[float]
            Per-call MAC opening-angle override. Tightening it lowers the
            far-field truncation error at the cost of more near-field work.
        reuse_prepared_state : bool
            Reuse the last prepared state when the array objects and preparation
            parameters are identical. An object-identity check, not a value
            comparison: mutating an array in place and passing it again reuses a
            stale tree.
        max_acc_derivative_order : int
            Request packed spatial derivatives of acceleration in addition to
            acceleration itself. ``0`` disables derivatives.
            ``1`` returns the acceleration Jacobian with shape ``(N, 3, 3)`` in
            packed-symmetric layout across the trailing axis. The tower
            differentiates the full acceleration, near field and far
            (``docs/derivatives_and_jerk.md``). Non-zero requires
            ``expansion_basis="solidfmm"``.

        Returns
        -------
        Union[Array, Tuple[Array, Array], Tuple[Array, tuple[Array, ...]], Tuple[Array, Array, tuple[Array, ...]]]
            Accelerations ``[N, 3]``, or ``[len(target_indices), 3]`` when
            ``target_indices`` is given. ``return_potential`` inserts the
            potentials next and ``max_acc_derivative_order > 0`` appends the
            packed derivative tuple last, giving ``a``, ``(a, pot)``,
            ``(a, derivs)`` or ``(a, pot, derivs)``.

        Notes
        -----
        The forward-only entry point: it builds a tree per call. Use
        :meth:`prepare_state` plus :meth:`evaluate_prepared_state` to amortise
        the build, and :meth:`differentiable_accelerations` for gradients -- this
        method falls back to an O(N^2) direct sum under an outer trace.

        Accuracy is set by ``max_order`` and ``theta`` together; neither alone
        determines it, and a convergence check must vary both.
        """
        return self._impl.compute_accelerations(
            positions,
            masses,
            target_indices=target_indices,
            bounds=bounds,
            leaf_size=leaf_size,
            max_order=max_order,
            return_potential=return_potential,
            theta=theta,
            reuse_prepared_state=reuse_prepared_state,
            jit_tree=self.advanced.runtime.jit_tree,
            jit_traversal=self.advanced.runtime.jit_traversal,
            max_acc_derivative_order=max_acc_derivative_order,
        )

    def prepare_state(
        self: "FastMultipoleMethod",
        positions: Float[Array, "n 3"],
        masses: Float[Array, "n"],
        *,
        bounds: Optional[Tuple[Float[Array, "3"], Float[Array, "3"]]] = None,
        leaf_size: int = 16,
        max_order: int = 4,
        theta: Optional[float] = None,
        cache_policy: str = "auto",
        force_scale_nodes: Optional[Array] = None,
        runtime_overrides_override: Optional[Any] = None,
        fused_device_mode: bool = False,
    ) -> Union[FMMPreparedState, LargeNPreparedState]:
        """Prepare and cache tree/interactions for repeated evaluations.

        The return type is the union because ``preset="large_n_gpu"`` prepares a
        ``LargeNPreparedState``, which is not an ``FMMPreparedState`` -- the two are
        unrelated classes. Everything else here already said so: the delegate this
        forwards to is annotated ``-> PreparedStateLike``, itself defined as this
        union, and ``compute_accelerations``/``compute_potential`` below already
        *accept* the union and document it. Only the producer's annotation disagreed,
        which is what made ``JACCPOT_RUNTIME_TYPECHECK=1`` reject the large-N path.

        ``force_scale_nodes`` overrides the per-node force scale used by the
        adaptive acceptance test for this call only, skipping the prepass and
        leaving the reuse cache untouched. Its length must match the node count of
        the tree this call builds.

        Parameters
        ----------
        positions : Float[Array, 'n 3']
            Source and target particle positions ``[N, 3]``.
        masses : Float[Array, 'n']
            Particle masses ``[N]``, aligned with ``positions``.
        bounds : Optional[Tuple[Float[Array, '3'], Float[Array, '3']]]
            Explicit ``(lower, upper)`` domain bounds for tree construction.
            Defaults to the particle bounding box.
        leaf_size : int
            Target maximum particles per leaf.
        max_order : int
            Expansion order ``p``.
        theta : Optional[float]
            Per-call MAC opening-angle override.
        cache_policy : str
            How aggressively the prepared state may be cached and reused.
        force_scale_nodes : Optional[Array]
            Per-node force-scale override for this call only; see above.
        runtime_overrides_override : Optional[Any]
            Replacement runtime overrides for this preparation. ``Any`` because
            the override type is a runtime internal.
        fused_device_mode : bool
            Build the fused device-resident layout used by the strict lanes.

        Returns
        -------
        Union[FMMPreparedState, LargeNPreparedState]
            The prepared state. Not traceable -- build it concretely, before any
            ``jax.grad``.
        """
        return self._impl.prepare_state(
            positions,
            masses,
            bounds=bounds,
            leaf_size=leaf_size,
            max_order=max_order,
            theta=theta,
            jit_tree=self.advanced.runtime.jit_tree,
            force_scale_nodes=force_scale_nodes,
            runtime_overrides_override=runtime_overrides_override,
            fused_device_mode=bool(fused_device_mode),
        )

    def compute_accelerations_and_jerk(
        self: "FastMultipoleMethod",
        positions: Float[Array, "n 3"],
        masses: Float[Array, "n"],
        velocities: Float[Array, "n 3"],
        *,
        target_indices: Optional[Int[Array, "t"]] = None,
        bounds: Optional[Tuple[Float[Array, "3"], Float[Array, "3"]]] = None,
        leaf_size: int = 16,
        max_order: int = 4,
        theta: Optional[float] = None,
        reuse_prepared_state: bool = False,
        jerk_mode: str = "fast_approx",
    ) -> tuple[Array, Array]:
        """Compute accelerations and jerk estimates for particle data.

        Parameters
        ----------
        positions : Float[Array, 'n 3']
            Particle positions ``[N, 3]``.
        masses : Float[Array, 'n']
            Particle masses ``[N]``.
        velocities : Float[Array, 'n 3']
            Particle velocities ``[N, 3]``. Used only for the jerk; the
            acceleration does not depend on them.
        target_indices : Optional[Int[Array, 't']]
            1-D indices selecting which targets to return; all particles remain
            sources.
        bounds : Optional[Tuple[Float[Array, '3'], Float[Array, '3']]]
            Explicit ``(lower, upper)`` domain bounds for tree construction.
        leaf_size : int
            Target maximum particles per leaf.
        max_order : int
            Expansion order ``p``.
        theta : Optional[float]
            Per-call MAC opening-angle override.
        reuse_prepared_state : bool
            Reuse the last prepared state when the array objects and preparation
            parameters are identical.
        jerk_mode : str
            ``"fast_approx"`` uses exact near-field jerk plus far-field
            convective jerk from the far-field acceleration Jacobian.
            ``"accurate"`` uses an analytic far-field source-motion term
            (`dM -> dL`) plus the convective and exact near-field terms.

        Returns
        -------
        tuple[Array, Array]
            ``(accelerations, jerk)``, each ``[N, 3]`` (or
            ``[len(target_indices), 3]``).

        Notes
        -----
        The two ``jerk_mode`` values are *not* equivalent: ``"fast_approx"``
        omits the far-field source-motion term that ``"accurate"`` includes, so
        they differ by a physical contribution rather than by round-off. Choose
        by accuracy requirement, not by speed alone.

        **The difference is small, and measured.** At N=512, leaf 16, ``p=4``,
        ``theta=0.6``, float32 the source-motion term contributes
        **3.826e-05 relative L2** on the jerk -- a correction, not a
        leading-order effect. The acceleration is unaffected (the same
        measurement bounds the two modes' acceleration drift below 1e-4, which is
        fp32 reassociation). Both figures come from
        :func:`bench.ci_benchmark_guard._validate_accurate_jerk_differs_from_fast`,
        which CI runs on every push; it asserts ``jerk_delta >= 1e-6``, ~40x below
        the measured value, so it is a tripwire for the term going *missing* and
        not an upper bound on the error.

        Note what is *not* measured: the two direct-sum accuracy tests
        (``tests/unit/core/test_time_derivatives.py``, ``5e-2`` for the default
        mode and ``2e-3`` for ``"accurate"``) both run at ``theta=1e-4``, where
        almost nothing is accepted as far-field. They therefore barely exercise the
        far-field term that distinguishes the modes, and the gap between those two
        tolerances should not be read as its size -- 3.826e-05 above is the figure
        to use.
        """
        return self._impl.compute_accelerations_and_jerk(
            positions,
            masses,
            velocities,
            target_indices=target_indices,
            bounds=bounds,
            leaf_size=leaf_size,
            max_order=max_order,
            theta=theta,
            reuse_prepared_state=reuse_prepared_state,
            jit_tree=self.advanced.runtime.jit_tree,
            jit_traversal=self.advanced.runtime.jit_traversal,
            jerk_mode=jerk_mode,
        )

    def compute_accelerations_with_time_derivatives(
        self: "FastMultipoleMethod",
        positions: Float[Array, "n 3"],
        masses: Float[Array, "n"],
        velocities: Float[Array, "n 3"],
        *,
        target_indices: Optional[Int[Array, "t"]] = None,
        bounds: Optional[Tuple[Float[Array, "3"], Float[Array, "3"]]] = None,
        leaf_size: int = 16,
        max_order: int = 4,
        theta: Optional[float] = None,
        reuse_prepared_state: bool = False,
        max_time_derivative_order: int = 1,
        mode: str = "accurate",
    ) -> tuple[Array, tuple[Array, ...]]:
        """Compute accelerations and time derivatives up to order K.

        The generalisation of :meth:`compute_accelerations_and_jerk`: order 1 is
        the jerk, and the ``mode`` values mean what ``jerk_mode`` means there,
        including that they are not numerically equivalent.

        Parameters
        ----------
        positions : Float[Array, 'n 3']
            Source and target particle positions ``[N, 3]``.
        masses : Float[Array, 'n']
            Particle masses ``[N]``, aligned with ``positions``.
        velocities : Float[Array, 'n 3']
            Particle velocities ``[N, 3]``. Used only for the time derivatives;
            the acceleration does not depend on them.
        target_indices : Optional[Int[Array, 't']]
            1-D indices selecting which targets to return; all particles remain
            sources.
        bounds : Optional[Tuple[Float[Array, '3'], Float[Array, '3']]]
            Explicit ``(lower, upper)`` domain bounds for tree construction.
        leaf_size : int
            Target maximum particles per leaf.
        max_order : int
            Expansion order ``p``.
        theta : Optional[float]
            Per-call MAC opening-angle override.
        reuse_prepared_state : bool
            Reuse the last prepared state when the array objects and preparation
            parameters are identical.
        max_time_derivative_order : int
            Highest time-derivative order ``K`` to return. ``1`` is the jerk.
        mode : str
            ``"accurate"`` (default) or ``"fast_approx"``; see
            :meth:`compute_accelerations_and_jerk`.

        Returns
        -------
        tuple[Array, tuple[Array, ...]]
            ``(accelerations, derivatives)``, where ``derivatives`` holds ``K``
            arrays of shape ``[N, 3]`` in increasing order.
        """
        return self._impl.compute_accelerations_with_time_derivatives(
            positions,
            masses,
            velocities,
            target_indices=target_indices,
            bounds=bounds,
            leaf_size=leaf_size,
            max_order=max_order,
            theta=theta,
            reuse_prepared_state=reuse_prepared_state,
            jit_tree=self.advanced.runtime.jit_tree,
            jit_traversal=self.advanced.runtime.jit_traversal,
            max_time_derivative_order=max_time_derivative_order,
            mode=mode,
        )

    def prepare_upward_sweep(
        self: "FastMultipoleMethod",
        tree: Any,
        positions_sorted: Float[Array, "n 3"],
        masses_sorted: Float[Array, "n"],
        *,
        max_order: int = 4,
    ) -> Any:
        """Build upward multipole data for a prebuilt tree.

        The P2M/M2M half of :meth:`prepare_state`, for callers holding a tree
        built elsewhere. The particle arrays must already be in that tree's sort
        order; this method does not permute them.

        Parameters
        ----------
        tree : Any
            A built tree artifact. ``Any`` so this module need not import the
            ``yggdrax`` tree types.
        positions_sorted : Float[Array, 'n 3']
            Particle positions ``[N, 3]`` in ``tree``'s sort order.
        masses_sorted : Float[Array, 'n']
            Particle masses ``[N]`` in the same order.
        max_order : int
            Expansion order ``p``.

        Returns
        -------
        Any
            The upward-sweep result, likewise left as ``Any``.
        """
        return self._impl.prepare_upward_sweep(
            tree,
            positions_sorted,
            masses_sorted,
            max_order=max_order,
        )

    # Overloads for the two shapes callers actually ask for by name. The return
    # is keyed on `return_potential` and on whether `max_acc_derivative_order` is
    # zero, so a caller writing `return_potential=True` can be handed
    # `Tuple[Array, Array]` instead of a four-member union it has to narrow.
    #
    # The third overload is the honest fallback and is not optional: when either
    # flag is a runtime value, no literal overload can be selected, and a
    # `Literal[0]` overload would then declare a derivative tuple for a call that
    # returns a bare `Array`. That is why the *internal* multi-flag producers were
    # left alone (audit E.4) -- every one of their call sites passes runtime
    # values. This surface is different: it is what downstream code calls, and
    # downstream calls with literals.
    @overload
    def evaluate_prepared_state(
        self: "FastMultipoleMethod",
        state: Union[FMMPreparedState, LargeNPreparedState],
        *,
        target_indices: Optional[Int[Array, "t"]] = ...,
        return_potential: Literal[False] = ...,
        jit_traversal: Optional[bool] = ...,
        max_acc_derivative_order: Literal[0] = ...,
    ) -> Array: ...

    @overload
    def evaluate_prepared_state(
        self: "FastMultipoleMethod",
        state: Union[FMMPreparedState, LargeNPreparedState],
        *,
        target_indices: Optional[Int[Array, "t"]] = ...,
        return_potential: Literal[True],
        jit_traversal: Optional[bool] = ...,
        max_acc_derivative_order: Literal[0] = ...,
    ) -> Tuple[Array, Array]: ...

    @overload
    def evaluate_prepared_state(
        self: "FastMultipoleMethod",
        state: Union[FMMPreparedState, LargeNPreparedState],
        *,
        target_indices: Optional[Int[Array, "t"]] = ...,
        return_potential: bool = ...,
        jit_traversal: Optional[bool] = ...,
        max_acc_derivative_order: int = ...,
    ) -> Union[
        Array,
        Tuple[Array, Array],
        Tuple[Array, tuple[Array, ...]],
        Tuple[Array, Array, tuple[Array, ...]],
    ]: ...

    def evaluate_prepared_state(
        self: "FastMultipoleMethod",
        # The union, for the same reason as `prepare_state` above: the delegate takes
        # `PreparedStateLike`, `differentiable_accelerations` just below already takes
        # the union, and `test_large_n_compiled_eval_uses_specialized_nearfield`
        # demonstrates at runtime that this method handles a `LargeNPreparedState`
        # correctly. Only the annotation said otherwise.
        state: Union[FMMPreparedState, LargeNPreparedState],
        *,
        target_indices: Optional[Int[Array, "t"]] = None,
        return_potential: bool = False,
        jit_traversal: Optional[bool] = None,
        max_acc_derivative_order: int = 0,
    ) -> Union[
        Array,
        Tuple[Array, Array],
        Tuple[Array, tuple[Array, ...]],
        Tuple[Array, Array, tuple[Array, ...]],
    ]:
        """Evaluate a previously prepared state for all particles or a subset.

        Evaluates the expansions ``state`` already carries. It takes no live
        positions or masses, so it must not be differentiated -- see
        :meth:`differentiable_accelerations` for that.

        Parameters
        ----------
        state : Union[FMMPreparedState, LargeNPreparedState]
            Tree and interaction lists from :meth:`prepare_state`.
        target_indices : Optional[Int[Array, 't']]
            1-D indices selecting which targets to return; all particles remain
            sources.
        return_potential : bool
            Also return the potential ``[N]``.
        jit_traversal : Optional[bool]
            Per-call override; ``None`` takes the solver's configured value,
            itself defaulting to ``True``.
        max_acc_derivative_order : int
            Packed spatial derivatives of acceleration (near field and far) to
            return alongside it; ``0`` disables them. Non-zero requires the
            solidfmm basis.

        Returns
        -------
        Union[Array, Tuple[Array, Array], Tuple[Array, tuple[Array, ...]], Tuple[Array, Array, tuple[Array, ...]]]
            Accelerations, with potentials inserted next when
            ``return_potential`` and the packed derivative tuple appended last
            when ``max_acc_derivative_order > 0`` -- the same four shapes
            :meth:`compute_accelerations` returns.
        """
        jit_traversal = (
            (
                True
                if self.advanced.runtime.jit_traversal is None
                else bool(self.advanced.runtime.jit_traversal)
            )
            if jit_traversal is None
            else bool(jit_traversal)
        )
        return self._impl.evaluate_prepared_state(
            state,
            target_indices=target_indices,
            return_potential=return_potential,
            jit_traversal=jit_traversal,
            max_acc_derivative_order=max_acc_derivative_order,
        )

    def differentiable_accelerations(
        self: "FastMultipoleMethod",
        state: Union[FMMPreparedState, LargeNPreparedState],
        positions: Float[Array, "n 3"],
        masses: Float[Array, "n"],
        *,
        target_indices: Optional[Int[Array, "t"]] = None,
        jit_traversal: bool = False,
        grad_plan: Optional[Any] = None,
        grad_config: Optional[GradConfig] = None,
        force_params: Optional[ForceParams] = None,
    ) -> Array:
        """Exact fixed-topology gradients of the FMM force w.r.t. positions/masses.

        Differentiable single-GPU FMM acceleration: the tree topology carried by
        ``state`` is held constant while the numeric pipeline is re-evaluated on
        the live ``positions``/``masses``, so ``jax.grad``/``jax.vjp`` over this
        call yield exact gradients at fixed topology. Build ``state`` once with
        :meth:`prepare_state` (tree construction is not traceable), then
        differentiate this method::

            state = fmm.prepare_state(pos0, mass0, max_order=4, leaf_size=64)
            g = jax.grad(lambda p, m:
                (fmm.differentiable_accelerations(state, p, m) ** 2).sum()
            )(pos, mass)

        Works on a radix ``FMMPreparedState`` (solidfmm basis) and on a
        ``LargeNPreparedState`` from ``preset="large_n_gpu"``, which additionally
        needs ``retain_far_pairs_for_grad=True``. See ``docs/differentiable_fmm.md``.

        Parameters
        ----------
        state : Union[FMMPreparedState, LargeNPreparedState]
            Frozen topology from :meth:`prepare_state`, captured as a constant.
        positions : Float[Array, 'n 3']
            Differentiated positions ``[N, 3]``, in the original (unsorted)
            particle order -- the method applies ``state``'s permutation itself.
        masses : Float[Array, 'n']
            Differentiated masses ``[N]``, in the same original order.
        target_indices : Optional[Int[Array, 't']]
            Optional subset of targets to return; all particles remain sources.
            Not supported on the large-N path.
        jit_traversal : bool
            Kept ``False`` on the gradient path.
        grad_plan : Optional[Any]
            A ``LargeNGradPlan``; annotated ``Any`` here only to keep the
            public module from importing the large-N internals. Large-N only.
            Build once with
            :func:`~jaccpot.runtime._large_n_grad.prepare_large_n_grad_plan` and
            pass it here to hoist validation and pair-list setup out of an
            optimisation loop.
        grad_config : Optional[GradConfig]
            Gradient-path execution options -- chiefly ``nearfield_lane``, which
            defaults to ``"auto"`` and selects the leaf-major fast lane at
            N >= 100000 because the bucketed reverse OOMs at galaxy scale. Each
            field falls back to its ``JACCPOT_*`` environment variable when left
            ``None``, so existing env-configured scripts are unaffected.
        force_params : Optional[ForceParams]
            Large-N only: ``G`` and the softening squared
            (:class:`~jaccpot.ForceParams`). Arrays are differentiable, so
            ``jax.grad`` reaches ``G`` and ``eps2`` at the frozen topology;
            ``None`` is the solver's own. Refused under
            ``mac_type='dehnen_error'``.

        Returns
        -------
        Array
            ``(N, 3)`` accelerations in the original input order.
        """
        return self._impl.differentiable_accelerations(
            state,
            positions,
            masses,
            target_indices=target_indices,
            jit_traversal=jit_traversal,
            grad_plan=grad_plan,
            grad_config=grad_config,
            force_params=force_params,
        )

    def differentiable_step_fn(
        self: "FastMultipoleMethod",
        state: Union[FMMPreparedState, LargeNPreparedState],
        *,
        target_indices: Optional[Int[Array, "t"]] = None,
        grad_config: Optional[GradConfig] = None,
        jit_traversal: bool = False,
        compile_now: Optional[Tuple[Array, Array]] = None,
    ) -> Callable[[Array, Array], Array]:
        """Return a compiled ``f(positions, masses) -> accelerations``.

        The step seam for a training or inference loop: :meth:`prepare_state`
        once, this once, then the returned function per step. The compile is paid
        once instead of a re-trace per call, and the result is differentiable, so
        ``jax.grad`` over it is compiled too::

            state = fmm.prepare_state(pos0, mass0, max_order=4, leaf_size=64)
            step = fmm.differentiable_step_fn(state, compile_now=(pos0, mass0))
            for _ in range(steps):
                g = jax.grad(lambda p: (step(p, mass) ** 2).sum())(pos)

        Measured on an idle A100 at N=4096, leaf 64, p=4, real basis:
        ``preset="accurate"`` goes from 6.681 s eager to 0.0110 s compiled, a
        factor of 607 after an 18.9 s one-time compile. On ``preset="large_n_gpu"``
        it is the other way round (2.843 s eager, 4.036 s compiled), because that
        path's fast-lane kernels are already compiled individually -- measure
        before adopting it there.

        Raises ``TypeError`` immediately if ``state`` holds tracers, rather than
        letting the failure surface deep inside the trace as a leaked-tracer
        error naming an internal cache.

        Parameters
        ----------
        state : Union[FMMPreparedState, LargeNPreparedState]
            Frozen topology from :meth:`prepare_state`, captured as a constant.
            Must hold concrete arrays, not tracers.
        target_indices : Optional[Int[Array, 't']]
            Optional subset of targets to return; all particles remain sources.
        grad_config : Optional[GradConfig]
            Gradient-path execution options; see
            :meth:`differentiable_accelerations`.
        jit_traversal : bool
            Kept ``False`` on the gradient path.
        compile_now : Optional[Tuple[Array, Array]]
            Representative ``(positions, masses)`` to compile against eagerly, so
            the one-time cost is paid here rather than on the first step.

        Returns
        -------
        Callable[[Array, Array], Array]
            ``f(positions, masses) -> accelerations``, differentiable and
            compiled.
        """

        return self._impl.differentiable_step_fn(
            state,
            target_indices=target_indices,
            grad_config=grad_config,
            jit_traversal=jit_traversal,
            compile_now=compile_now,
        )

    def evaluate_prepared_state_with_jerk(
        self: "FastMultipoleMethod",
        state: Union[FMMPreparedState, LargeNPreparedState],
        velocities: Float[Array, "n 3"],
        *,
        target_indices: Optional[Int[Array, "t"]] = None,
        jerk_mode: str = "fast_approx",
    ) -> tuple[Array, Array]:
        """Evaluate accelerations and jerk for a prepared state.

        Parameters
        ----------
        state : Union[FMMPreparedState, LargeNPreparedState]
            Tree and interaction lists from :meth:`prepare_state`. Reused as-is;
            the topology is not rebuilt, so this is only valid while the
            positions it was built from remain appropriate. A
            ``LargeNPreparedState`` (``preset="large_n_gpu"`` on a GPU) raises
            ``NotImplementedError``: that lane evaluates accelerations only.
        velocities : Float[Array, 'n 3']
            Particle velocities ``[N, 3]`` in the original (unsorted) particle
            order.
        target_indices : Optional[Int[Array, 't']]
            1-D indices selecting which targets to return; all particles remain
            sources.
        jerk_mode : str
            ``"fast_approx"`` or ``"accurate"``; see
            :meth:`compute_accelerations_and_jerk`, including the note that the
            two are not numerically equivalent.

        Returns
        -------
        tuple[Array, Array]
            ``(accelerations, jerk)``, each ``[N, 3]`` (or
            ``[len(target_indices), 3]``).

        Notes
        -----
        Unlike :meth:`compute_accelerations_and_jerk` this evaluates the
        *prebaked* expansions carried by ``state``. It takes no live positions or
        masses, so it must not be differentiated -- see
        :meth:`differentiable_accelerations` for that.
        """
        jit_traversal = (
            True
            if self.advanced.runtime.jit_traversal is None
            else bool(self.advanced.runtime.jit_traversal)
        )
        return self._impl.evaluate_prepared_state_with_jerk(
            state,
            velocities,
            target_indices=target_indices,
            jit_traversal=jit_traversal,
            jerk_mode=jerk_mode,
        )

    def evaluate_prepared_state_with_time_derivatives(
        self: "FastMultipoleMethod",
        state: Union[FMMPreparedState, LargeNPreparedState],
        velocities: Float[Array, "n 3"],
        *,
        target_indices: Optional[Int[Array, "t"]] = None,
        max_time_derivative_order: int = 1,
        mode: str = "accurate",
    ) -> tuple[Array, tuple[Array, ...]]:
        """Evaluate accelerations and time derivatives for a prepared state.

        The prepared-state counterpart of
        :meth:`compute_accelerations_with_time_derivatives`, standing to it as
        :meth:`evaluate_prepared_state_with_jerk` stands to
        :meth:`compute_accelerations_and_jerk` -- and carrying the same caveat:
        it evaluates prebaked expansions and must not be differentiated.

        Parameters
        ----------
        state : Union[FMMPreparedState, LargeNPreparedState]
            Tree and interaction lists from :meth:`prepare_state`. A
            ``LargeNPreparedState`` (``preset="large_n_gpu"`` on a GPU) raises
            ``NotImplementedError``: that lane evaluates accelerations only.
        velocities : Float[Array, 'n 3']
            Particle velocities ``[N, 3]`` in the original (unsorted) particle
            order.
        target_indices : Optional[Int[Array, 't']]
            1-D indices selecting which targets to return; all particles remain
            sources.
        max_time_derivative_order : int
            Highest time-derivative order ``K`` to return. ``1`` is the jerk.
        mode : str
            ``"accurate"`` (default) or ``"fast_approx"``; see
            :meth:`compute_accelerations_and_jerk`.

        Returns
        -------
        tuple[Array, tuple[Array, ...]]
            ``(accelerations, derivatives)``, where ``derivatives`` holds ``K``
            arrays of shape ``[N, 3]`` in increasing order.
        """
        jit_traversal = (
            True
            if self.advanced.runtime.jit_traversal is None
            else bool(self.advanced.runtime.jit_traversal)
        )
        return self._impl.evaluate_prepared_state_with_time_derivatives(
            state,
            velocities,
            target_indices=target_indices,
            jit_traversal=jit_traversal,
            max_time_derivative_order=max_time_derivative_order,
            mode=mode,
        )

    def refresh_prepared_state(
        self: "FastMultipoleMethod",
        prepared_state: FMMPreparedState,
        positions: Float[Array, "n 3"],
        masses: Float[Array, "n"],
        *,
        bounds: Optional[Tuple[Float[Array, "3"], Float[Array, "3"]]] = None,
        leaf_size: Optional[int] = None,
        max_order: Optional[int] = None,
        theta: Optional[float] = None,
        fused_device_mode: bool = False,
    ) -> FMMPreparedState:
        """Refresh prepared state under fixed-profile large-N runtime constraints.

        Rebinds an existing state to new particle data without paying a full
        :meth:`prepare_state`. This is the refresh cadence the strict runners
        drive. (Its two renamed faces, ``update_multipoles_only`` and
        ``rebuild_topology_in_place``, went in the 2026-10 cleanup, X4.)

        Supported only on the large-N production profile
        (``preset="large_n_gpu"``, radix tree, solidfmm basis) and only for a
        ``LargeNPreparedState``; anything else raises from the engine.

        Parameters
        ----------
        prepared_state : FMMPreparedState
            State to refresh.
        positions : Float[Array, 'n 3']
            New particle positions ``[N, 3]``.
        masses : Float[Array, 'n']
            New particle masses ``[N]``.
        bounds : Optional[Tuple[Float[Array, '3'], Float[Array, '3']]]
            Explicit ``(lower, upper)`` domain bounds.
        leaf_size : Optional[int]
            Leaf target; ``None`` keeps the state's own.
        max_order : Optional[int]
            Expansion order; ``None`` keeps the state's own.
        theta : Optional[float]
            Opening angle; ``None`` keeps the state's own.
        fused_device_mode : bool
            Refresh into the fused device-resident layout.

        Returns
        -------
        FMMPreparedState
            The refreshed state. A new object -- nothing is mutated in place.
        """
        return self._impl.refresh_prepared_state(
            prepared_state,
            positions,
            masses,
            bounds=bounds,
            leaf_size=leaf_size,
            max_order=max_order,
            theta=theta,
            fused_device_mode=bool(fused_device_mode),
        )

    def strict_prepare_refresh_and_evaluate(
        self: "FastMultipoleMethod",
        prepared_state: Optional[FMMPreparedState],
        positions: Float[Array, "n 3"],
        masses: Float[Array, "n"],
        *,
        bounds: Optional[Tuple[Float[Array, "3"], Float[Array, "3"]]] = None,
        leaf_size: int = 16,
        max_order: int = 4,
        theta: Optional[float] = None,
        jit_traversal: Optional[bool] = True,
    ) -> tuple[FMMPreparedState, Array]:
        """Strict static-radix helper: prepare/refresh and evaluate in one call.

        Prepares when ``prepared_state`` is ``None`` and refreshes otherwise, then
        evaluates -- so a loop can call this unconditionally and let the first
        iteration build. Returning the state alongside the accelerations is what
        makes that possible. Large-N production profile only.

        Parameters
        ----------
        prepared_state : Optional[FMMPreparedState]
            State to refresh, or ``None`` to prepare one.
        positions : Float[Array, 'n 3']
            Particle positions ``[N, 3]``.
        masses : Float[Array, 'n']
            Particle masses ``[N]``.
        bounds : Optional[Tuple[Float[Array, '3'], Float[Array, '3']]]
            Explicit ``(lower, upper)`` domain bounds.
        leaf_size : int
            Target maximum particles per leaf.
        max_order : int
            Expansion order ``p``. Defaults to 4 here against 2 in the engine;
            the public default is the one that applies.
        theta : Optional[float]
            Per-call MAC opening-angle override.
        jit_traversal : Optional[bool]
            Per-call override of jitted traversal.

        Returns
        -------
        tuple[FMMPreparedState, Array]
            ``(prepared_state, accelerations)``. Feed the state back in on the
            next call.
        """
        return self._impl.strict_prepare_refresh_and_evaluate(
            prepared_state,
            positions,
            masses,
            bounds=bounds,
            leaf_size=int(leaf_size),
            max_order=int(max_order),
            theta=theta,
            jit_traversal=jit_traversal,
        )

    def strict_run_v2(
        self: "FastMultipoleMethod",
        *,
        state: Float[Array, "n r 3"],
        masses: Float[Array, "n"],
        dt: Union[float, Array],
        num_steps: int,
        refresh_every: int,
        leaf_size: int,
        max_order: int,
        theta: Optional[float] = None,
        prepared_state: Optional[
            Union[FMMPreparedState, LargeNPreparedState, StrictParticleCarry]
        ] = None,
        initial_self_acceleration: Optional[Float[Array, "n 3"]] = None,
        jit_traversal: Optional[bool] = True,
        add_external: bool = False,
        external_acceleration_fn: Optional[Callable[[Array], Array]] = None,
        rematerialize_between_refresh: bool = True,
        return_history: bool = False,
        return_prepared_state: bool = True,
        step_callback: Optional[Callable[[Array, Array], None]] = None,
        step_callback_stride: int = 1,
        donate_prepared_state: bool = False,
        carry: Optional[str] = None,
        donate_state: bool = False,
        force_params: Optional[ForceParams] = None,
        external_params: Any = None,
        carry_total_acceleration: bool = False,
        scheme: Any = None,
        live_rows: Optional[int] = None,
        drift_order: Literal["summed", "legacy"] = "summed",
        external_time: Any = None,
        external_potential_fn: Optional[Callable[..., Array]] = None,
    ) -> tuple[Array, Optional[Any], Optional[Array]]:
        """Strict V2 segmented runner with raw tensor API.

        ``step_callback``/``step_callback_stride`` add an optional fire-and-forget
        streaming hook inside the device-resident scan (see the impl docstring):
        ``step_callback(step_index, state)`` every ``step_callback_stride`` steps,
        for minimal-sync rendering via ``jax.debug.callback``.

        Endpoint-correct velocity Verlet, run device-resident. The integrator is
        fixed and the state is a raw array, which is what lets the whole loop
        live inside one scan.
        Large-N production profile only, and ``refresh_every`` must be 1 --
        endpoint correctness needs the self-gravity refreshed every step.

        Parameters
        ----------
        state : Float[Array, 'n r 3']
            Packed integrator state ``[N, 2, 3]``: positions and velocities
            stacked on axis 1. A ``scheme`` may carry more rows after them
            (:class:`jaccpot.position_precision.CompensatedKDK`: ``[N, 3, 3]`` /
            ``[N, 4, 3]``); rows 0 and 1 stay the positions and velocities.
        masses : Float[Array, 'n']
            Particle masses ``[N]``.
        dt : Union[float, Array]
            Timestep. A Python (or NumPy) number is a compile-time literal, the
            default; a JAX array is TRACED -- an argument of the compiled scan, so
            one compile serves every value.
        num_steps : int
            Total steps. Must be positive.
        refresh_every : int
            Must be 1; see above.
        leaf_size : int
            Target maximum particles per leaf.
        max_order : int
            Expansion order ``p``.
        theta : Optional[float]
            Per-call MAC opening-angle override.
        prepared_state : Optional[Union[FMMPreparedState, LargeNPreparedState, StrictParticleCarry]]
            Existing state to refresh, or ``None`` to prepare; with
            ``carry="particles"`` the handle the previous call returned.
        initial_self_acceleration : Optional[Float[Array, 'n 3']]
            Self-gravity at step 0 ``[N, 3]``, if already known. ``None``
            evaluates it, costing one extra evaluation.
        jit_traversal : Optional[bool]
            Per-call override of jitted traversal.
        add_external : bool
            Add ``external_acceleration_fn`` to the self-gravity each step.
        external_acceleration_fn : Optional[Callable[[Array], Array]]
            ``state -> accelerations``: called with the packed state ``[N, 2, 3]``
            (positions ``state[:, 0]``), not with the positions alone, and returns
            ``[N, 3]``. Traced into the scan, so it must be jittable. It should
            depend on the positions only: at a step's endpoint the velocity half
            still holds the step's starting velocities. The rows come in the
            caller's order, except with ``carry="particles"`` under
            ``JACCPOT_STRICT_CARRY_ORDER=tree``, which passes them in tree order.
        rematerialize_between_refresh : bool
            Rebuild device arrays at refresh boundaries.
        return_history : bool
            Return every step's state rather than only the last.
        return_prepared_state : bool
            Return the prepared state, so the next call can reuse it. On the
            static-radix lane it carries no far-pair list (the one the call
            started from is the start positions'), so to differentiate at the
            returned positions call ``prepare_state`` there first.
        step_callback : Optional[Callable[[Array, Array], None]]
            Fire-and-forget streaming hook; see above.
        step_callback_stride : int
            Steps between ``step_callback`` invocations.
        donate_prepared_state : bool
            Let the compiled scan write the returned state into
            ``prepared_state``'s buffers instead of a second copy. The passed state
            is CONSUMED: pass the returned state to the next call, never the same
            one twice. A state this call prepares itself is always donated.
        carry : Optional[str]
            ``"state"`` or ``"particles"`` (``None``: ``JACCPOT_STRICT_CARRY``,
            default ``"state"``). ``"particles"`` carries only positions,
            velocities and forces through the fused scan and returns a
            :class:`~jaccpot.runtime.strict_carry.StrictParticleCarry` handle for
            the next call instead of a prepared state (see the impl docstring).
        donate_state : bool
            ``carry="particles"`` only, off by default: hand ``state``'s buffer to
            the scan, which writes the returned state into it (24 B per particle
            fewer at the scan's peak). The passed ``state`` is CONSUMED (a host copy
            is kept for a capacity retry). Leave it off to keep the input state.
        force_params : Optional[ForceParams]
            ``ForceParams(G, eps2)`` (the softening squared) for the self-gravity;
            ``None`` takes the solver's. Floats are compile-time literals, arrays
            are traced (one compile for every value). The walk is built for the
            solver's softening: with a compact softening kernel a larger ``eps2``
            is refused, and ``mac_type='dehnen_error'`` takes the solver's own
            only (see the impl docstring).
        external_params : Any
            Parameters of the external field (a pytree). Given, the field is called
            as ``external_acceleration_fn(state, external_params)`` (with
            ``external_time``, ``(state, external_params, t)``), its arrays
            traced like ``dt``; ``None`` keeps the one-argument form.
        carry_total_acceleration : bool
            ``carry="particles"`` only, off by default: the returned handle also
            carries the scan's total acceleration (self-gravity plus the external
            field) at the returned state, and the next call with the same field and
            parameters starts from it -- and consumes it -- instead of evaluating
            the field again outside the scan. Chained calls are then one call of
            all their steps, bit for bit (see the impl docstring). The production
            runner passes it.
        scheme : Any
            ``carry="particles"`` only. ``None`` (the default): the built-in
            velocity Verlet. A :class:`jaccpot.scheme.SplitStepScheme` (nornax's
            ``LeapfrogKDK``) does the step's drift and kick around its one force
            evaluation; the force, verdict, retry and handle stay the lane's.
        live_rows : Optional[int]
            ``carry="particles"`` only. ``None`` (the default): every row is a tree
            row. ``n_b``: the escaper split (:mod:`jaccpot.escapers`; what
            ``ProductionRunner(escapers=...)`` passes) -- the first ``n_b`` rows are
            the tree, the rest escapers on the tree rows' monopole (see the impl
            docstring).
        drift_order : Literal["summed", "legacy"]
            The built-in drift's evaluation order (multi-node plan A3):
            ``"summed"`` (the default) is ``x + dt (v + 0.5 dt a)``, one rounding
            of ``x`` per step; ``"legacy"`` is ``x + v dt + 0.5 a dt**2`` left to
            right, the bitwise path to runs before A3. Not with a ``scheme`` (its
            ``open_step`` is the drift).
        external_time : Any
            A time-dependent field (:mod:`jaccpot.runtime.external_time`): ``t0``
            (the start state's time) or ``(t_anchor, k0)``. Given, the field is
            called as ``external_acceleration_fn(state, external_params, t)`` at
            ``t = t_anchor + (k0 + k) dt`` for its ``k``-th evaluation of the call
            (an integer step index: segments chain to one call, bit for bit).
            ``None`` (the default): the one- or two-argument form, every program
            as without it.
        external_potential_fn : Optional[Callable[..., Array]]
            ``carry="particles"`` with ``external_time`` only: the field's
            potential ``(state, external_params, t) -> [N]``; the scan then
            accumulates the field's work ``int sum m dPhi/dt dt`` onto the
            returned handle (``StrictParticleCarry.external_work``).

        Returns
        -------
        tuple[Array, Optional[Any], Optional[Array]]
            ``(final_state, prepared_state, history)``. The second is ``None``
            unless ``return_prepared_state``, the third ``None`` unless
            ``return_history``.
        """
        return self._impl.strict_run_v2(
            state=state,
            masses=masses,
            # a number stays a literal (as it always was); an array is traced
            dt=float(dt) if _is_static(dt) else dt,
            num_steps=int(num_steps),
            refresh_every=int(refresh_every),
            leaf_size=int(leaf_size),
            max_order=int(max_order),
            theta=theta,
            prepared_state=prepared_state,
            initial_self_acceleration=initial_self_acceleration,
            jit_traversal=jit_traversal,
            add_external=bool(add_external),
            external_acceleration_fn=external_acceleration_fn,
            rematerialize_between_refresh=bool(rematerialize_between_refresh),
            return_history=bool(return_history),
            return_prepared_state=bool(return_prepared_state),
            step_callback=step_callback,
            step_callback_stride=int(step_callback_stride),
            donate_prepared_state=bool(donate_prepared_state),
            carry=carry,
            donate_state=bool(donate_state),
            force_params=force_params,
            external_params=external_params,
            carry_total_acceleration=bool(carry_total_acceleration),
            scheme=scheme,
            live_rows=None if live_rows is None else int(live_rows),
            drift_order=str(drift_order),
            external_time=external_time,
            external_potential_fn=external_potential_fn,
        )

    def strict_fused_prepared_eval_fn(
        self: "FastMultipoleMethod",
        *,
        positions: Float[Array, "n 3"],
        masses: Float[Array, "n"],
        leaf_size: int,
        max_order: int,
        theta: Optional[float] = None,
        bounds: Optional[Tuple[Float[Array, "3"], Float[Array, "3"]]] = None,
        donate_prepared: bool = False,
        force_params: Optional[ForceParams] = None,
    ) -> tuple[
        Union[FMMPreparedState, LargeNPreparedState],
        Callable[[Union[FMMPreparedState, LargeNPreparedState]], Array],
    ]:
        """Fused-lane eval-only closure for apples-to-apples eval benchmarking.

        The prepared state is built with the fused device-mode layout, and
        ``eval_fn`` runs the fused self-force evaluation with no refresh and no
        velocity-Verlet update -- which is the point: it isolates evaluation cost
        from the refresh and integration that :meth:`strict_run_v2` bundles with
        it. A benchmarking seam, not a simulation entry point.

        Parameters
        ----------
        positions : Float[Array, 'n 3']
            Particle positions ``[N, 3]``.
        masses : Float[Array, 'n']
            Particle masses ``[N]``.
        leaf_size : int
            Target maximum particles per leaf.
        max_order : int
            Expansion order ``p``.
        theta : Optional[float]
            Per-call MAC opening-angle override.
        bounds : Optional[Tuple[Float[Array, '3'], Float[Array, '3']]]
            Morton box for the tree; ``None`` infers it from ``positions``. A mesh
            device passes the global box its traced force builds in.
        donate_prepared : bool
            ``eval_fn`` consumes its state (one call per state) and may reuse its
            buffers for temporaries. Off by default, for repeated timing calls.
        force_params : Optional[ForceParams]
            As in :meth:`strict_run_v2`; traced arrays are arguments of
            ``eval_fn``'s program, bound to the values given.

        Returns
        -------
        tuple[Union[FMMPreparedState, LargeNPreparedState], Callable[[Union[FMMPreparedState, LargeNPreparedState]], Array]]
            ``(prepared_state, eval_fn)``. Call ``eval_fn(prepared_state)``
            repeatedly to time evaluation alone. The state is the engine's
            ``PreparedStateLike`` -- a ``LargeNPreparedState`` on the fused
            large-N lane, which the ``FMMPreparedState``-only annotation this
            had turned into a runtime type-check failure (A100, 2026-10-15).
        """
        return self._impl.strict_fused_prepared_eval_fn(
            positions=positions,
            masses=masses,
            leaf_size=int(leaf_size),
            max_order=int(max_order),
            theta=theta,
            bounds=bounds,
            donate_prepared=bool(donate_prepared),
            force_params=force_params,
        )

    def get_runtime_diagnostics(self: "FastMultipoleMethod") -> dict[str, Any]:
        """Return runtime diagnostics for compile/profile reuse benchmarking.

        Returns
        -------
        dict[str, Any]
            Counters the engine has accumulated -- compile counts, profile-key
            hits and misses, per-entry-point call tallies. A snapshot for
            benchmarking and tests, not a stable schema.
        """
        return self._impl.get_runtime_diagnostics()

    def clear_prepared_state_cache(self: "FastMultipoleMethod") -> None:
        """Clear cached prepared states in the runtime backend."""
        self._impl.clear_prepared_state_cache()

    def clear_runtime_caches(
        self: "FastMultipoleMethod", *, clear_jax_compilation: bool = False
    ) -> None:
        """Clear solver/runtime caches; optionally clear JAX compilation caches.

        Parameters
        ----------
        clear_jax_compilation : bool
            Also call ``jax.clear_caches()``. Off by default because it discards
            compilation work belonging to the whole process, not just this
            solver, and does not shrink XLA's allocation arena.
        """
        self._impl.clear_runtime_caches(
            clear_jax_compilation=bool(clear_jax_compilation)
        )

    @property
    def recent_topology_reused(self: "FastMultipoleMethod") -> bool:
        """Whether the latest prepare/evaluate path reused cached topology."""

        return bool(getattr(self._impl, "_recent_topology_reused", False))

    @property
    def mac_type(self: "FastMultipoleMethod") -> str:
        """Active multipole-acceptance criterion policy."""
        return str(self._impl.mac_type)

    @property
    def nearfield_mode(self: "FastMultipoleMethod") -> str:
        """Resolved near-field interaction mode."""
        return str(self._impl.nearfield_mode)

    @property
    def nearfield_edge_chunk_size(self: "FastMultipoleMethod") -> int:
        """Chunk size used by bucketed near-field edge processing."""
        return int(self._impl.nearfield_edge_chunk_size)


__all__ = [
    "FastMultipoleMethod",
]
