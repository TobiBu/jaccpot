"""Guard the stable public API surface of :mod:`jaccpot`.

This test freezes the contract that downstream consumers (e.g. ODISSEO's
``jaccpot_coupling.py`` and yggdrax) depend on: the top-level ``__all__``, the
kind of each exported symbol, the :class:`FMMPreset` members, and the
user-facing :class:`FastMultipoleMethod` facade (its keyword-only constructor
surface + public method set).

It exists to make the ``_fmm_impl`` refactor observable: if an internal change
leaks into the public surface, this test goes red. Intentional public-API
changes (e.g. dropping ``legacy_kwargs`` in the constructor-redesign phase) are
made by updating the frozen sets below in the *same* change, which forces a
conscious review of the contract.
"""

from __future__ import annotations

import enum
import inspect

import jaccpot

# The frozen top-level export set. Changing this set is a public-API change.
EXPECTED_ALL = {
    "BlockStepFMM",
    "DistributedBlockStepFMM",
    "FMMAdvancedConfig",
    "FMMPreset",
    "FarFieldConfig",
    "ForceParams",
    "GradConfig",
    "FastMultipoleMethod",
    "FusedForceProvider",
    "GalaxySettings",
    "MemoryObjective",
    "NearFieldConfig",
    "OdisseoFMMCoupler",
    "ProductionRunner",
    "RealSHBasis",
    "RolloutResult",
    "RuntimePolicyConfig",
    "SegmentConfig",
    "TraversalOverrides",
    "TreeConfig",
    "differentiable_rollout",
    "direct_sum_gravitational_acceleration",
    "softening_from_species",
}

# Frozen preset members (name -> value). ODISSEO selects presets by these.
# GALAXY (S3): the fused lane's production configuration, jaccpot.production.
EXPECTED_PRESETS = {
    "FAST": "fast",
    "BALANCED": "balanced",
    "ACCURATE": "accurate",
    "LARGE_N_GPU": "large_n_gpu",
    "GALAXY": "galaxy",
}

# Frozen keyword-only constructor surface of the public facade.
EXPECTED_FMM_INIT_KWARGS = {
    "preset",
    "basis",
    "m2l_impl",
    "adaptive_order",
    "p_gears",
    "use_pallas",
    "reuse_topology",
    "rebuild_every",
    "mac_force_scale_mode",
    "mac_force_scale_prepass_theta",
    "mac_force_scale_fb_inflation",
    "mac_force_scale_floor",
    "adaptive_error_model",
    "adaptive_eps",
    "dehnen_geometry_mode",
    "mac_theta_max",
    "theta",
    "G",
    "softening",
    "softening_kernel",
    "softening_combine",
    "precision",
    "working_dtype",
    "advanced",
}

# Frozen public (non-underscore) method set of the facade. The four M2L autotune
# cache methods, ``strict_run_segmented``, ``update_multipoles_only`` and
# ``rebuild_topology_in_place`` were removed in the 2026-10 cleanup (X4).
EXPECTED_FMM_PUBLIC_METHODS = {
    "clear_prepared_state_cache",
    "clear_runtime_caches",
    "compute_accelerations",
    "compute_accelerations_and_jerk",
    "compute_accelerations_with_time_derivatives",
    "differentiable_accelerations",
    "differentiable_step_fn",
    "evaluate_prepared_state",
    "evaluate_prepared_state_with_jerk",
    "evaluate_prepared_state_with_time_derivatives",
    "get_runtime_diagnostics",
    "prepare_state",
    "prepare_upward_sweep",
    "refresh_prepared_state",
    "strict_fused_prepared_eval_fn",
    "strict_prepare_refresh_and_evaluate",
    "strict_run_v2",
}


def test_all_exports_are_frozen() -> None:
    assert set(jaccpot.__all__) == EXPECTED_ALL


def test_every_export_is_importable_from_top_level() -> None:
    for name in EXPECTED_ALL:
        assert hasattr(jaccpot, name), f"jaccpot.{name} is not importable"


def test_export_kinds() -> None:
    # Classes / dataclasses.
    for name in (
        "BlockStepFMM",
        "DistributedBlockStepFMM",
        "FMMAdvancedConfig",
        "FarFieldConfig",
        "ForceParams",
        "GradConfig",
        "FastMultipoleMethod",
        "FusedForceProvider",
        "GalaxySettings",
        "NearFieldConfig",
        "OdisseoFMMCoupler",
        "ProductionRunner",
        "RealSHBasis",
        "RolloutResult",
        "RuntimePolicyConfig",
        "SegmentConfig",
        "TraversalOverrides",
        "TreeConfig",
    ):
        assert inspect.isclass(getattr(jaccpot, name)), f"{name} should be a class"
    # Enum.
    assert issubclass(jaccpot.FMMPreset, enum.Enum)
    # Callable (function).
    assert callable(jaccpot.direct_sum_gravitational_acceleration)
    assert callable(jaccpot.differentiable_rollout)
    assert callable(jaccpot.softening_from_species)


def test_public_class_is_the_solver_facade() -> None:
    # The public FastMultipoleMethod must be the facade in jaccpot.solver,
    # never the runtime engine implementation.
    assert jaccpot.FastMultipoleMethod.__module__ == "jaccpot.solver"


def test_preset_members_are_frozen() -> None:
    actual = {m.name: m.value for m in jaccpot.FMMPreset}
    assert actual == EXPECTED_PRESETS


def test_facade_constructor_surface_is_frozen() -> None:
    sig = inspect.signature(jaccpot.FastMultipoleMethod.__init__)
    kwargs = {
        name
        for name, p in sig.parameters.items()
        if name != "self" and p.kind is inspect.Parameter.KEYWORD_ONLY
    }
    assert kwargs == EXPECTED_FMM_INIT_KWARGS


def test_facade_public_method_set_is_frozen() -> None:
    methods = {
        name
        for name, _ in inspect.getmembers(
            jaccpot.FastMultipoleMethod, predicate=inspect.isfunction
        )
        if not name.startswith("_")
    }
    assert methods == EXPECTED_FMM_PUBLIC_METHODS
