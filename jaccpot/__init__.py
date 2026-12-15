"""Jaccpot: high-level FMM solver APIs built on Yggdrasil artifacts."""

from __future__ import annotations

from ._typecheck import enable_runtime_typecheck

enable_runtime_typecheck()

from .autodiff import direct_sum_gravitational_acceleration
from .basis import RealSHBasis
from .config import (
    FarFieldConfig,
    FMMAdvancedConfig,
    FMMPreset,
    GradConfig,
    MemoryObjective,
    NearFieldConfig,
    RuntimePolicyConfig,
    TraversalOverrides,
    TreeConfig,
)
from .nornax_adapter import BlockStepFMM, DistributedBlockStepFMM
from .odisseo import OdisseoFMMCoupler
from .production import GalaxySettings, ProductionRunner, SegmentConfig
from .runtime.fused_provider import FusedForceProvider
from .runtime.fused_topology import ForceParams
from .runtime.grad_rollout import (
    RolloutResult,
    differentiable_respa_rollout,
    differentiable_rollout,
)
from .solver import FastMultipoleMethod

__all__ = [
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
    "RealSHBasis",
    "NearFieldConfig",
    "OdisseoFMMCoupler",
    "ProductionRunner",
    "RolloutResult",
    "RuntimePolicyConfig",
    "SegmentConfig",
    "TraversalOverrides",
    "TreeConfig",
    "differentiable_respa_rollout",
    "differentiable_rollout",
    "direct_sum_gravitational_acceleration",
]
