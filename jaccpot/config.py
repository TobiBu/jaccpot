"""Preset-first configuration model for Jaccpot."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal, Optional, Union

NEARFIELD_MODE_DOC = (
    "For large_n_gpu production, near-field execution is canonicalized to "
    "'bucketed'."
)
MEMORY_OBJECTIVE_DOC = (
    "For large_n_gpu production, memory objective is canonicalized to "
    "'minimum_memory'."
)

#: ``"solidfmm"`` names the spherical-harmonic family and resolves to the real
#: basis, like ``"real"`` (the Cartesian and complex bases were removed in the
#: 2026-10 cleanup, docs/cleanup_2026-10.md, K and C).
Basis = Literal["solidfmm", "real"]
NearFieldMode = Literal["auto", "baseline", "bucketed"]
GradNearFieldLane = Literal["auto", "bucketed", "fast_lane"]
#: Which automatic-differentiation mode the gradient path's programs are built for
#: (:attr:`GradConfig.ad_mode`).
GradAdMode = Literal["reverse", "forward"]
#: Which tangent kernels forward mode runs (:attr:`GradConfig.forward_tangent_kernels`).
GradForwardTangentKernels = Literal["auto", "pallas", "jnp"]
#: How the runtime should trade peak memory against throughput when it resolves
#: chunk sizes, streaming and schedule precomputation. ``"balanced"`` is the default;
#: ``"minimum_memory"`` is what ``FMMPreset.LARGE_N_GPU`` canonicalizes to, and is
#: what makes galaxy-scale runs fit. Public: exported from ``jaccpot``.
MemoryObjective = Literal["balanced", "throughput", "minimum_memory"]

#: Multipole acceptance criteria a **caller** may ask for -- a strict superset of
#: yggdrax's ``MACType``.
#:
#: WHY THIS EXISTS RATHER THAN REUSING ``MACType``. yggdrax declares
#: ``MACType = Literal["bh", "engblom", "dehnen"]``, and the traversal it owns
#: accepts exactly those three. jaccpot adds two more, ``"dehnen_error"`` and
#: ``"dehnen_theta"``: the Dehnen (2014) §5 mass-dependent MAC, which is a
#: *jaccpot-level policy* built on top of the geometric ``"dehnen"`` test. The two
#: differ only in how the criterion is applied -- ``dehnen_error`` installs a
#: solver-owned pair policy, ``dehnen_theta`` folds it into one opening angle per
#: node -- and both reduce to ``"dehnen"`` for the traversal.
#:
#: ``dehnen_theta`` is listed here because it must be *accepted and translated*,
#: not because it is recommended: it is a refuted experiment kept so its negative
#: result stays reproducible, and constructing a solver with it raises a
#: ``FutureWarning`` saying so. Use ``"dehnen_error"`` for the exact criterion.
#: :meth:`~jaccpot.runtime.fmm_policy.PolicyMixin._mac_type_for_traversal`
#: translates them before yggdrax ever sees them, and ``_uses_dehnen_error_policy``
#: is what switches the extra machinery on.
#:
#: So the constructor accepts five values and hands three downstream. Annotating it
#: with yggdrax's narrower ``MACType`` understated the accepted set on a public
#: signature: ``mac_type="dehnen_error"`` is documented in two of the package's own
#: error messages, yet a runtime type check rejected it 68 times (F40). Use this
#: alias for anything a caller passes in, and yggdrax's ``MACType`` for the
#: resolved value going out.
MACTypeInput = Literal["bh", "engblom", "dehnen", "dehnen_error", "dehnen_theta"]


class FMMPreset(str, Enum):
    """User-facing quality/speed presets.

    A ``str`` enum, so ``preset="fast"`` and ``preset=FMMPreset.FAST`` are
    interchangeable everywhere. The five members are frozen by
    ``tests/unit/test_public_api_surface.py``.

    Presets resolve by two different routes, which matters when tracing why a knob
    took the value it did: ``FAST`` and ``LARGE_N_GPU`` resolve through first-class
    bundles in :func:`jaccpot.runtime.fmm_presets.get_preset_config`, while
    ``BALANCED`` and ``ACCURATE`` resolve through advanced-config defaults in
    ``solver._default_advanced_for_preset`` and never reach ``get_preset_config``
    at all. ``GALAXY`` takes both: the ``LARGE_N_GPU`` engine bundle, under advanced
    defaults of its own. See ARCHITECTURE.md section 6.

    Attributes
    ----------
    FAST :
        ``"fast"``. Lowest accuracy, lowest cost. The package default, and the
        first of the two members that resolve through ``get_preset_config``.
    BALANCED :
        ``"balanced"``. Middle ground; resolves through advanced-config defaults.
    ACCURATE :
        ``"accurate"``. Tightest accuracy settings. What the golden
        characterization suite uses.
    LARGE_N_GPU :
        ``"large_n_gpu"``. Galaxy-scale GPU profile, canonicalized to the
        low-memory streamed fast path (see :class:`RuntimePolicyConfig`).
        Measured at 1M particles: forward 2.5 s, forward+backward 69 s, 11 GB
        peak. It is not "more accurate than ``ACCURATE``": its bundle carries no
        accuracy knob at all. Since the 2026-10 cleanup it builds the
        ``static_radix`` tree (64 particles per leaf, no host-side refinement)
        that the fused strict lane (``strict_run_v2``) runs on; ``FAST`` keeps
        ``lbvh``.
    GALAXY :
        ``"galaxy"``. The fused lane's production configuration
        (:class:`jaccpot.production.GalaxySettings`): the ``large_n_gpu`` engine
        profile on cell leaves of 64 (``cell_min_level`` 8, ``leaf_capacity``
        ``"auto"``, a cubic Morton box), p6, Dehnen's error MAC
        (``dehnen_error``, eq 16a) at ``adaptive_eps`` 1e-4 (since 2026-10-21;
        the geometric MAC at ``theta`` 0.8 before), ferrers3 softening, fp32 --
        what ``bench/fused_memory_budget.py --cubic-bounds --mac-type dehnen_error
        --adaptive-eps 1e-4`` measures, with the same compiled programs. Leaf
        size, order and the
        particle carry are ``strict_run_v2`` arguments; take them from
        :data:`jaccpot.production.GALAXY_SETTINGS`.
    """

    FAST = "fast"
    BALANCED = "balanced"
    ACCURATE = "accurate"
    LARGE_N_GPU = "large_n_gpu"
    GALAXY = "galaxy"


@dataclass(frozen=True)
class TreeConfig:
    """Tree-construction overrides for advanced runtime tuning.

    Frozen. Every field defaults to ``None`` meaning "leave the preset's choice
    alone" -- so an instance with one field set overrides exactly that one thing.

    Attributes
    ----------
    tree_type : Optional[str]
        Yggdrax tree family, e.g. ``"radix"`` (the production default) or
        ``"kdtree"``. Not ``"octree"``: the single-GPU solver's octree path went
        with the octree execution backend in the 2026-10 cleanup.
    mode : Optional[str]
        Builder selector: ``"lbvh"`` or ``"static_radix"`` (the ``large_n_gpu``
        preset's default, required by the fused strict lane). (``"fixed_depth"``
        was removed in the 2026-10 cleanup, X4.)
    leaf_target : Optional[int]
        Desired particles per leaf. It sized the removed fixed-depth builder; a
        radix build's leaves are set by the ``leaf_size`` argument instead.
    refine_local : Optional[bool]
        Enable the host-side refinement pass that splits elongated leaves. Only
        the removed fixed-depth builder ran it, so no radix build refines leaves
        any more; on a radix tree it only routes the build off the jitted LBVH
        fast path.
    max_refine_levels : Optional[int]
        Depth cap for that refinement pass.
    aspect_threshold : Optional[float]
        Leaf aspect ratio above which refinement splits a leaf.
    leaf_partition : Optional[str]
        ``"static_radix"`` only. ``"buckets"`` (default): leaves are runs of
        exactly ``leaf_target`` Morton-consecutive particles. ``"cells"``: leaves
        are the coarsest Morton cells holding at most ``leaf_target`` particles,
        padded with empty leaves to ``leaf_capacity`` -- bounded in extent, so a
        low-density shell no longer produces huge leaves that the mutual MAC
        makes neighbours of the whole tree (near-field volume 24x lower at
        N=2e5 Plummer, theta 0.8; plan sub-10ms Phase 1.2).
    leaf_capacity : Optional[Union[int, Literal["auto"]]]
        Static leaf count for ``leaf_partition="cells"`` (the tree is padded to
        it; exceeding it raises eagerly and trips the strict runner's capacity
        guard under trace). Required with ``"cells"``. ``"auto"`` sizes it at the
        solver's first eager prepare, from the cell leaves of the particles it is
        given (:func:`jaccpot.runtime.capacity_plan.live_cell_leaves`, on device,
        in the prepare's own bounds): ``leaf_headroom`` times that count, rounded
        up to a multiple of 1024. It then stays fixed, so the compiled programs
        keep their shapes; a run whose particles cluster past it raises the
        capacity error like an explicit value.
    cell_min_level : Optional[Union[int, Literal["auto"]]]
        ``leaf_partition="cells"`` only: no leaf coarser than this Morton level
        (``None``/``0``: unconstrained). ``"auto"`` (opt-in, S10 follow-ups) picks
        it at the solver's first eager prepare, as ``leaf_capacity="auto"`` sizes
        the capacity (before it): the level at most 8 whose occupied cells hold,
        on average, nearest ``leaf_target`` particles (in log)
        (:func:`jaccpot.runtime.capacity_plan.auto_cell_min_level`), 8 at
        production N; it then stays fixed. Single card only. Leaves are the coarsest cells holding at
        most ``leaf_target`` particles, so a sparse outskirt cell with a few
        far-apart outliers stays ONE leaf whose bounding sphere spans much of the
        box -- it fails the MAC against nearly everything, gets a near list of
        hundreds of thousands of leaves, and on a mesh pulls the whole remote
        domain into the cross-domain near export. Level 8 (cells at most 1/256 of
        the box) adds ~0.7 % leaves on a 2e6 Plummer and was measured at 110.7 ->
        90.8 ms on one A100 and 87.2 -> 76.8 ms on two, forces unchanged.
    leaf_headroom : Optional[float]
        ``leaf_capacity="auto"`` only: the factor over the live count (``None``:
        1.15, the benches' ``--leaf-cap-factor``). At least 1.
    cubic_bounds : Optional[bool]
        Shape of the Morton box the single-GPU lane infers from the particles.
        ``None``/``False`` (the library default): padded per axis, so
        ``morton_encode``, which normalises each axis by its own extent, gives
        every cell the box's aspect. ``True``: a cube on the longest extent, so
        every cell is a cube (``preset="galaxy"``). On the disc of the 25M
        production IC without its bulge (box 3:1, thin in z) the cube needs 63 %
        fewer far and 50 % fewer near pairs and halves the force error; where the
        box is a cube anyway (the disc + bulge, a clipped Plummer) the lists
        agree to ~1 %. ``JACCPOT_CUBIC_BOUNDS`` overrides it when set (``1``: cube,
        ``0``: per axis). The multi-GPU lane (:mod:`jaccpot.distributed`) reads
        only the environment variable.
    """

    tree_type: Optional[str] = None
    mode: Optional[str] = None
    leaf_target: Optional[int] = None
    refine_local: Optional[bool] = None
    max_refine_levels: Optional[int] = None
    aspect_threshold: Optional[float] = None
    leaf_partition: Optional[str] = None
    leaf_capacity: Optional[Union[int, Literal["auto"]]] = None
    cell_min_level: Optional[Union[int, Literal["auto"]]] = None
    leaf_headroom: Optional[float] = None
    cubic_bounds: Optional[bool] = None


@dataclass(frozen=True)
class FarFieldConfig:
    """Far-field interaction and translation-kernel overrides.

    Frozen. ``None`` means "leave the preset's choice alone"; the non-``None``
    defaults below are the actual defaults, not placeholders.

    Attributes
    ----------
    m2l_chunk_size : Optional[int]
        Pairs per chunk in the chunked M2L ``lax.scan`` of the flat M2L -- the lane
        on a CPU, on a pre-Ampere card, or with
        ``JACCPOT_STATIC_STRICT_FUSED_M2L_CSR=0``; the CSR M2L kernel does not read
        it. A memory/throughput knob, but not a numerically neutral one: a pair list
        that fits one chunk (``pair_count <= chunk_size``; ``pair_count`` is the
        list's static width, capacity padding included) is accumulated in ONE
        fullbatch segment sum, a longer one by the chunked scan, and the two
        associate the sum differently. Measured on the two-device CPU end-to-end
        lane: a cross far list whose capacity alone crossed the default 4096 moved
        2347 of 6144 force components by 1 ulp
        (``tests/distributed/test_cross_capacities_cpu_e2e.py``). Within the chunked
        scan the chunk size also sets how the partial sums are grouped.
    l2l_chunk_size : Optional[int]
        The same for the L2L cascade.
    streamed_far_pairs : Optional[bool]
        Stream the far-pair list instead of materialising it, trading recompute
        for peak memory.
    mixed_order : bool
        Allow per-pair expansion orders in the far field.
    mixed_order_min_order : Optional[int]
        Floor on the per-pair order when ``mixed_order`` is on.
    retain_far_pairs_for_grad : bool
        Keep the frozen M2L pair list on the prepared state so a gradient path can
        re-run the downward sweep against it. Costs ~24 B/pair of steady-state
        memory, so it is off by default (the large-N preset targets minimum
        memory); **required** to differentiate the large-N path.
    """

    m2l_chunk_size: Optional[int] = None
    l2l_chunk_size: Optional[int] = None
    streamed_far_pairs: Optional[bool] = None
    mixed_order: bool = False
    mixed_order_min_order: Optional[int] = None
    # Keep the frozen M2L pair list on the prepared state so a gradient path can
    # re-run the downward sweep against it. Costs ~24 B/pair of steady state
    # memory, so it is off by default (the large-N preset targets minimum memory);
    # required for differentiating the large-N path.
    retain_far_pairs_for_grad: bool = False


@dataclass(frozen=True)
class NearFieldConfig:
    """Near-field direct-interaction strategy overrides.

    Frozen.

    Attributes
    ----------
    mode : NearFieldMode
        ``"auto"``, ``"baseline"`` or ``"bucketed"``. The two concrete modes agree
        **to round-off, not bit-exactly** -- they differ in edge order, hence in
        accumulation order. See
        :func:`jaccpot.nearfield.near_field.compute_leaf_p2p_accelerations`.
    edge_chunk_size : int
        Chunk width for the bucketed edge scan. A performance knob, not a
        numerical one.
    precompute_scatter_schedules : bool
        Build the bucketed scatter schedules at prepare time instead of per
        evaluation. Falls back silently and safely when the schedule would exceed
        its cap or overflow int32, which is a normal production state rather than
        an error.
    """

    mode: NearFieldMode = "auto"
    edge_chunk_size: int = 256
    precompute_scatter_schedules: bool = True


#: The four capacities a traversal config carries, in ``DualTreeTraversalConfig``
#: declaration order. Kept here so ``TraversalOverrides`` and the runtime
#: normalizer cannot drift apart, and so an unknown key can be rejected by name.
TRAVERSAL_OVERRIDE_FIELDS = (
    "max_pair_queue",
    "process_block",
    "max_interactions_per_node",
    "max_neighbors_per_leaf",
)


@dataclass(frozen=True)
class TraversalOverrides:
    """Field-by-field traversal-capacity overrides, merged onto the preset's own.

    Prefer this over passing a bare ``DualTreeTraversalConfig`` as
    ``RuntimePolicyConfig.traversal_config``.

    ``DualTreeTraversalConfig`` has no defaults for three of its four fields, so
    a caller who wants to raise ``max_pair_queue`` alone has to invent values for
    ``process_block`` and the two caps -- and supplying the object at all makes
    the runtime treat every capacity as caller-owned, which switches off the
    preset's N-dependent traversal sizing entirely. Measured on ``large_n_gpu``
    at N=65536: passing an explicit config whose ``max_pair_queue`` equalled the
    value already in force took per-step time from 1085 ms to ~3200 ms, purely
    because ``process_block`` and the interaction/neighbour caps reverted to
    whatever the caller had typed.

    Every field here defaults to ``None``, meaning "leave this one to the
    preset". Only the fields set explicitly are applied, on top of the sizing the
    runtime resolved for the current particle count -- so overriding one
    capacity cannot silently move the others.

    Examples
    --------
    Raise the pair queue and change nothing else::

        FMMAdvancedConfig(
            runtime=RuntimePolicyConfig(
                traversal_config=TraversalOverrides(max_pair_queue=1 << 19)
            )
        )

    A plain ``dict`` with the same keys is accepted and means the same thing.

    Attributes
    ----------
    max_pair_queue : Optional[int]
        Capacity of the dual-tree pair queue.
    process_block : Optional[int]
        Pair-queue block size processed per traversal step.
    max_interactions_per_node : Optional[int]
        Cap on far-field (M2L) interactions recorded per node.
    max_neighbors_per_leaf : Optional[int]
        Cap on near-field neighbour leaves recorded per leaf.
    """

    max_pair_queue: Optional[int] = None
    process_block: Optional[int] = None
    max_interactions_per_node: Optional[int] = None
    max_neighbors_per_leaf: Optional[int] = None

    def __post_init__(self) -> None:
        for name in TRAVERSAL_OVERRIDE_FIELDS:
            value = getattr(self, name)
            if value is None:
                continue
            if int(value) < 1:
                raise ValueError(
                    f"TraversalOverrides.{name} must be >= 1 when set; got {value!r}"
                )

    def as_dict(self: "TraversalOverrides") -> dict[str, int]:
        """Return only the fields that were set, as ``{name: int}``.

        Returns
        -------
        dict[str, int]
            One entry per non-``None`` field, coerced to ``int``. Fields left at
            ``None`` are **absent**, not present-and-``None``: downstream code
            merges this over the preset's traversal config, so an omitted key is
            what "leave the preset's choice alone" is expressed as. An
            all-defaults instance therefore yields ``{}``.
        """

        return {
            name: int(getattr(self, name))
            for name in TRAVERSAL_OVERRIDE_FIELDS
            if getattr(self, name) is not None
        }


@dataclass(frozen=True)
class RuntimePolicyConfig:
    """Execution-policy overrides for tree build, traversal and caching.

    Frozen. This is the largest of the override groups and the one most likely to
    change *how* a run executes rather than what it computes.

    Notes
    -----
    For ``preset="large_n_gpu"``, runtime policy is canonicalized to the production
    low-memory fast path (``minimum_memory`` + streamed far pairs + bucketed near
    field), so overrides that contradict that profile are overridden back.

    ``traversal_config`` accepts a :class:`TraversalOverrides` (or a ``dict`` with
    the same keys) for a field-by-field merge onto the preset's resolved capacities,
    or a full ``DualTreeTraversalConfig`` for the legacy replace-everything
    behaviour. The latter warns, because replacing the object also replaces the
    capacities you did not mean to change -- measured at N=65536, an override
    intended as a no-op made a run 3x slower.

    Attributes
    ----------
    host_refine_mode : str
        Whether leaf refinement runs on the host, on device, or by policy.
    fail_fast : bool
        Raise instead of falling back when a requested configuration cannot run.
    jit_tree : Optional[bool]
        Compile the tree build. ``None`` leaves the policy decision to the runtime.
    jit_traversal : Optional[bool]
        Compile the dual-tree traversal.
    memory_objective : MemoryObjective
        ``"balanced"``, ``"throughput"`` or ``"minimum_memory"``; steers the
        chunk-size and streaming defaults.
    memory_budget_bytes : Optional[int]
        Advisory ceiling used when resolving those defaults.
    max_pair_queue : Optional[int]
        Legacy single-capacity override for the traversal pair queue. Prefer
        ``traversal_config`` with :class:`TraversalOverrides`.
    pair_process_block : Optional[int]
        Legacy override for the traversal process-block width.
    traversal_config : Optional[Any]
        Traversal capacities -- see the note above for the two accepted forms and
        why they behave differently.
    enable_interaction_cache : bool
        Reuse the process-level interaction-list cache across calls.
    retain_traversal_result : bool
        Keep the dual-tree walk result on the prepared state.
    retain_interactions : bool
        Keep the resolved M2L interaction list on the prepared state.
    prepare_stage_memory_split_enabled : Optional[bool]
        Split the prepare stage to lower peak memory at some throughput cost.
    nearfield_schedule_item_cap : Optional[int]
        Item cap above which the near-field scatter schedules fall back to being
        recomputed per evaluation.
    upward_leaf_batch_size : Optional[int]
        Leaves per batch in the P2M sweep.
    fixed_order : Optional[int]
        Pins the expansion order used by the evaluate stage instead of inferring
        it from the local-expansion coefficient count. Distinct from the per-call
        ``max_order``, which sizes the upward sweep. Legacy name: ``fixed_order``.
    fixed_max_leaf_size : Optional[int]
        Concrete leaf-size cap for the evaluate stage. Serves two purposes: it
        supplies ``max_leaf_size`` where a compiled path needs it concrete rather
        than traced, and it is the bound whose violation raises
        ``"fixed_max_leaf_size too small for prepared tree"``. Legacy name:
        ``fixed_max_leaf_size``.
    cpu_fused_lane : bool
        The fused lane's CPU route (opt-in; ``False`` by default). The fused lane
        (``preset="large_n_gpu"`` / ``"galaxy"``: ``FusedForceProvider``,
        ``ProductionRunner``, ``strict_run_v2``) declines a CPU backend: its
        prepare falls back to the general path, and the runner cannot run. With
        ``True``, on a CPU backend the lane runs as it does on a card -- every
        lane policy this engine takes from the backend is the GPU one
        (:mod:`jaccpot.runtime._lane_platform`) -- with the pure-JAX kernels; and
        with ``use_pallas=True`` the near field's Pallas kernel runs in interpret
        mode on the CSR lane, which ``mac_type="dehnen_error"``'s force scale
        needs. Slow (no timing claims): functional and accuracy work, tests,
        small-N runs. No effect on a GPU backend, so a configuration that sets it
        runs the same programs on a card.
    """

    host_refine_mode: str = "auto"
    fail_fast: bool = False
    jit_tree: Optional[bool] = None
    jit_traversal: Optional[bool] = None
    memory_objective: MemoryObjective = "balanced"
    memory_budget_bytes: Optional[int] = None
    max_pair_queue: Optional[int] = None
    pair_process_block: Optional[int] = None
    traversal_config: Optional[Any] = None
    enable_interaction_cache: bool = True
    retain_traversal_result: bool = True
    retain_interactions: bool = True
    prepare_stage_memory_split_enabled: Optional[bool] = None
    nearfield_schedule_item_cap: Optional[int] = None
    upward_leaf_batch_size: Optional[int] = None
    fixed_order: Optional[int] = None
    fixed_max_leaf_size: Optional[int] = None
    cpu_fused_lane: bool = False


@dataclass(frozen=True)
class GradConfig:
    """Execution options for :meth:`~jaccpot.FastMultipoleMethod.differentiable_accelerations`.

    Every field defaults to ``None``/``"auto"``, meaning "use the measured
    default, or the matching ``JACCPOT_*`` environment variable if it is set".
    Setting a field explicitly always wins over the environment, so this is a
    strict superset of the env-var interface it replaces -- existing scripts
    that export the variables keep working.

    Prefer this over the environment variables. Env vars are process-global and
    cannot differ between two solvers in one program, which matters as soon as
    Jaccpot is embedded in someone else's simulation loop.

    **Several fields do nothing on the default GPU path** (checked 2026-10-15). On
    an Ampere+ GPU the gradient path's M2L runs the CSR Pallas lane, and so does
    its leaf-major near field (a large-N state's only one, a radix state's from
    ``nearfield_fast_lane_min_particles`` up), each with a reverse kernel of its
    own. There:

    * ``fused_m2l_pallas`` acts only with ``JACCPOT_STATIC_STRICT_FUSED_M2L_CSR=0``:
      it picks a kernel for the chunked M2L lanes, which the CSR lane replaces;
    * the five ``reverse_*`` fields tune the prepacked rectangle lane's reverse,
      which runs only with ``JACCPOT_NEARFIELD_LEAFPAIR_CSR=0`` (or in Pallas
      interpret mode), and only for a radix ``FMMPreparedState``: the large-N
      state does not pass them on (it reads their environment variables);
    * ``nearfield_lane`` is ignored for a ``LargeNPreparedState``
      (``preset="large_n_gpu"`` on a GPU), which has one differentiable near
      field; an explicit ``"bucketed"`` raises there.

    Attributes
    ----------
    nearfield_lane : GradNearFieldLane
        Which near-field traversal the gradient path takes on a radix
        ``FMMPreparedState``. The near field was ~83% of the forward and ~91% of
        the reverse (N=1024, p=4, before the Pallas reverses of 2026-09), so this
        was the choice that mattered.

        * ``"auto"`` (default) -- ``"bucketed"`` below
          ``nearfield_fast_lane_min_particles``, ``"fast_lane"`` at or above it.
          This exists because the bucketed reverse **OOMs** at galaxy scale
          (30 GB peak at N=200000 against the fast lane's 6.8 GB), and requiring
          a user to know that in advance is a trap.
        * ``"bucketed"`` -- the edge-list kernel. Best at small N.
        * ``"fast_lane"`` -- leaf-major traversal. Same edge set, same force, a
          different traversal. What the suite asserts is relative L2 below 1e-13
          on the forward and below 1e-12 on both the position and mass gradients
          (``tests/unit/test_nearfield_fastlane_grad_path.py``, fp64) -- not
          bit-equality. The bit-identical *force checksums* reported in
          ``docs/differentiable_fmm.md`` come from the benchmark harness, which is
          not part of the test suite; do not read this as an asserted invariant.
          With ``use_pallas`` on an Ampere+ GPU it takes the CSR row-chunk kernel
          and its Pallas reverse (``docs/fast_gradients_2026-09.md``). The analytic
          O(N) leaf-pair rule of the prepacked rectangle, which made 200k--1M
          gradients feasible in 2026-07, is the fallback
          (``JACCPOT_NEARFIELD_LEAFPAIR_CSR=0``).
    nearfield_fast_lane_min_particles : int
        Crossover for ``nearfield_lane="auto"``. The default 100000 comes from
        the measured 200k OOM; below ~10^4 the two lanes are within +-20% with
        no consistent winner.
    fused_m2l_pallas : Optional[bool]
        Opt into the differentiable fused-Pallas M2L (Ampere+; falls back to
        pure-JAX elsewhere). ``None`` defers to
        ``JACCPOT_STATIC_STRICT_FUSED_M2L_PALLAS``. Inert where the CSR M2L runs
        (above). Measured in 2026-07, before the CSR M2L: roughly halves the
        forward at small N; the reverse is near-field-bound, so the end-to-end win
        is ~1.3-1.5x.
    analytic_p2p_vjp : Optional[bool]
        Analytic reverse rule for the near-field P2P, on by default. Turning it
        off restores plain autodiff and is for A/B measurement, not production.
    analytic_l2p_vjp : Optional[bool]
        Analytic reverse rule for the real-basis L2P, on by default. Same
        caveat as ``analytic_p2p_vjp``.
    cascade_pallas : Optional[bool]
        Run the per-level Pallas M2M/L2L cascades and the leaf P2M on the
        gradient path (Ampere+, or interpret mode), through their own reverse
        Pallas kernels. ``None`` defers to ``JACCPOT_CASCADE_PALLAS`` (default
        on). ``False`` restores the pure-JAX level loops, whose reverse is
        autodiff and ~40x slower per cascade at N = 2x10^5 -- for A/B
        measurement, not production.
    reverse_tiers : Optional[int]
        Maximum occupancy tiers for the analytic leaf-pair reverse (default 4).
        The prepacked payload is padded to the global maximum neighbour count,
        so most of it is padding (fill 45% at N=200000, 14.5% at N=1000000);
        tiering lets low-occupancy leaves read a narrower slot window.
    reverse_tier_min_gain : Optional[float]
        Predicted slot-visit reduction below which tiering is declined (default
        3.0). Tiering costs throughput, so it only pays when the saving is
        large: measured 4.3x *slower* at N=200000, 1.91x *faster* at N=1000000.
        Calibrated on two points on one A100 -- re-measure on other hardware.
    reverse_skip_empty_tiles : Optional[bool]
        Skip reverse tiles carrying no valid source slot (default on).
        Semantics-preserving; worth ~1.24x at N=1000000 and nothing at 200000.
    reverse_leaf_batch : Optional[int]
        Reverse-pass leaf batch size (default 8). Deliberately independent of
        the forward's: the backward materialises per-tile pair tensors, so small
        tiles are what keep its memory bounded.
    reverse_block_tile : Optional[int]
        Reverse-pass block tile size (default 8). Same reasoning as
        ``reverse_leaf_batch``.
    ad_mode : Optional[GradAdMode]
        The automatic-differentiation mode the gradient path is built for.
        ``"reverse"`` (the default): every fast kernel is a ``custom_vjp`` with a
        hand-written reverse, for ``jax.grad`` / ``jax.vjp``; JAX refuses
        ``jax.jvp`` of it. ``"forward"``: the large-N seam's kernels run as
        ``custom_jvp`` siblings (the same primal kernels, bitwise; tangent
        kernels for the derivative), for ``jax.jvp``, ``jax.jacfwd`` and
        ``jax.linearize`` -- first order only; ``jax.grad`` of a forward-mode
        program refuses. ``None`` defers to an enclosing
        :func:`~jaccpot.runtime.grad_options.grad_option_overrides`, then to
        ``JACCPOT_GRAD_AD_MODE``, then to ``"reverse"``.
    forward_tangent_kernels : Optional[GradForwardTangentKernels]
        Which tangent kernels forward mode runs. ``"auto"`` (the default): a
        seam's Pallas tangent kernel where one exists (it lowers wherever the
        seam's primal Pallas kernel does), else its pure-``jnp`` reference.
        ``"jnp"``: the jnp references everywhere (slow, test scale; the parity
        oracle).
        ``"pallas"``: the Pallas tangent kernels, raising at trace time where a
        seam has none. ``None`` defers as ``ad_mode`` does, to
        ``JACCPOT_GRAD_FORWARD_TANGENT_KERNELS``, then to ``"auto"``. Ignored in
        reverse mode.
    """

    nearfield_lane: GradNearFieldLane = "auto"
    nearfield_fast_lane_min_particles: int = 100_000
    fused_m2l_pallas: Optional[bool] = None
    analytic_p2p_vjp: Optional[bool] = None
    analytic_l2p_vjp: Optional[bool] = None
    cascade_pallas: Optional[bool] = None
    reverse_tiers: Optional[int] = None
    reverse_tier_min_gain: Optional[float] = None
    reverse_skip_empty_tiles: Optional[bool] = None
    reverse_leaf_batch: Optional[int] = None
    reverse_block_tile: Optional[int] = None
    ad_mode: Optional[GradAdMode] = None
    forward_tangent_kernels: Optional[GradForwardTangentKernels] = None

    def __post_init__(self) -> None:
        if self.ad_mode is not None and self.ad_mode not in ("reverse", "forward"):
            raise ValueError(
                "GradConfig.ad_mode must be 'reverse', 'forward' or None; got "
                f"{self.ad_mode!r}"
            )
        if self.forward_tangent_kernels is not None and (
            self.forward_tangent_kernels not in ("auto", "pallas", "jnp")
        ):
            raise ValueError(
                "GradConfig.forward_tangent_kernels must be 'auto', 'pallas', "
                f"'jnp' or None; got {self.forward_tangent_kernels!r}"
            )
        lane = str(self.nearfield_lane).strip().lower()
        if lane not in ("auto", "bucketed", "fast_lane"):
            raise ValueError(
                "GradConfig.nearfield_lane must be 'auto', 'bucketed' or "
                f"'fast_lane'; got {self.nearfield_lane!r}"
            )
        if int(self.nearfield_fast_lane_min_particles) < 0:
            raise ValueError(
                "GradConfig.nearfield_fast_lane_min_particles must be >= 0; got "
                f"{self.nearfield_fast_lane_min_particles!r}"
            )


@dataclass(frozen=True)
class FMMAdvancedConfig:
    """Aggregate container for all advanced FMM override groups.

    Frozen, and the single ``advanced=`` argument of
    :class:`jaccpot.FastMultipoleMethod`. Each group defaults to its own
    all-defaults instance, so overriding one field of one group leaves everything
    else at the preset's resolution:

    >>> FMMAdvancedConfig(farfield=FarFieldConfig(retain_far_pairs_for_grad=True))

    ``jaccpot.runtime.fmm_state._resolve_fmm_config`` normalises this, the preset,
    and the constructor arguments into a single validated ``FMMResolvedConfig``.

    Attributes
    ----------
    tree : TreeConfig
        Tree-construction overrides.
    farfield : FarFieldConfig
        Far-field interaction and translation-kernel overrides.
    nearfield : NearFieldConfig
        Near-field strategy overrides.
    runtime : RuntimePolicyConfig
        Execution-policy overrides.
    mac_type : Optional[str]
        Multipole acceptance criterion, e.g. ``"bh"`` or ``"dehnen"``. Lives here
        rather than in a group because it straddles traversal and accuracy.
    dehnen_radius_scale : float
        Scale applied to node radii in the Dehnen MAC.
    softening_floor : Optional[float]
        Minimum gap of an accepted far pair, in softening lengths: the walk accepts
        nodes ``A``, ``B`` only if also ``|c_B - c_A| - r_A - r_B >=
        softening_floor * max(softening)``, so no far interaction acts between
        particles closer than that. The far field is the UNSOFTENED expansion, so
        with a compact kernel a floor at its support makes it exact (for per-particle
        softening, ``max(softening)`` is used conservatively across the tree walk;
        tighter per-node ``max_softening`` bounds in ``yggdrax`` are noted as a
        future optimization). ``None`` (default): the kernel's support factor
        (``315/128`` for ``"ferrers3"``, ``3`` for ``"wendland_c2"``) and ``0``
        for Plummer, which is never Newtonian. ``0``: no floor.
    """

    tree: TreeConfig = TreeConfig()
    farfield: FarFieldConfig = FarFieldConfig()
    nearfield: NearFieldConfig = NearFieldConfig()
    runtime: RuntimePolicyConfig = RuntimePolicyConfig()
    mac_type: Optional[str] = None
    dehnen_radius_scale: float = 1.0
    softening_floor: Optional[float] = None


__all__ = [
    "Basis",
    "FMMAdvancedConfig",
    "FMMPreset",
    "FarFieldConfig",
    "GradAdMode",
    "GradConfig",
    "GradForwardTangentKernels",
    "GradNearFieldLane",
    "MACTypeInput",
    "MemoryObjective",
    "NearFieldConfig",
    "NearFieldMode",
    "RuntimePolicyConfig",
    "TraversalOverrides",
    "TreeConfig",
]
