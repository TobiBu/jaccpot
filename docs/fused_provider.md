# The fused force provider — user guide

`jaccpot.FusedForceProvider` is the fused single-GPU lane's per-step force as an object:
the two halves the `strict_run_v2` scan runs at every step, callable inside your own
jitted program. Since S2 (2026-10) `strict_run_v2` itself runs on it: every refresh,
evaluation, capacity verdict, compile key and segment re-plan of the fused scan goes
through the provider. A velocity Verlet of five lines over `prov.step` reproduces
`strict_run_v2(carry="particles")` (see [Quick start](#quick-start-velocity-verlet-in-your-own-scan)).

This is the reference page. What was measured while it was built, and why the API is
what it is, is in [`production_2026-10.md`](production_2026-10.md) (section S2). Code:
`jaccpot/runtime/fused_provider.py` (the provider) and
`jaccpot/runtime/fused_topology.py` (what it hands on: `FusedTopology`, `ForceParams`,
`StepParams`, the overflow bits).

---

## What it computes

One force at new positions, in two halves:

| half | what runs | traced? |
|---|---|---|
| `rebuild(positions, masses)` | the static-radix tree rebuilt from a shape template, P2M and M2M, the flat walk with fresh far and near lists, M2L and L2L | yes |
| `accelerations(topology, params)` | the near field (P2P), L2P and the scatter back to the input order | yes |
| `potential(topology, params)` | the potential per particle, `-G sum_{j != i} m_j psi(r_ij)`: the CSR direct kernel's fourth lane, the far field's L2P value, the scatter (S3 session 2) | yes |

`accelerations` takes no positions or masses: the rebuild already ran the far field at
the positions it was given. `step(positions, masses, params, aux)` is the two in a row,
with the capacity verdict. `potential` is O(N) and compiles a program of its own
(`evaluate_large_n_potential`; no acceleration program changes): the runner's energy
diagnostic. On an A100 (preset galaxy, clipped Plummer) its rel-L2 against an fp64
direct sum is 1.0e-5 at 2e5 (the force's 8.0e-4), and a rebuild plus the potential
costs 1.1x a rebuild plus the accelerations (25M: 247 against 220 ms; 1e8: 960 against
851 ms, on a shared card) with fewer temporaries (123-133 against 133-143 B/particle).
Traced parameters reach its near field on the fused Pallas lane; the generic near field
(`use_pallas=False`) takes Python floats.

The provider holds no device buffer. It holds the engine, the static configuration
(leaf size, order, opening angle, runtime overrides) and the **shape template** of the
lane's prepared state (`jaccpot/runtime/strict_carry.py`). A rebuild reads only the
template's shapes: no leaf value of a carried state reaches a step's outputs (the
dead-code test in `tests/integration/strict/test_strict_run_v2.py`). So a caller carries
particles and a template, never a stale far list.

**Requirements.** The `large_n_gpu` engine profile on a GPU (the lane needs a
`LargeNPreparedState`; on a CPU the profile declines the lane, and the CPU tests reach it
by making `jax.default_backend` report `"gpu"`, as
`tests/characterization/test_lane_goldens.py` does), a static-radix tree
(`TreeConfig(mode="static_radix")`) and, for a rebuild from the template, **cell
leaves** (`TreeConfig(leaf_partition="cells", leaf_capacity=...)`). `preset="galaxy"`
is all of that in one name (below). On bucket leaves
the rebuild keeps the eager tree's node ranges and children, values a shape template
does not hold, so `rebuild`, `step` and `strict_run_v2(carry="particles")` refuse them
(`require_cell_leaves`, `ValueError`). If `JACCPOT_STATIC_STRICT_FUSED_PROFILE_SET` is
set, N must be in it.

## Quick start: velocity Verlet in your own scan

`FastMultipoleMethod(preset="galaxy", softening=...)` is the production configuration
(S3, `jaccpot/production.py`): `large_n_gpu` on cell leaves of 64 (`cell_min_level` 8)
in a cubic Morton box (`cubic_bounds=True`, S3b; see `docs/production.md`, "The Morton
box"), p6, Dehnen's error MAC at `adaptive_eps` 1e-4 (`mac_type="dehnen_error"`, since
2026-10-21: 1.12x the geometric step at 25M for 2.8x lower rel-L2; the geometric MAC at
theta 0.8 before, see `docs/production.md`, "The MAC"), ferrers3, fp32, and
`leaf_capacity="auto"` -- sized at the first eager prepare from the live cell leaves of
the particles it is given (x1.15, in steps of 1024; on device,
`capacity_plan.live_cell_leaves`), then fixed. It compiles the same programs as the
explicit configuration below with that capacity
(`bench/provider_hlo_identity.py compare TAG TAG --pair galaxy_explicit:galaxy_preset`).
Leaf size and order are call arguments: `GALAXY_SETTINGS.leaf_size` / `.max_order`
from `jaccpot.production`. Spelled out with the geometric MAC (`mac_type="dehnen"`, the
preset before 2026-10-21; the preset's `dehnen_error` adds `adaptive_eps=1e-4,
adaptive_error_model="dehnen_paper", mac_force_scale_mode="paper_fb"`, and its first
`step` needs an `aux` that carries f_b: "The eager / traced split" below):

```python
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from jaccpot import FastMultipoleMethod, FusedForceProvider
from jaccpot.config import FMMAdvancedConfig, NearFieldConfig, TreeConfig
from jaccpot.runtime.fused_topology import overflow_ok

solver = FastMultipoleMethod(
    preset="large_n_gpu",
    theta=0.8,
    softening=1.5e-3,
    working_dtype=jnp.float32,
    advanced=FMMAdvancedConfig(
        tree=TreeConfig(
            mode="static_radix",
            leaf_target=64,
            leaf_partition="cells",
            leaf_capacity=leaf_capacity,  # or "auto"; above the live count at every step
            cell_min_level=8,
            cubic_bounds=True,
        ),
        nearfield=NearFieldConfig(mode="auto"),
        mac_type="dehnen",
    ),
    fixed_order=6,
)
# eager: prepare at the start positions and freeze the template
prov, _ = FusedForceProvider.prepare(solver, x0, m, leaf_size=64, max_order=6)

dt = jnp.asarray(1e-3, x0.dtype)

def verlet(carry, m):
    x, v, a, aux = carry
    # the increment first: one rounding of x per step (the runner's drift since A3,
    # jaccpot.runtime.fmm_state.drift_positions; docs/production.md, "The drift order")
    x = x + dt * (v + (0.5 * dt) * a)
    a_new, aux = prov.step(x, m, aux=aux)
    return (x, v + 0.5 * (a + a_new) * dt, a_new, aux), None

@jax.jit
def run(carry, m):
    return jax.lax.scan(lambda c, _: verlet(c, m), carry, None, length=100)[0]

a0, aux0 = jax.jit(prov.step)(x0, m)          # the start force
x, v, a, (f_b, bits, needs) = run((x0, v0, a0, aux0), m)
assert bool(overflow_ok(bits))                # every step's force was right
```

This is `strict_run_v2(carry="particles")` bit for bit:
`tests/integration/strict/test_strict_runners_on_provider.py`
(`test_a_user_written_scan_over_the_provider_is_the_particle_carry`) compares the two
at N = 512 on CPU, 3 steps. **Pass the masses as an argument of your jit, not as a
closure constant**, as the lane's runner does. Closed over, they are a constant of the
program, which XLA compiles differently: in that test one float32 rounding of one force
component moved at the third step (1 of 3072 state elements, 1.5e-8). That is
round-off, not a different force, but it is not the lane's bits.

`aux = (f_b, bits, needs)` rides in the carry: the next rebuild's force scale (only
under `mac_type="dehnen_error"`), the overflow bits OR-ed over the steps, and the walk's
needs max-ed over them -- up to and including the first step whose verdict failed (the
steps after it ran on a truncated force). Check `bits` once per segment, after the
scan, as `strict_run_v2` does.

## The eager / traced split

**Eager** (host work, outside any trace):

| call | what it does |
|---|---|
| `FusedForceProvider.prepare(solver, pos, m, *, leaf_size, max_order, theta=None, bounds=None, runtime_overrides=None, caps_only=False)` | the eager prepare `strict_run_v2` bootstraps with (fused device-resident layout; validated walk caps recorded on the engine, which size the traced walk; the eq (16b) prepass under `dehnen_error`). Returns `(provider, FusedTopology)`. `caps_only=True`: only what a particle-carry scan reads of it -- the tree, the upward pass, the eager walk's caps, the seed, no list, no downward pass, no near-field payload; the template is the shapes of a rebuild under `jax.eval_shape`, equal to the full prepare's, and the topology holds a `PreparedCaps` (the eager tree and the verdict) that nothing can be evaluated on. The particle carry's bootstrap, segment retry and the runner's restore use it (`JACCPOT_STRICT_CAPS_ONLY_PREPARE=0`: the full prepare). |
| `FusedForceProvider.freeze_template(solver, prepared, *, leaf_size, max_order, theta=None, runtime_overrides=None)` | a provider for an existing prepared state: its shapes, not its buffers |
| `prov.replanned(needs, pos_start, m_start, *, walk_only=False, caps_only=False)` | the segment retry: grows the unnamed flat-walk caps to cover `needs`, prepares again at the segment's start (caps-only on request) and returns `(provider, topology)`, or `None` when nothing can be re-planned (a named cap, no walk flag, or a cell-leaf tree overflow alone) |
| `prov.retry_mode(needs, retries, tree_first)` | the runners' retry policy, for a caller that drives its own segments (nornax): `"full"` for the first retry, `"walk"` (`replanned(..., walk_only=True)`) for a second after a first that re-planned the tree, else `None` (raise); `None` also under `JACCPOT_STRICT_SEGMENT_RETRY=0` |
| `prov.with_grad_plan(topology)` (or `prepare(..., differentiable=True)`) | freezes the gradient plan's static fields on an eager topology with its far list (S8's plan checks), for `differentiable_step`; returns a new provider. Not on a caps-only prepare. A re-planned provider has none until frozen again. |
| `prov.key(like=None)` | what a compile cache keyed on the provider must hold: leaf, order, theta, whether f_b is carried, the diagnostic modes, the level-loop bound, the validated walk caps, the template's shapes. `G`, the softening, the MAC and the kernels are fixed per engine and not in it. |

**Traced** (call inside your own `jax.jit`; each returns arrays or tracers):

| call | returns |
|---|---|
| `prov.rebuild(pos, m, *, force_scale=None, bounds=None, num_valid=None, cross_hook=None, keep_far_list=False)` | a `FusedTopology` (`fresh=True`); `keep_far_list=True` keeps the walk's far list in it (the gradient plan's) |
| `prov.accelerations(topology, params=None, *, order="input", force_scale=False)` | `[N, 3]` accelerations in the state's input dtype, or `(acc, f_b)`. `order="tree"` keeps the topology's Morton order (row `j` is particle `tree.particle_indices[j]`, no gather back). |
| `prov.farfield_accelerations(topology, params=None, *, order="input")` | `[N, 3]` far-field (L2P-only) accelerations on `topology` |
| `prov.nearfield_accelerations(topology, params=None, *, positions=None, masses=None, order="input")` | `[N, 3]` near-field (P2P-only) accelerations on `topology`'s fixed pair list, optionally at updated micro-step `positions` and `masses` |
| `prov.split_accelerations(topology, params=None, *, order="input")` | `(a_near, a_far)` in one call without double work (`a_near + a_far == accelerations` when `input_dtype == working_dtype`) |
| `prov.differentiable_farfield_accelerations(topology, params=None, *, positions=None, masses=None, plan=None, order="input", cross=None)` | differentiable far-field accelerations (L2P-only in `params`, or full far chain P2M..L2P when live `positions`/`masses`/`plan` are supplied) |
| `prov.differentiable_nearfield_accelerations(topology, params=None, *, positions=None, masses=None, order="input")` | differentiable near-field accelerations on `topology`'s fixed P2P pair list at live `positions`, `masses` and `params` |
| `prov.capacity_ok(topology)` | the step's boolean verdict, as the scan folds it; equal to `overflow_ok(topology.overflow_bits())` |
| `prov.step(pos, m, params=None, aux=None)` | `(acc, (f_b, bits, needs))` |
| `prov.differentiable_step(pos, m, params=None, aux=None)` | `step`'s outputs, differentiable in `pos`, `m` and array `params` (below) |
| `prov.respa_rollout(pos, vel, m, dt, num_steps, *, fast_substeps=1, differentiable=False, ...)` | 2nd-order symplectic near/far FMM r-RESPA rollout returning `RolloutResult(pos, vel, acc, (f_b, bits, needs))` |

Under `mac_type="dehnen_error"` each rebuild takes eq (16a)'s thresholds from the
previous evaluation's f_b, so `rebuild` needs `force_scale` and the first `step` needs
an `aux` that carries one, `(f_b, None, None)`: for example the f_b of
`prov.accelerations(topology0, force_scale=True)` on the prepare's topology.

## `FusedTopology` and the overflow bits

`FusedTopology` (`jaccpot.runtime.fused_topology`) is what a rebuild returns: the
refreshed prepared state (tree, local expansions after L2L, CSR near list, near-field
payload; its far list is `None`: the rebuild built one, used it for M2L and kept none,
unless `rebuild(..., keep_far_list=True)`),
plus what the walk and the tree reported about their fixed capacities, as tracers moved
off the engine's side channels. `FusedTopology.from_prepared(prepared)` wraps an eager
state (no rebuild verdict).

`topology.overflow_bits(extra=0)` gives one `uint32` bit per fixed capacity:

| bit | name | set when | verdict? |
|---|---|---|---|
| 0 | `OVERFLOW_WALK_FAR` | the walk's far list overflowed | no: names what overflowed, for a re-plan |
| 1 | `OVERFLOW_WALK_NEAR` | the walk's near list overflowed | no |
| 2 | `OVERFLOW_WALK_QUEUE` | the walk's queue overflowed | no |
| 3 | `OVERFLOW_TREE` | the cell-leaf rebuild: a leaf over `leaf_capacity`, a tree deeper than the level-loop bound, or a level wider than the level loops' batch | yes |
| 4 | `OVERFLOW_SATURATED` | a far list this rebuild built is saturated (the flat walk saturates it on any of bits 0-2) | yes |
| 5 | `OVERFLOW_NEIGHBOR_ROW` | a near-field row reached the traced per-leaf cap | yes |
| 6 | `OVERFLOW_FAR_CAP` | the far count reached the traced compact far-pair cap | yes |
| 7 | `OVERFLOW_RECTANGLE` | the rectangle near-field layout's per-target capacity (CSR lane off) | yes |
| 8 | `OVERFLOW_LEVEL_PLAN` | the caller's (multi-GPU) level plan, passed in through `extra` | yes |
| 9 | `OVERFLOW_CROSS` | the caller's (multi-GPU) cross-domain capacities, through `extra` | yes |
| 10 | `OVERFLOW_PARAMS` | traced force parameters outside what the walk was built for (below) | yes |
| 11 | `OVERFLOW_GRAD_LISTS` | `differentiable_step` only: a list its reverses read from both ends is not symmetric (below) | the GRADIENT's (`grad_ok`), not the force's |

The verdict is `overflow_ok(bits)`, i.e. `(bits & OVERFLOW_FAIL_MASK) == 0` with
`OVERFLOW_FAIL_MASK = 0x7F8` (bits 3-10). **Any verdict bit means that step's force is
wrong**, not merely slow. Before S2 a tree overflow inside the scan left the verdict
`True` (rel-L2 0.546 at N = 512); bit 3 now fails it.

`topology.needs()` is `int32[11]` (`NEEDS_FIELDS`): the walk's `far_needed`,
`near_needed`, `peak_wavefront`, `far_overflow`, `near_overflow`, `queue_overflow`,
`lower_bound`, then `tree_overflow`, then what the cell-leaf tree needed
(`TREE_NEEDS_FIELDS`): `leaf_needed` (the live cell leaves, counted before the cut to
`leaf_capacity`, so exact past an overflow), `depth_needed` (levels) and
`widest_needed` (the widest level's node count). A failed segment re-plans from their
running maximum over the steps up to and including its FIRST failed step -- the scan
cannot stop there, and the steps after it run on a truncated force, off the trajectory,
so what they "need" sizes nothing real (the multi-GPU lane's went NaN and asked for a
whole shard as one leaf) -- with `prov.replanned`, at the segment's start: the
walk's caps from the first seven, the tree's bounds from the last three (S3) -- the leaf
capacity grows to `auto_leaf_capacity(leaf_needed, headroom)` (`TreeConfig.leaf_headroom`
under `leaf_capacity="auto"`, x1.15 for an explicit capacity; rounded up to 1024; sticky
on the engine), the level-loop depth bound to `depth_needed + 8`, and the level loops'
batch width to `ceil(1.25 x widest_needed)`. The width is what a long galaxy run reaches
first (the 25M quarter-orbit probe: the widest radix level +10.9 % in 489 steps, the
live leaves +0.26 %). A grown capacity is a new template shape, so the re-run compiles.
A segment whose first retry re-planned the tree may retry once more, for the walk only
(`prov.replanned(..., walk_only=True)`): the walk's needs in a segment whose tree
overflowed were measured on that broken tree and can fall short, the re-run's are real.
After those two, a segment retries while it makes progress (`_segment_retry_next`, as the
multi-GPU lane's segment runner): a re-run that fitted more steps than every earlier
attempt (needs that outgrow the headroom step by step are learned one failing step at a
time; at most the segment's steps of these), or one that failed at the same step after a
re-plan from lower bounds (the flat walk stops at its first overflow, so its lists
double until they fit). A re-run that learned nothing raises, names what overflowed
against which bound, and says how many retries ran.

`prov.step`'s aux folds the same way: bits and needs of the steps up to and including the
first whose verdict failed, so a caller's retry (nornax's `retry_segment`) re-plans from
the trajectory too.

## Force and step parameters

`ForceParams(G, eps2)` (exported as `jaccpot.ForceParams`) and
`StepParams(force, dt, external)` (`jaccpot.runtime.fused_topology`) are pytrees whose
**Python floats are static** (aux data: compile-time literals, exactly the closure
constants the lane always traced) and whose **arrays are traced**. The softening is
carried squared, as the kernels use it.

- **The default is static.** `params=None`, or the engine's own values as Python
  floats, gives the program the lane always compiled: no extra argument, the same
  constants and compile keys (CPU program identity 36/36 variants, GPU 18/18, the nine
  GPU pins bitwise; [`production_2026-10.md`](production_2026-10.md), S2).
- **Traced is the opt-in.** Arrays are cast at the boundary (G and eps2 to the working
  dtype, dt to the state's dtype) and become arguments of the compiled program: one
  compile serves every value. Three calls with three different (dt, G, eps2, external)
  values compile and trace once (`tests/integration/strict/test_traced_params.py`).

On `strict_run_v2`: `dt` may be an array, `force_params=ForceParams(...)`, and
`external_params=` (any pytree; given, the field is called as
`external_acceleration_fn(state, external_params)`, the one-argument form otherwise).
`strict_fused_prepared_eval_fn(force_params=...)` takes the same. The particle carry's
handle records the force parameters its self-gravity was computed with
(`StrictParticleCarry.force_key`); a call continuing with others evaluates its start
force again.

**Traced vs static, measured.** On an A100 (deterministic ops, A-vs-A control 0
elements) the traced programs are bitwise the static ones: S1 force 0 of 600,000
elements and final state 0 of 1,200,000, the same at G = 4.3e-6, and the 25M disc's
force (ferrers3, eps 1.5e-3) 0 of 75,000,000. On CPU they are bitwise under Plummer, and
under ferrers3 differ by one float32 rounding (753 of 1536 elements on the pure-JAX
near field, 732 on the CSR lane in interpret mode, at most 1.35e-7 of the largest
component): XLA's algebraic simplifier rewrites the kernel's `rsqrt(x)^3` into
`rsqrt(x) / x` only where it can prove `x = max(r^2, h^2) > 0`, which a literal `h^2`
gives it and a parameter does not. On the tree-order carry any one traced argument
moves 2 of 3072 velocity components on CPU (1 and 8 ulps of their own values; the
positions are bitwise): the extra argument changes XLA's compilation, not the arithmetic.

**Gradients in G and eps2.** `jax.grad` through `prov.accelerations` with traced
parameters equals central differences (G to 1e-10, eps2 to 1e-6) in float64 on CPU,
on the pure-JAX near field and on the CSR lane's direct layout (production's, Pallas
interpret mode): with array parameters that kernel runs under its `custom_vjp`
(`nearfield_leafpair_csr_sorted_direct_pallas_cvjp`, the same call; with Python floats
the default programs call it directly, their text unchanged), and the particle-major
L2P has its own reverse (plan S8). The topology is a constant of that derivative: for
gradients in the positions and masses at a frozen topology, see
`differentiable_accelerations` (`docs/differentiable_fmm.md`), which takes the same
`ForceParams`.

## Gradients through the step: `differentiable_step` (S9)

`prov.differentiable_step(pos, m, params=None, aux=None)` has `step`'s signature,
forward and aux, and is differentiable in the positions, the masses and array `G` /
`eps2`. Make the provider with `FusedForceProvider.prepare(..., differentiable=True)`
(or `prov.with_grad_plan(eager_topology)`), then use it in your scan as `step`.

- **The topology stage runs on the inputs' stopped gradients.** `rebuild(
  stop_gradient(pos), stop_gradient(m), force_scale=stop_gradient(f_b),
  keep_far_list=True)`: nothing of the tree, the walk or the level loops is linearized
  (their dynamic-bound while loops have no reverse; the linearized program holds no while
  loop). The topology is piecewise constant in the inputs, so this is the derivative of
  the step at its own topology.
- **The force is S8's differentiable evaluation** on that topology at the LIVE positions
  and masses (`prov.differentiable_accelerations`): P2M through L2P recomputed, the
  near field's direct kernel through its `custom_vjp`, each with its reverse. The far
  chain therefore runs twice in the forward (in the rebuild and here; v1, by decision).
  `accelerations(rebuild(stop_gradient(pos)))` would differentiate to exactly zero
  (the rebuild ran the far field, `accelerations` reads no positions); the API does not
  offer that form.
- **The gradient plan.** Its static fields (order, leaf capacity, centre mode, chunk
  sizes, the far list's capacity and layout) are frozen once with S8's checks (the
  radix fast lane, solidfmm, the prepacked near layout without overflow or target-block
  payload, symmetric lists) and checked against every traced topology (a mismatch raises
  at trace time); its data are the far list the rebuild kept (on a GPU the walk's
  target-sorted CSR, which the M2L reverse reads without sorting).
- **Symmetry is a per-step device verdict.** The near reverse reads every pair from both
  ends, and so does the sort-free M2L reverse: an asymmetric list would give a wrong
  gradient silently. Each step hashes its lists on the device (S8 did it on the host)
  and sets bit 11, `OVERFLOW_GRAD_LISTS`, when they are not symmetric. The force is
  right, so the bit is outside `overflow_ok` (whose mask the default programs fold as a
  literal) and inside `grad_ok(bits)` (`GRAD_FAIL_MASK`): check `grad_ok` before using
  a gradient. The gradient is also made NaN on such a step, so a caller that checks only
  `overflow_ok` still cannot get a plausible wrong number.
- **`mac_type="dehnen_error"`:** f_b is the production one (the near kernel's
  force-scale lane in the same `custom_vjp` call, plus the rebuild's far half), with its
  gradient stopped: it only sets the next walk's thresholds.
- **Gates** (`tests/integration/strict/test_fused_differentiable_step.py`, CPU, every
  Pallas kernel in interpret mode, N = 512, float64): the forward is `step`'s bitwise
  (acceleration and aux; Plummer, ferrers3, `dehnen_error`, a three-step Verlet scan
  through the aux); the gradient is `differentiable_step_fn`'s on the eager topology
  bitwise (the GPU walk's sorted symmetric list and the CPU walk's pair list); central
  differences of the whole step (topology checked identical at +-h) agree to 1e-6 in
  the positions and masses, 1e-10 in G, 1e-6 in eps2; every reverse kernel of the
  production layout is traced once.

## Limits

- **`mac_type="dehnen_error"` takes the solver's own G and softening only.** Eq (16a)'s
  thresholds and the far half of its force scale are built with them in the rebuild, so
  any other value, traced or not, raises `ValueError` (user decision, S2).
- **A traced softening beyond the walk's sets `OVERFLOW_PARAMS`.** The rebuild never reads
  the parameters: the walk is the engine's. A compact kernel (`ferrers3`, the default, or
  `wendland_c2`) is Newtonian beyond its support `h = k eps`, and the walk keeps pairs
  inside its separation floor out of the far field. It covers
  `eps2 <= prov.walk_eps2() = max((floor / k)^2, softening^2)`; a larger `eps2` would let
  the unsoftened far field take pairs inside the support. `prov.step` sets bit 10 (a
  tracer for a traced `eps2`); `strict_run_v2` raises before any work. Build the solver
  with the largest softening the run uses. Plummer has no support and no limit.
- **Bucket leaves are refused** for a rebuild from the template (above); the state carry
  (`strict_run_v2(carry="state")`, the library default) still runs on them.
- **A tree overflow is re-planned at the segment's start** (S3; S2 raised): see the needs
  above. A walk that overflowed a NAMED cap declines the retry altogether, tree or not.
- **Not yet on the provider:** the fused multi-GPU lane (`jaccpot/distributed/fused.py`)
  has its own force step; nornax's block-step (multi-rung) integrators do not call it
  yet. nornax's single-rung KDK leapfrog does (S4): `nornax.adapters.FusedProviderForce`
  carries `step`'s aux through `leapfrog_kdk_rollout`, and `nornax.retry_segment`
  re-plans a segment with `retry_mode` and `replanned`. Its forces are this lane's; nornax's
  `tests/integration/test_jaccpot_provider_rollout.py` compares its rollout with
  `strict_run_v2(carry="particles")` and the production runner.

## Target points: the field at points that are not sources (#302)

`prov.target_field(topology, points, plan)` evaluates the field of a topology's sources at
`M` massless points. The points never enter the tree, the walk, the force scale or the
topology, so the sources' forces are those of a run without them, bit for bit
(`step_with_targets` against `step`). Use it for the galaxy's tidal field at the stars of a
direct-sum cluster (nornax `HybridHermite`), or at observation points.

```python
prov, topo = FusedForceProvider.prepare(solver, x0, m, leaf_size=64, max_order=6)
plan = prov.plan_targets(topo, points)              # eager: static capacities
fb_t = None                                         # dehnen_error: the points' f_b
if prov.scale_carry:
    from jaccpot.runtime.target_points import bootstrap_target_force_scale
    fb_t, _ = bootstrap_target_force_scale(prov, topo, points, plan=plan)

@jax.jit
def force(x, m, pts, aux, fb_t):
    acc, aux, field = prov.step_with_targets(x, m, pts, plan, aux=aux,
                                             target_force_scale=fb_t)
    return acc, aux, field.acc, field.force_scale, field.ok
```

How it works (`jaccpot/runtime/target_points.py`):

- **Upward pass.** It is rerun on the topology's tree: the topology keeps locals,
  not multipoles.
- **Target groups.** The points are Morton-sorted into groups of `plan.group_size`.
- **Walk.** Each group tests every source node with the source walk's criterion:
  - the geometric opening angle with the kernel's separation floor; or
  - eq (16a) with the group's own threshold `adaptive_eps * min f_b` over its points
    (their f_b, never the sources'), with M2P's error term at the group's closest
    member.
  The walk runs in blocks of groups sized so the block's masks fit 256 MiB, and its
  accepted pairs go into FLAT (group, node) far and (group, leaf) near lists.
- **Far field.** M2P per point, for nodes that are accepted while every ancestor
  was rejected.
- **Near field.** The engine's softened kernel over the near leaves. A point on
  top of a source gets the kernel's finite value.
- **Evaluation.** Both run `plan.pair_chunk` pairs at a time and are scatter-added
  into the points. On a GPU the sums are therefore order-nondeterministic at
  round-off.

The `TargetPlan`'s capacities are TOTAL pair counts and compile-time constants:
points that move recompile nothing. An evaluation that needs more reports it
(`field.ok`, `field.needs`), and `plan.grown(needs)` is the re-plan.

Memory is the lists (8 B per pair), one walk block and one pair chunk. Measured as
compiled temporaries at N = 1e6 (CPU `memory_analysis`, p6, leaf 64):

- 0.37–0.45 GiB for 1e3–1e5 cluster stars on the galaxy's tree;
- 0.10–0.13 GiB for 1e6 galaxy points on a 1e3–1e5-star tree.

The first version gave every group the worst group's capacities and asked for
14.9 GiB at 1e6 points (see `production_2026-11.md`, ## HH).

`target_field(..., softening=eps)` (and the same in `plan_targets`) gives the field
of another pair softening at the points, with the walk's separation floor following
it. A source tree built with a small softening, so that its own walk stays
O(n log n), can then give the field of a larger one: a compact cluster's
back-reaction on heavy galaxy particles.

Measured against a float64 direct sum: 4000 sources, 700 points (inside, a clump, far
outside, on top of sources), leaf 16, p4, float32:

| criterion | target points | the source lane, same sources |
|---|---|---|
| geometric θ 0.6 | rel-L2 3.0e-4 | 2.3e-3 |
| `dehnen_error` ε 1e-4 | 4.0e-5 | 1.9e-4 |

Not yet available (issue #302 stays open for these):

- gradients through the target walk;
- `dehnen_theta`;
- `mac_force_scale_floor` on the points;
- the solver facade's `target_points=`;
- the mesh;
- speed at large M × nodes: the walk is dense, O(groups × nodes) work (a frontier walk is
  future work; memory is bounded).

## The fp64 validation lane

`preset="large_n_gpu"` computes the force in float32 (the production lane). An explicit
`precision="fp64"` (or `working_dtype=jnp.float64`) selects the **validation lane**: the
same fused lane in float64, correct and selectable, with its time and memory recorded
but no budget (user decision D3). Nothing a caller does today changes: the preset still
defaults to float32.

- **A float32 state needs the summed drift, not a float64 state.** The energy drift a
  float32 state showed at small `dt` (the 2026-10-31 merger: 7x the float64 state's) was
  the drift's left-to-right rounding; summed (the default since A3), the float32 state
  conserves as the float64 state does at no memory cost (`docs/production.md`, "The drift
  order").
- **The state keeps its own dtype.** A float64 state under the float32 force works: the
  refresh casts positions and masses to float32, the force is cast up at the scatter, and
  the drift, kick, f_b and external field stay float64. Before S2 the tree-order carry
  (`JACCPOT_STRICT_CARRY_ORDER=tree`) rounded such a state to float32 at every step; it no
  longer does.
- **Every fused-lane Pallas kernel runs float64 natively** (A100, jax 0.11.2), so no kernel
  falls back to XLA: the walk (`soa` nodes), the COM radii table, the leaf P2M, the
  M2M/L2L and M2L CSR lanes, the particle-major L2P, the CSR near field's table and direct
  kernels. 23 native cases, the largest error 6.4e-15 of the reference
  (`tests/unit/operators/test_pallas_float64_sweep.py`).
- **Accuracy.** p = 12, theta 0.4, unsoftened, against a direct sum (CPU): 7.93e-10 in
  float64, 9.20e-6 in float32. Where the FMM is exact (theta 1e-3), float64 Verlet equals
  the float64 direct-sum Verlet to 1.11e-15 (float32 force: 1.43e-4). At production
  settings the truncation error dominates: 2e5, the S1 configuration on an A100, 7.7656e-4
  float64 against 7.7637e-4 float32; p8, theta 0.4: 6.434e-7 against 6.946e-7.
- **Cost.** At 2e6 (shared card, `bench/fused_memory_budget.py` defaults, no donation),
  state / force dtype: 32/32 508 B/particle, 64/32 632, 32/64 707, 64/64 820. The 8e6 and
  1e8 rows are in [`production_2026-10.md`](production_2026-10.md) (S2). The M2M/L2L
  cascade kernels' Triton compile grows steeply with the order in either dtype (140 s at
  p8; at p12 in float64 it had not finished after 12 minutes): validate at p12 with
  `JACCPOT_CASCADE_PALLAS=0`, which runs the cascades as XLA level loops.
- **Bench:** `bench/fused_memory_budget.py --state-dtype float64 --force-dtype float64`
  (both float32 by default).
