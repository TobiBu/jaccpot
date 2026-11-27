# The HoreKa bundle: one checkout, one setup, every timing job

This directory is THE HoreKa guide. One checkout of jaccpot `main`, one `setup_env.sh`, one
`submit_all.sh` runs every timing job the multi-node accuracy plan
(`~/.claude/plans/multinode-accuracy-dev-plan.md`) and the production plan owe to HoreKa, on dedicated
nodes with the exact local software pins. Track H0 built it (2026-11-04, single-node baseline); track H1
(2026-11-10) moved it to the mains of 2026-11-10 and folded in every other HoreKa job (the per-track
directories `bench/slurm/{m1,m2g,mesc,a3,a4}/` and the stand-alone `bench/slurm/*.sbatch` now run as jobs of
this bundle). Waves 6-8 added jobs hh, hh3 (hybrid Hermite clusters at 1e8) and m3_node1/4 (sharded checkpoints);
track H2 (2026-11-25) moved the bundle to the mains of 2026-11-25, audited every job against them, added the
wave-8 jobs hh4a (adaptive internal steps) and hh4c (the clusters on the mesh) and re-verified it end to end
(`docs/production_2026-11.md` `## H2`). Nothing has run on HoreKa yet. Timings come only from HoreKa; the local
cards are for functional and accuracy work.

## What you run

On the **development machine** (once; the data is not in any repo):

```bash
cd ~/jaccpot            # any checkout of main
bash bench/slurm/h0/stage_data.sh USER@horeka.scc.kit.edu:/path/to/H0_ROOT            # 12.4 GB, everything
# or: bash bench/slurm/h0/stage_data.sh --no-big USER@...:/path/to/H0_ROOT            # 575 MB; jobs escaper,
#     mesc_node1/2 and a1 then skip (they need the 1e8 Sgr IC / the two 1e8 restarts under data/big/)
```

On a **HoreKa login node**:

```bash
git clone git@github.com:TobiBu/jaccpot.git && cd jaccpot     # main
ws_allocate h0 60 && ws_find h0                 # a workspace for H0_ROOT (~30 GB with the big data)
$EDITOR bench/slurm/h0/site.env                 # H0_ACCOUNT, H0_ROOT (and H0_MODULES if no python3.12),
                                                # or export H0_ACCOUNT / H0_ROOT in the shell instead
bash bench/slurm/h0/setup_env.sh                # once: venv, pinned siblings, harness, data check (~5 min)
bash bench/slurm/h0/submit_all.sh --list        # the job table
bash bench/slurm/h0/submit_all.sh --dry-run     # look at the sbatch commands and the worst-case node-hours
bash bench/slurm/h0/submit_all.sh               # the default set: preflight first, the rest afterok on it
bash bench/slurm/h0/collect.sh                  # after the jobs: one tarball + SUMMARY.md
```

A subset: `submit_all.sh --only preflight,pins,scaling_a` (the preflight is always added). The A4 accuracy suite
is not in the default set (it needs `A4_AGAMA_PY`, a python with agama, in `bench/slurm/a4/site.env`, and its
own budget, below): `submit_all.sh --only a4` or `--all`. Options for it go through `A4_ARGS`
(e.g. `A4_ARGS="--tier 1card"`). If a job runs out of time or fails, resubmit into the same run: rows already
written are skipped.

```bash
H0_RUN_ID=<run id> bash bench/slurm/h0/submit_all.sh --only scaling_b
```

**Send back** `$H0_ROOT/h0-results-<run id>.tar.gz` from `collect.sh`: every job's JSON rows, logs, provenance
headers, compare verdicts and summaries, a4's included, without position dumps, `.npy` / `.npz` arrays or
profiler traces (`H0_COLLECT_TRACES=1` adds those). A few MB. Its `SUMMARY.md` is the readable part.

## The software

| what | where it comes from |
| --- | --- |
| Python packages | `requirements.txt`: the local venv's exact pins (jax / jaxlib / CUDA-12 plugin + pjrt 0.11.2, the `nvidia-*` 12.9 wheels, numpy 2.5.3, ...), installed `--no-deps` into a plain `python -m venv` (no `--system-site-packages`: that once resolved the CUDA plugin to another environment's `.so`); `setup_env.sh` checks every version and that the plugin is the venv's. Unchanged by H1 and H2 (every sibling main's `pyproject.toml` is satisfied) |
| jaccpot | this checkout (main) |
| yggdrax, nornax, mimirax | cloned at the commits in `pins.env` (the mains of 2026-11-25: yggdrax 24de6c3, nornax e9097126, mimirax 339c041d; one nornax for every job), imported through `PYTHONPATH` (no editable installs, so an A-B arm is a path swap) |
| yggdrax before #104 | `src/yggdrax-pre104`: yggdrax main with `yggdrax/_cell_partition.py` from aaf8d6d (the only change to that file since is #104: the arm isolates its extra cummax) |
| Odisseo | cloned at `pins.env`'s `jaccpot-integration` commit a0e8848, for job a4's IC tool only (`tools/a4_galaxy_ics.py`); nothing imports it |
| Odisseo's bench harness | `harness/benchmark_multigpu/{common,codes}` (vendored; the ICs, the fp64 direct sum, the contention monitor the benches import) |
| the data | `stage_data.sh` from the development machine, checked against `data.sha256` (below) |

No CUDA module: jax's wheels bring their CUDA libraries, `ptxas` and NCCL; a loaded CUDA module can shadow them.
The node needs an NVIDIA driver new enough for CUDA 12.9 (the preflight runs a GPU op). Every job sets the
production flag `--xla_gpu_experimental_enable_fusion_autotuner=false` and no persistent compilation cache (a
warm cache changes a process's peak memory, i.e. the B/p rows). After a `git pull` that changed `pins.env`,
rerun `setup_env.sh` (it moves the clones).

**The data** (`stage_data.sh`, one step for every job):

| file under `$H0_ROOT/data/` | size | read by |
| --- | --- | --- |
| `disk_bulge_25m.npz` (the 25M disc + bulge IC) | 573 MB | pins (L3), scaling_*, s1b, grad, mgrad, a1 (err rows), preflight |
| `reference/*.npy` (fp64 direct sums of the harness) | 2 MB | pins (L3), the matrices' accuracy columns |
| `big/sgr_light_1e8_noclip.npz` (the 1e8 light-Sgr merger, UNCLIPPED, A2) | 2.8 GB | escaper, mesc_node1/2 |
| `big/bar_restart_3.npz` (the 1e8 bar disc at step 30: the #487 stall) | 4.4 GB | a1 |
| `big/merger_restart_136.npz` (the 1.06e8 merger at t 1.36) | 4.7 GB | a1 |

Jobs m1_*, m2g_*, auto and forward draw their ICs themselves (seeded); a4 generates its galaxy ICs (agama, its
IC job on the CPU partition) into `$H0_ROOT/a4/ics` once.

## The jobs

Every job takes **exclusive** nodes of `H0_PARTITION` (4x A100-40GB, NVLink), all of their host memory and its
own `--time`. The `preflight` job runs first; the others start `afterok` on it (`H0_SERIAL=1`: also one after
the other). Each job writes `provenance.json` first (commits and status of every checkout, package versions,
the CUDA plugin's path, host, CPU, GPU model / driver / clocks / NVLink topology, the environment) and a `DONE`
file last; a job whose staged data is missing writes `SKIPPED` and ends at once. Jobs with several tasks per
node start their multi-process steps with `srun` inside the allocation (one process per GPU, every task sees
the node's four cards and jax gives task `l` card `l`: M2G's launch pattern); their single-process steps run in
the batch step.

| job | nodes x tasks | what it measures | rows | expected wall | `--time` |
| --- | --- | --- | --- | --- | --- |
| `preflight` | 1 x 4 | the environment (4 GPUs, the venv's plugin, a GPU op, srun), then one tiny row (2e5) of every entry point below (24 entries, one per job family, the four `paper_*` ones included; the multi-process ones as srun steps; hh4c's mesh over the node's four cards in one process); a broken entry is recorded in `preflight/status/` and its job exits at once | 24 entries | 50-80 min | 2:00 |
| `pins` | 1 x 1 | **L1** (8e6 clipped Plummer step), **L2** (1e8 step), **L3** (25M disc + bulge step + force rel-L2) on one card (`bench/dce_pins.py`), an **A-vs-A control**, and yggdrax **#104's extra cummax at 1e8** (L2 on main (A) vs the pre-#104 partition (B), A B A B A); `dce_pins compare` verdicts | 9 records | ~1.3 h | 3:00 |
| `auto` | 1 x 1 | `cell_min_level="auto"` vs the galaxy preset's level 8 on mimirax's S10 bench (`seg_<N>_auto_adj` / `seg_<N>_adj`, `pre_<N>_fc1_auto` / `pre_<N>_fc1`) at 1e5, 1e6, 1e7, each pair A B B A | 24 | ~1.5 h | 3:00 |
| `s1b` | 1 x 1 | S1b's particle-major L2P, Mosaic GPU vs Triton-Pallas (`s1b_mosaic_l2p.sbatch`): 2e6 and 2.5e7 disc, 1e8 Plummer | 3 sizes x 3 kernels | ~1 h | 2:00 |
| `grad` | 1 x 1 | S9's gradient timings (`grad_rollout_timing.sbatch`): S8's force gradient at 8e6 / 2.5e7 / 1e8, the rollout gradient (step / nested / offload) vs its forward at 8e6, 2.5e7 (T = 1, 16) and 1e8 (T = 1, 4, 16) | 33 | 4-5 h | 9:00 |
| `scaling_a` | 1 x 1 | the #480 matrix (`multigpu_scaling.sbatch`): **strong** (25M disc + bulge, Plummer 8e6, both MACs, 1 / 2 / 4 cards, the single-card lane beside the one-device mesh), **weak** (4e6 per card), **memory** per card up to the **4-card ceiling** (1e7 ... 7e7 per card; stops at the first failure) | ~26 | ~3.5 h | 8:00 |
| `scaling_mp` | 1 x 4 | the matrix's **mp tier** (new, H1): the production multi-GPU path as **N processes x 1 GPU** (`jaccpot.distributed.multiprocess`) next to **1 process x N GPUs**, same bench (`multiprocess_gate.py run`, the production runner, migration on), 1 / 2 / 4 cards: Plummer 8e6 and the 25M disc + bulge (both MACs), Plummer 4e6 per card; interleaved sp / mp, 2 repetitions; the mp / sp step ratio per row | 50 | ~3 h | 6:00 |
| `scaling_b` | 1 x 1 | the #480 matrix's migration on / off tier: 2 and 4 cards, Plummer 8e6 / 1.6e7, disc 2e6 / 8e6 / 25M, both MACs, 2 interleaved repetitions | 64 | ~6.5 h | 12:00 |
| `forward` | 1 x 1 | forward mode round 2 (`forward_mode_timing.sbatch`): jvp, jacfwd K = 1/2/4/8, directions per pass, tangent groups g = 1/2/4, value_and_grad, the per-seam tangents-per-program sweep at 2.5e7; forward / jvp / jacfwd at 1e8; the satellite Jacobian demonstrator (T = 200 at 2.5e7 and 1e8). Decides the default g / tpp | 21 | 8-10 h | 16:00 |
| `mgrad` | 1 x 1 | WP-G's multi-GPU reverse gradients (`multigpu_grad.sbatch`): weak (2e5-1.6e7 per card on solo / 1 / 2 / 4), strong, memory (to the 4-card ceiling), check (accuracy vs the single card and fp64) | 51 | ~7.5 h | 12:00 |
| `escaper` | 1 x 1 | ESC's escaper cost at 1e8 on ONE card (`escaper_timing.sbatch`): the unclipped Sgr IC with escapers on / off / on-but-none-escape / energy every 10th edge, both MACs; preallocated BFC (ESC: 1e8 on one card needs it) | 8 | 1.5-2 h | 4:00 |
| `a1` | 1 x 1 | A1's dehnen_error stall (`a1_dehnen_error_stall.sbatch`): the 1e8 bar disc from its step-30 restart (10 steps) and the 1.06e8 merger (5 steps) with the fix (today's default), the force-scale floor and the geometric MAC at theta 0.7; the err rows (8e6 / 2.5e7 / 1e8, floor off / on) | 12 | ~2-2.5 h | 6:00 |
| `a3` | 1 x 1 | A3's summed drift (the default) vs the legacy order (`a3/position_precision_timing.sbatch`): the runner at 1e8 and 2.6e5, both MACs, A-B-A-B; A3's gate 3 (summed within +10 % at 1e8) | 16 | ~2 h | 4:00 |
| `hh` | 1 x 1 | HH2a's `target_points` at production scale (`hh/target_points_timing.sbatch`): the galaxy `step` at 1e8 (base) vs `step_with_targets` with 1e4 / 1e5 / 1e6 cluster stars as targets (frontier walk; per-point M2P and per-group local far fields), both MACs; the cluster's back-reaction at all 1e8 galaxy points (`evaluate_back_reaction`, both far fields) and the full `target_points` back-reaction at 1e7 (comparison); the device peak per row | 17 | 1.5-2 h | 3:00 |
| `hh3` | 1 x 1 | HH3a's many clusters at production scale (`hh/hybrid_clusters_timing.sbatch`, nornax's `FusedClustersForce`): the galaxy step at 1e8 (base) vs the whole slow evaluation with K = 10 x 1e4 and 150 x 1e3 clusters (galaxy -> all stars in one target plan, the grouped back-reaction at all 1e8 rows, the coupling `fmm` vs `none`); the grouped back-reaction alone; the coupling alone at 150 x 1e3 / 1e4; the device peak and compile temporaries per row | 9 | 2-3 h | 4:00 |
| `hh4a` | 1 x 1 | HH4a's adaptive (Aarseth) internal steps (`hh/hybrid_clusters_runs.sbatch WHAT=share`, `bench/hybrid_clusters_runs.py share`, HH4a item 4): the O(K M^2) internal direct sum's share of a slow step through `FusedClustersForce`, fixed `n_sub` 16 vs adaptive (eta 0.02), at M = 1e3 (K 1, 10) / 1e4 / 1e5 with a 1e6 galaxy (HH4a's local rows) and M = 1e5 / 150 x 1e3 with a 1e8 galaxy; `coupling="fmm"` vs `"none"` with one 1e5-star cluster (HH4a: fmm cost ~60 s per slow step there). Per row: slow force, internal derivatives, both flows and a whole step of each scheme (median of 3), internal pairs, the shares, the device peak | 8 | 2-3 h | 5:00 |
| `hh4c` | 1 x 1 | HH4c's clusters on the mesh (`hh/hybrid_clusters_runs.sbatch WHAT=mesh`, `bench/hybrid_clusters_runs.py mesh`): ONE process over 1 / 2 / 4 cards (`ProductionRunner(mesh=)` + nornax's `MeshClustersRunnerScheme`), 3 segments x 5 steps with stripping, cross + coupling fmm, HH4c's GPU-gate system scaled up: the single-card `ClustersRunnerScheme` and the 1-device mesh at 1e7 + 10 x 1e4, strong (1e7 on 2 / 4 cards), weak (1e7 per card on 2 / 4), the production 1e8 + 150 x 1e3 on 4 and 2 cards (2.5e7 / 5e7 per card) and 2e8 on 4 (5e7 per card: a ceiling probe, a failure is recorded). Per row: every edge (stripped, re-plans, owners, rows per device, drifts), the start's wall (the force's prepare + the start force), the first segment's wall (its compiles), the steady step, each card's peak | 9 | 3-4 h | 7:00 |
| `m1_node1` | 1 x 4 | M1: momentum of the multi-GPU runner, local vs cross part (`m1/node1.sbatch`): 1 GPU at 1e7 (the yardstick), 4 x 1 GPU at 1e7 (both MACs) and 1e8 | 5 | ~1 h | 2:00 |
| `m1_node2` | 2 x 4 | M1 over two nodes: 8 x 1 GPU at 1e7 (both MACs) and 1e8 | 3 | ~45 min | 1:30 |
| `m2g_node1` | 1 x 4 | M2G (`m2g/node1.sbatch`): 4 processes x 1 GPU vs 1 x 4 at 8e6, both MACs, A-vs-A, per-task binding, deterministic arms; collectives probe; bitwise compares + timing | 14 steps | ~2 h | 3:30 |
| `m2g_node2` | 2 x 4 | M2G over two nodes: 8 x 1 GPU (both MACs, A-vs-A), collectives at 8, the #398 barrier probe across nodes | 6 steps | ~1 h | 2:00 |
| `mesc_node1` | 1 x 4 | MESC (`mesc/node1.sbatch`): escapers on the mesh, the full unclipped 1e8 Sgr IC as 4 x 1 GPU vs the clipped control, both MACs + energy every 10th edge | 5 | 1.5-2 h | 3:00 |
| `mesc_node2` | 2 x 4 | MESC over two nodes: 8 x 1 GPU, both MACs, on / off | 4 | ~1.25 h | 2:30 |
| `m3_node1` | 1 x 4 | M3's sharded checkpoints (`bench/m3_checkpoint_io.py`, `bench/slurm/m3/README.md`): a 1e8 Plummer written by 4 x 1 GPU twice (the second replaces the first); restored on the same 4 processes, on 1 process x 4 GPUs (same count: bitwise), elastically on 2 x 1 GPU and on 1 GPU, each with one continued segment; the walltime-chaining mechanics (a run stopped by its deadline, continued from its last checkpoint). Per rank: write / restore seconds, shard and disk bytes, peak host RSS, device peak | 7 steps | ~1 h | 2:00 |
| `m3_node4` | 4 x 4 | M3 at **1e9**: written by 16 x 1 GPU (6.25e7 per card), restored on the same 16 and elastically on 12 (3 nodes) and 8 (2 nodes, 1.25e8 per card: past the mesh's per-card ceiling on 40 GB, recorded either way) | 4 steps | ~1 h | 2:00 |
| `a4` | arrays | the A4 accuracy suite (delegated to `bench/slurm/a4/submit.sh`, its README has the ladders): an IC job (CPU partition, agama), one job array per ladder and tier (1-card tier: one A100 per rung; node tier: one exclusive node per rung), the summary; afterok the preflight | 53 + 21 rungs | see below | per ladder |

The per-track READMEs (`bench/slurm/{m1,m2g,mesc,a4,m3}/README.md`) say what each arm measures and what to look
for; their scripts are what these jobs run. The six `paper_*` jobs (the Jaccpot I paper's figures) are not in the
default set: `submit_all.sh --paper` (section "Jaccpot I paper jobs" below).

## The node-hour budget

**The default set: ~70.5 node-hours expected, at most ~136 if every job hit its limit** (`submit_all.sh
--dry-run` prints the worst case for what it would submit). The expected walls come from the same rows on the
local shared A100s and from each job's own estimate (compile and setup dominate the multi-GPU rows: 2-10 min
each); HoreKa's dedicated cards should be faster, not slower. Per job, expected (worst): forward 9 (16), mgrad
7.5 (12), scaling_b 6.5 (12), grad 4.5 (9), scaling_a 3.5 (8), scaling_mp 3 (6), a1 2.5 (6), a3 2 (4), hh 1.75 (3), hh3 2.5 (4), hh4a 2.5 (5), hh4c 3.5 (7), m2g 4
(7.5), mesc 4.25 (8), m1 2.5 (5), escaper 1.75 (4), auto 1.5 (3), pins 1.3 (3), s1b 1 (2), preflight 1 (2), m3 5 (10: m3_node4 is four nodes).

**A4 on top** (`--only a4`): the 1-card tier ~60-80 GPU-hours = 15-20 node-hours (charged per GPU), the node tier
~25-40 node-hours expected, ~200 at worst (its README: run `A4_ARGS="--tier 1card"` first; in the node tier
`disc_n`, `merger_n`, `bar_n` first).

**What to drop first** (each line keeps what the next decisions need):

1. `scaling_b` (6.5): the migration on / off tier repeats track T's question on NVLink;
2. `s1b` (1): the Mosaic question is settled (keep Triton; S1b);
3. `grad` (4.5): S9's timings, informative, no pending decision;
4. `mgrad`'s memory tier (`TIERS=weak,strong,check`; the job has no switch: resubmit `--only mgrad` with
   `TIERS` exported) and `forward`'s 1e8 rows;
5. `hh4c`'s ceiling probe and `hh4a`'s 1e8 rows (`ROWS` exported for one `--only hh4c` / `--only hh4a` call,
   e.g. `ROWS='_1e7_|_1e8_K150' ` for hh4c: `ROWS` reaches every job of that call through `--export=ALL`).

**If the budget must be cut, submit in two waves** (track H2's recommendation, 2026-11-25). M4 (the LET exchange)
and M5 (the multi-node bring-up) wait on the multi-process and multi-node numbers, so they go first:

1. **The multi-node core, ~21 node-hours expected (41 at worst, `--dry-run`):**
   `--only pins,scaling_mp,m1_node1,m1_node2,m2g_node1,m2g_node2,mesc_node1,mesc_node2,m3_node1,m3_node4`
   (the sanity row, N processes x 1 GPU vs 1 x N, the cross-domain cost on 4 and 8 cards, the multi-node
   bring-up and the #398 barrier probe across nodes, escapers on the mesh, sharded I/O at 1e8 and 1e9);
2. **then the rest** of the default set, resubmitted into the same run (`H0_RUN_ID=<run id>`), dropping from the
   list above as needed.

The older single-node core (~25 node-hours) still answers the single-node questions:
`--only scaling_a,scaling_mp,m2g_node1,m2g_node2,a3,forward,auto,pins`

## Jaccpot I paper jobs

The paper (`jaccpot-paper-i`, REBASE_PLAN step B) is measured on THIS bundle's checkout (the latest main, TB
2026-11-27), and its sizes are **ladders** probed up to the largest N a card, a node or the allocation holds, not
fixed points: a rung that does not fit is recorded as a failed (invalid) point, not hidden. Six jobs, all outside
the default set:

```bash
bash bench/slurm/h0/submit_all.sh --paper --dry-run   # the six + the preflight; worst-case node-hours
bash bench/slurm/h0/submit_all.sh --paper             # submit them (afterok the preflight)
bash bench/slurm/h0/submit_all.sh --only paper_card_fwd,paper_scaling_node1   # a subset
PAPER_MAX_N=4e8 bash bench/slurm/h0/submit_all.sh --only paper_card_fwd       # a knob (exported to the job)
```

Every paper job runs each bench in its own process (`jobs/_paper.sh` `paper_step`: one log per step in
`<job>/logs/`, a FAILED line when a step fails, the job goes on; a resubmission into the same run skips the steps
that finished) and writes the bench's artifact under `<job>/results/` in the layout of `bench/results/`. The
single-card jobs take the node's first card (the others idle: a timing needs a free card and a quiet host) and
pass `--gpu-select none` (the node is exclusive, SLURM sets the cards; autocvd is for shared machines).

| job | nodes x tasks | figures (bench) | ladders (defaults) | expected wall (ESTIMATE) | `--time` |
| --- | --- | --- | --- | --- | --- |
| `paper_card_fwd` | 1 x 1 | fig04 `scaling/wallclock`, fig05 `scaling/interaction_counts`, fig06 `scaling/stage_breakdown`, capacity `scaling/capacity` (one N per process), fig03 `validation/mac_comparison` (25M disc + bulge, eps and theta sweeps), fig07 `scaling/gpu_vs_cpu_speedup` (this card, then the node's CPU, then `--pair`) | 1e4, 3e4 ... 1e8, 1.9e8 (fig04/05); 1e6, 2.5e7, 1e8 (fig06); 1e6 ... 1.9e8 (capacity, then merged); 1e4-1e6 (fig07; CPU arm to 1.3e5) | ~5 h | 10:00 |
| `paper_card_grad` | 1 x 1 | fig12 `differentiability/autodiff_overhead` (fp32, step + fixed-topology arms + jvp; one N per process), fig13 `differentiability/grad_correctness` (fp64, N 4096), fig16 `payoff_static/gradient_cost_vs_nparams` (fp64) | fig12 1e5, 3e5 ... 3e7, 1e8; fig16 1024 ... 3.4e7, 1e8 (P = 3N to 3e8) | ~5.5 h | 12:00 |
| `paper_card_payoff` | 1 x 1 | figs 17-18 `payoff_static/reconstruction_runs` (the full sweep, 240 iterations), fig19 `payoff_static/topology_switching` | 16384, 131072 (17-18); 4096, 32768, 262144 (19): the benches' paper runs | ~6 h | 12:00 |
| `paper_mgpu_node1` | 1 x 1 (one process drives k cards) | fig11 `multigpu/load_balance`, fig10 `multigpu/comm_overhead` (2, 4 cards), fig12's mesh point (`autodiff_overhead --mode mesh`, 2, 4 cards), fig20 `payoff_static/multigpu_scaling` (1, 2, 4 cards, one count per process, each with `distributed_caps_probe`'s `--caps`, + the ceiling arm; merged) | 4e6 per card (10, 11); 3e7, 1e8 (12 mesh); fit N 262144, ceiling 2^20 ... 2^26 (20) | ~5 h | 10:00 |
| `paper_scaling_node1` | 1 x 1 | figs 08, 09: the matrix's strong and weak tiers (`multigpu_scaling_matrix.py --strong-sizes / --weak-per-card`), then `bench/multigpu/from_matrix.py` | strong: disc 2.5e7, Plummer 1e7, 6e7, 1.9e8 (both MACs; 1 card = one-device mesh + solo), weak 4e6, 1.6e7, 6e7 per card; 1, 2, 4 cards (41 rows) | ~5.5 h | 12:00 |
| `paper_scaling_mn` | 4 x 4 (`PAPER_MN_NODES`) | multi-node points of figs 08, 09: the matrix's mp tier (`multiprocess_gate.py run`, the production runner; N processes x 1 GPU over up to 4 nodes, next to one process on k <= 4 cards), then `from_matrix.py` | strong Plummer 2.5e8 (from 4 cards), 1e9 (16 cards); weak 1.6e7, 6e7 per card; 1, 2, 4, 8, 16 cards; `dehnen_error`, 1 repetition (19 rows) | ~4 h | 8:00 |

**Node-hours, ESTIMATES** (nobody has run these on HoreKa; the walls come from the local per-row costs of the
same benches, compile-dominated at small N): expected ~43 (fwd 5, grad 5.5, payoff 6, mgpu 5, scaling_node1 5.5,
scaling_mn 16 = 4 nodes x 4 h), at most 90 with the preflight if every job hit its `--time`
(`submit_all.sh --paper --dry-run`). `paper_scaling_mn`'s 1-, 2- and 4-card rows hold all four nodes while they use
one: `PAPER_MN_CARDS=8,16` keeps only the multi-node rows (~1.75 h, ~7 node-hours), the 1-4 card mp points then
come from the default set's `scaling_mp` (Plummer 8e6 / 4e6 per card) or a second, one-node submission
(`PAPER_MN_NODES=1 PAPER_MN_CARDS=1,2,4`). The three single-card jobs each hold a whole 4-card node for one card
(the bundle's rule: exclusive nodes, a quiet host); that is ~16 of the ~43 node-hours.

**The ladders' tops are environment variables** (exported through `--export=ALL`), each defaulting to what a
40 GB A100 holds:

| variable | default | why that value |
| --- | --- | --- |
| `PAPER_MAX_N` | 1.9e8 | one card's forward ceiling (the production tables' row; ~200-280 B/particle at the step's device peak). H100-94GB / H200-141GB: ~4e8 / ~6e8 |
| `PAPER_MIN_N`, `PAPER_STAGE_N`, `PAPER_CAPACITY_MIN_N`, `PAPER_FIG03_N`, `PAPER_FIG07_N`, `PAPER_FIG07_CPU_MAX_N` | 1e4; 1e6,2.5e7,1e8; 1e6; 25e6; 1e4,1e5,1e6; 131072 | the ladder's bottom, fig06's points (capped at `PAPER_MAX_N`), capacity's fit range, the reference row's 25M disc, fig07's rows and its interpreted CPU arm's cap |
| `PAPER_GRAD_MAX_N` | 1e8 | the one-card gradient ceiling: ~150 B/particle of temporaries on top of the forward (S8: 149.4 B/p at 1e8) |
| `PAPER_FIG16_MAX_N` | 1e8 | fig16 is fp64; the bench's own ladder top (P = 3e8); 2e8 and 3e8 are on its list for larger cards |
| `PAPER_FIG17_N`, `PAPER_FIG19_N` | 16384,131072; 4096,32768,262144 | the benches' paper runs; REBASE_PLAN's "larger N" for 17-18 is `PAPER_FIG17_N=131072,1048576` (the docstring's way) |
| `PAPER_MGPU_PER_CARD`, `PAPER_MGPU_CARDS` | 4000000; 2,4 | figs 10-11 at the weak tier's per-card N |
| `PAPER_MESH_GRAD_N`, `PAPER_MESH_GRAD_CARDS` | 3e7,1e8; 2,4 | 1e8 is the paper's mesh point; at 2 cards it is 5e7 per card of gradient (~325 B/particle): a failure there is recorded |
| `PAPER_FIG20_N`, `PAPER_FIG20_CARDS`, `PAPER_FIG20_CEILING` | 262144; 1,2,4; 1048576,4194304,16777216,67108864 | the bench's fit N; 8 cards would need two nodes, which the one-process mesh cannot drive; the ceiling arm records where it fails (out of memory = the ceiling) |
| `PAPER_STRONG_MAX_N` | 1.9e8 | the single-card lane's ceiling; the one-device mesh fails there (recorded) and the solo row reads the smallest card count's dump |
| `PAPER_WEAK_MAX_PER_CARD` | 6e7 | the mesh's per-card ceiling on 40 GB, ~6-7e7 (scaling_a's memory tier climbs to the extrapolated 6.9e7; m3_node4: 1.25e8 per card is past it) |
| `PAPER_STRONG_SIZES`, `PAPER_WEAK_PER_CARD`, `PAPER_SCALING_CARDS`, `PAPER_SCALING_MACS` | the table above | the whole lists (`ic:N[@K]`: from K cards up) |
| `PAPER_MN_STRONG_MAX_N` | 1e9 | 16 x 6.25e7, the per-card ceiling on all 16 cards; with more nodes raise it with them |
| `PAPER_MN_WEAK_MAX_PER_CARD` | 6e7 | the same per-card ceiling |
| `PAPER_MN_NODES`, `PAPER_MN_CARDS`, `PAPER_MN_STRONG`, `PAPER_MN_WEAK_PER_CARD`, `PAPER_MN_MACS`, `PAPER_MN_REPS`, `PAPER_MN_ROW_TIMEOUT` | 4; 1,2,4,8,16; plummer:2.5e8@4,plummer:1e9@16; 1.6e7,6e7; dehnen_error; 1; 10800 | the allocation (16 cards at 4 nodes; more nodes: raise `PAPER_MN_NODES` and add 32, 64 to the cards) |

Host memory at 1e9: every process of the mp tier draws the WHOLE Plummer IC (~200 B/particle at the draw's peak,
measured) and keeps its range, so four processes of a node drawing 1e9 at once would need ~800 GB. The matrix
therefore passes `--serial-ic` to mp rows of 4e8 particles and more (a node's processes draw one at a time; 1e9
then takes ~4 x 3.5 min) and `--no-save` to rows of 1e8 and more (no first-repeat gather, no ~40 GB of `.npy`).

**The artifacts** (`collect.sh` gathers every paper job's `results/` into `RUN/paper_results/`, in the layout of
`bench/results/`, inside the tarball):

| artifact (`paper_results/` = `bench/results/`) | job | figure |
| --- | --- | --- |
| `scaling/wallclock_vs_n.json`, `scaling/interaction_counts.json`, `scaling/stage_breakdown.json` | paper_card_fwd | 04, 05, 06 |
| `scaling/capacity_n<N>.json` (one per N) and `scaling/capacity.json` (`capacity.py --merge-from`: the largest-N fit over all of them) | paper_card_fwd | 04b (`fig_04b_capacity` reads `scaling/capacity*.json`, keyed on N) |
| `validation/mac_comparison.json` | paper_card_fwd | 03 |
| `scaling/per_step_gpu.json`, `scaling/per_step_cpu.json`, `scaling/gpu_vs_cpu.json` | paper_card_fwd | 07 (a table row) |
| `differentiability/autodiff_overhead_n<N>.json` (one per N) | paper_card_grad | 12 (the notebook merges every `autodiff_overhead*.json`) |
| `differentiability/grad_correctness.json` | paper_card_grad | 13 |
| `density_reconstruction/gradient_cost_vs_nparams.json` | paper_card_grad | 16 |
| `density_reconstruction/reconstruction_runs.json`, `density_reconstruction/topology_switching.json` | paper_card_payoff | 17-18, 19 |
| `multigpu/load_balance.json`, `multigpu/comm_overhead.json` | paper_mgpu_node1 | 11, 10 |
| `differentiability/autodiff_overhead_mesh_<k>c_n<N>.json` | paper_mgpu_node1 | 12's mesh point |
| `density_reconstruction/multigpu_scaling.json` (merged; per count `multigpu_scaling_<k>c.json`, `distributed_caps_probe_<k>.json`) | paper_mgpu_node1 | 20 |
| `multigpu/strong_scaling.json`, `multigpu/weak_scaling.json` | paper_scaling_node1 | 08, 09 |
| `multigpu/strong_scaling_mn.json`, `multigpu/weak_scaling_mn.json` (mp records: `lane` `mesh_runner`, `launch` sp / mp, `ranks`, `nodes`, `series` `<IC><N>_<mac>_<sp\|mp>`) | paper_scaling_mn | 08, 09's multi-node points (the notebooks read every `multigpu/strong_scaling*.json` / `weak_scaling*.json`, keyed on interconnect, series, lane, cards) |

On the development machine, after unpacking the tarball, either point the notebooks at it
(`JACCPOT_PAPER_RESULTS_ROOT=<run id>/paper_results`, read by `examples/jaccpot_paper/common/jsonio`) or copy it
into the paper branch's checkout (`cp -R <run id>/paper_results/. bench/results/`; `export_to_paper_repo.py` and
the notebooks read `bench/results/` by default; the paths are `build_notebooks.py`'s). A point is plottable only
when its record says `valid` (a failed rung, a contended card or a CPU smoke is kept with its `invalid_reasons`).

The CPU smoke covers them (`SMOKE=1 ... submit_all.sh --only paper_card_fwd`, one job at a time): each runs its
benches' own CPU smokes (`tests/unit/test_bench_smoke.py`'s arguments, the bundle's smoke shim inert for the
single-card benches), the matrices at 2048 particles (`paper_scaling_mn` as two-"node" steps of one CPU device
each, through `local_srun.py`, including a `--serial-ic` row). Measured on an M1 laptop (2026-11-27, CPU smoke):
fwd ~7 min, grad ~5 min, payoff ~5 min, scaling_node1 ~8 min, mgpu ~1.9 h (the 2-device mesh gradient of fig12
compiles for ~90 min on XLA:CPU). The two-process mp row did not finish on that laptop: gloo bound the
hostname's DHCP address and the first cross-process all-gather timed out (30 min), with and without
`--serial-ic`; the serial draw's turn files were written and both processes entered the runner. Run that smoke on a
Linux host (as H2 did for `scaling_mp`).

## Reading `SUMMARY.md`

1. **Provenance and job status**: one line per job (status done / skipped / INCOMPLETE / not run, node, GPU,
   driver, jax, the four commits). An `INCOMPLETE` job ran out of time or failed: its log is
   `logs/h0-<job>-<id>.out`. Then the preflight's entry verdicts.
2. **Pins**: every L record; the A-vs-A spread (expect <= 0.3 %, as locally); the #104 cost at 1e8 (A mean vs B
   mean; it matters only beyond the A-vs-A spread; `dce_pins`' own envelope is max(3 %, 2x the spread)); **7.**
   the sanity row: HoreKa's L pins over the local ones (`local_reference.json`, refreshed by H2 at these pins).
   B/p and L3's rel-L2 must agree to the digits shown (the same program on the same IC); the walls are a
   ratio (different cards: SXM vs PCIe, and the local cards are shared).
3. **Scaling**: strong-scaling speed-ups, weak efficiency, B/p and GiB per card per memory row, the first memory
   row that failed (the 4-card ceiling lies below it), migration on / off ratios.
4. **Grad** and **S1b**: the benches' own summaries. **auto**: per N and program, level 8 vs auto and their
   ratio (< 1: auto is faster); whether auto regresses anywhere at 1e5-1e7 decides it as the galaxy preset's
   default (a pending user decision).
5. **8. The jobs folded in by H1**: scaling_mp's table (sp and mp rows, the mp / sp step ratio), forward's and
   mgrad's own summaries, the escaper / a1 / a3 rows, the M1 / M2G / MESC jobs' `SUMMARY.md`, a4's
   `SUMMARY-horeka-*.md`.
6. **9. The jobs added since H1**: the rows of hh, hh3, hh4a and hh4c as tables (hh4a: the internal shares
   fixed vs adaptive; hh4c: the start's and the first segment's walls, the steady step per card count, the stripped stars, each
   card's peak) and M3's `SUMMARY.md` for m3_node1 / m3_node4.
7. **10. The Jaccpot I paper jobs**: per paper job, the steps done and not done; every artifact under
   `paper_results/` with its valid-record count.

`rows.jsonl` has one JSON object per row with its job's provenance; the lead compares those with the local
numbers.

## Checking the bundle without a node

```bash
bash bench/slurm/h0/submit_all.sh --dry-run          # the sbatch commands
SMOKE=1 bash bench/slurm/h0/submit_all.sh            # every job's commands on the CPU at N = 2048
```

`SMOKE=1` runs each job script locally, one after the other, with the same arguments at a tiny N (`SMOKE_N` /
`DCE_PINS_SMOKE_N` / `SMOKE_N_PER_GPU`, the matrices' `--smoke-n`, a tiny random subsample of the Sgr IC
(`tiny_ic.py`) and a tiny runner restart for A1; reps cut where they only repeat a row, one row per distinct
argument pattern where a row costs a gradient compile), on forced CPU devices, through
`smoke_site/sitecustomize.py` (the fused lane on the CPU as jaccpot's lane goldens run it). The multi-process
jobs run their steps at two processes on gloo: `smoke_bin/srun` (`local_srun.py`) starts a step's tasks as
local processes with a SLURM step's variables, so jax's own SLURM detection joins them (one-node jobs with 2
"GPUs" per node, two-node jobs with 1). Locally it runs with `H0_LOCAL_ENV=bench/slurm/h0/local_smoke.env`.

It checks arguments and plumbing, not numbers, and it is slow: every Pallas kernel runs in interpret mode, so a
forward row costs minutes and a gradient row 20-60 min of XLA:CPU compile at up to ~50 GB of host memory
(`H0_SMOKE_INTERPRET=all`, set by the gradient jobs). The rollout-gradient `step` / `nested` / 1e8 `offload`
rows and forward's `vgrad` do not finish on XLA:CPU (50-156 GB compiles, track H0): the GPU preflight runs them at
2e5 before any node-hours. Run it sequentially (the default; `--only <jobs>` runs a subset): in parallel, the
gradient compiles were OOM-killed and an XLA:CPU collective timed out under the load.

The local GPU preflight (functional only: the local cards are shared, no timing claims) runs `jobs/preflight.sh`
through `on-free-card` with `H0_LOCAL_SRUN=1` (the same local `srun`), the one-card entries on one card and the
multi-process entries on two (`H0_GPUS_PER_NODE=2`, `H0_PREFLIGHT_ONLY=...`). Tracks H0 and H1 record their runs
in their reports and in `docs/production_2026-11.md`.

## Files

| file | role |
| --- | --- |
| `site.env` | every site-specific value (account, partition, workspace, modules, python) |
| `pins.env`, `requirements.txt`, `data.sha256` | the exact sibling commits, Python packages, data |
| `setup_env.sh` | builds `$H0_ROOT` once (rerun after `pins.env` changed) |
| `stage_data.sh` | copies the data from the development machine (`--no-big`: the small part) |
| `env.sh` | the run environment every job sources (`h0_paths`, `h0_provenance`, the data paths) |
| `submit_all.sh` | submits the jobs (`--list`, `--dry-run`, `--only`, `--all`, `H0_SERIAL`, `H0_RUN_ID`, `SMOKE=1`) |
| `jobs/*.sh` | the job scripts (`_prologue.sh`: environment, provenance, the preflight gate, the data check; `_paper.sh`: the paper jobs' steps, ladders and results layout) |
| `collect.sh`, `summarize.py` | the tarball, `paper_results/` and `SUMMARY.md` / `rows.jsonl` |
| `provenance.py` | the provenance header |
| `local_reference.json` | the local single-card L pins the sanity row compares with |
| `harness/` | the vendored Odisseo bench harness |
| `local_srun.py`, `smoke_bin/srun` | a SLURM step as local processes (the CPU smoke, the local GPU preflight) |
| `tiny_ic.py` | a tiny random subsample of the Sgr IC (smoke, preflight) |
| `smoke_site/`, `local_smoke.env` | the CPU smoke |

The old entry points: `bench/slurm/{m1,m2g,mesc}/submit.sh` forward to `submit_all.sh --only <track>_node1,<track>_node2`
(the preflight runs first); `bench/slurm/a4/submit.sh` still works on its own and is what job a4 calls; the
stand-alone `bench/slurm/*.sbatch` and `bench/slurm/a3/*.sbatch` still run as they did (each says which bundle job
runs it).
