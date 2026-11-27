#!/bin/bash
# HoreKa job "paper_card_payoff" (ESTIMATE ~6 h; one exclusive node, ONE card): the Jaccpot I paper's section 7
# single-card figures on the fused lane (--lane fused, fp64, the geometric MAC: the benches' defaults), each in
# its own process on the node's first card, at the sizes their docstrings call the paper runs:
#   figs 17-18 reconstruction_runs (the full sweep: parameterisation x initial guess x N x noise x softening x
#     perturber, 240 iterations; N = PAPER_FIG17_N, its first entry the reference point);
#   fig19 topology_switching (switch rates vs cadence and step size, loss jumps, FD within an epoch;
#     N = PAPER_FIG19_N).
# Artifacts: $OUT/results/density_reconstruction/{reconstruction_runs,topology_switching}.json.
# shellcheck source=_prologue.sh
source "$H0_JACCPOT/bench/slurm/h0/jobs/_prologue.sh"
# shellcheck source=_paper.sh
source "$H0_JACCPOT/bench/slurm/h0/jobs/_paper.sh"
h0_need_preflight paper_payoff
# the benches' own paper sizes (their --n defaults); REBASE_PLAN asks for "larger N" for 17-18: the docstring's
# way is PAPER_FIG17_N=131072,1048576 (moves the whole sweep up, keeps one N-axis point below it)
PAPER_FIG17_N=${PAPER_FIG17_N:-16384,131072}
PAPER_FIG19_N=${PAPER_FIG19_N:-4096,32768,262144}
COMMON=(--seed 0 --gpu-select none)
R_ARGS=("${COMMON[@]}" --n "$PAPER_FIG17_N") T_ARGS=("${COMMON[@]}" --n "$PAPER_FIG19_N")
if [ "${SMOKE:-}" = 1 ]; then
  # the benches' docstring CPU smokes (the fused CPU route: ~10-20 s per prepare)
  R_ARGS=("${COMMON[@]}" --n 128 --tracers 32 --iterations 3 --order 3 --leaf-size 16 --cases smoke --softenings 1e-2
    --noise-fractions 0.0 --perturbers lmc_like)
  T_ARGS=("${COMMON[@]}" --n 192 --tracers 64 --iterations 6 --cadences 1,2 --order 3 --leaf-size 16 --learning-rates 1e-3
    --fd-samples 2)
fi
export CUDA_VISIBLE_DEVICES=$FIRST_CARD

paper_step fig17_18_reconstruction "${PB[@]}" bench.payoff_static.reconstruction_runs "${R_ARGS[@]}" \
  --json-out "$PAPER_RES/density_reconstruction/reconstruction_runs.json"
paper_step fig19_topology_switching "${PB[@]}" bench.payoff_static.topology_switching "${T_ARGS[@]}" \
  --json-out "$PAPER_RES/density_reconstruction/topology_switching.json"
h0_done
