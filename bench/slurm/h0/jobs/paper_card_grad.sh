#!/bin/bash
# HoreKa job "paper_card_grad" (ESTIMATE ~5.5 h; one exclusive node, ONE card): the Jaccpot I paper's single-card
# gradient figures, every bench in its own process on the node's first card:
#   fig12 autodiff_overhead (gradient / forward cost on the fused lane, fp32, both arms + jvp) ONE N PER PROCESS
#     (its device peak is a per-process high-water mark) over the ladder 1e5 ... PAPER_GRAD_MAX_N;
#   fig13 grad_correctness: autodiff vs finite differences and vs the exact fp64 gradient, in fp64 at its own
#     small N (a correctness figure: N = 4096, the bench's default);
#   fig16 gradient_cost_vs_nparams: the headline, fp64, its ladder to N = PAPER_FIG16_MAX_N (P = 3 N parameters;
#     the bench stops at the first failing N and records it).
# Artifacts: $OUT/results/{differentiability,density_reconstruction}/*.json (README "Jaccpot I paper jobs").
# shellcheck source=_prologue.sh
source "$H0_JACCPOT/bench/slurm/h0/jobs/_prologue.sh"
# shellcheck source=_paper.sh
source "$H0_JACCPOT/bench/slurm/h0/jobs/_paper.sh"
h0_need_preflight paper_grad
# 1e8 on one 40 GB A100: the gradient's temporaries are ~150 B/particle on top of the ~175 B/particle forward
# (docs/production_2026-10.md, S8: 149.4 B/p at 1e8), so 1e8 is the one-card gradient ceiling there; raise it on
# larger cards (H100-94GB / H200-141GB: ~2e8 / ~3e8).
PAPER_GRAD_MAX_N=${PAPER_GRAD_MAX_N:-1e8}
PAPER_GRAD_MIN_N=${PAPER_GRAD_MIN_N:-1e5}
# fig16 is fp64 (twice the bytes of fig12's fp32): its own top, the bench's default ladder's last rung
PAPER_FIG16_MAX_N=${PAPER_FIG16_MAX_N:-1e8}
FIG16_LADDER="1024,4096,16384,65536,262144,1048576,4194304,16777216,33554432,100000000,200000000,300000000"
GRAD_N=$(paper_ladder "$PAPER_GRAD_MIN_N" "$PAPER_GRAD_MAX_N" | tr ',' ' ')
FIG16_N=$(paper_upto "$FIG16_LADDER" "$PAPER_FIG16_MAX_N")
COMMON=(--seed 0 --gpu-select none)
A_ARGS=("${COMMON[@]}" --jvp) G_ARGS=("${COMMON[@]}") F_ARGS=("${COMMON[@]}")
if [ "${SMOKE:-}" = 1 ]; then
  # tests/unit/test_bench_smoke.py's and the benches' own CPU smokes: p2 (an interpret-mode p6 reverse compiles
  # for ~40 min), one N each; still minutes of XLA:CPU compile per gradient program
  GRAD_N=512 FIG16_N=256
  A_ARGS=("${COMMON[@]}" --order 2 --reps 2 --dtype float64 --arms step)
  G_ARGS+=(--n 512 --thetas 0.6 --eps "" --order 2 --orders 2 --wrt positions --fd-samples 3 --full-samples 1)
  F_ARGS+=(--tracers 32 --order 3 --leaf-size 16 --repeats 2 --warmup 1)
fi
echo "fig12 N: $GRAD_N; fig16 N: $FIG16_N"
export CUDA_VISIBLE_DEVICES=$FIRST_CARD

for n in $GRAD_N; do
  paper_step "fig12_autodiff_n$n" "${PB[@]}" bench.differentiability.autodiff_overhead --n "$n" "${A_ARGS[@]}" \
    --json-out "$PAPER_RES/differentiability/autodiff_overhead_n$n.json"
done
paper_step fig13_grad_correctness "${PB[@]}" bench.differentiability.grad_correctness "${G_ARGS[@]}" \
  --json-out "$PAPER_RES/differentiability/grad_correctness.json"
paper_step fig16_gradient_cost "${PB[@]}" bench.payoff_static.gradient_cost_vs_nparams --n "$FIG16_N" \
  "${F_ARGS[@]}" --json-out "$PAPER_RES/density_reconstruction/gradient_cost_vs_nparams.json"
h0_done
