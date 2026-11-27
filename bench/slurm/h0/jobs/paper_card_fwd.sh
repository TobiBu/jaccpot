#!/bin/bash
# HoreKa job "paper_card_fwd" (ESTIMATE ~5 h; one exclusive node, ONE card): the Jaccpot I paper's single-card
# forward figures on the fused lane (preset="galaxy", REBASE_PLAN D3), every bench in its own process on the
# node's first card (the others idle: a timing needs a free card and a quiet host):
#   fig04 wallclock and fig05 interaction_counts over the log ladder PAPER_MIN_N ... PAPER_MAX_N;
#   fig06 stage_breakdown at PAPER_STAGE_N (profiler trace, CUDA graphs off: see its docstring);
#   capacity (bytes per particle, largest N per card) ONE N PER PROCESS along the ladder from PAPER_CAPACITY_MIN_N,
#     (the device peak is a per-process high-water mark: bench/scaling/capacity.py), then merged
#     (capacity.py --merge-from: scaling/capacity.json, the largest-N fit over all of them);
#   fig03 mac_comparison on the 25M disc + bulge (DISC_IC, the staged data every scaling job reads);
#   fig07's per-device rows: this card, then the node's CPU (kernels interpreted, PAPER_FIG07_CPU_MAX_N), and the pair.
# Artifacts: $OUT/results/{scaling,validation}/*.json (README "Jaccpot I paper jobs").
# shellcheck source=_prologue.sh
source "$H0_JACCPOT/bench/slurm/h0/jobs/_prologue.sh"
# shellcheck source=_paper.sh
source "$H0_JACCPOT/bench/slurm/h0/jobs/_paper.sh"
h0_need_preflight paper_card
# The ladder's top: 1.9e8 is the forward ceiling of ONE 40 GB A100 (the production tables' ceiling row; the
# step's device peak is ~200-280 B/particle). An H100-94GB / H200-141GB card holds ~2.3x / ~3.4x as many: raise
# it there (e.g. PAPER_MAX_N=4e8 / 6e8; the ladder gains its 3e8 rung).
PAPER_MAX_N=${PAPER_MAX_N:-1.9e8}
PAPER_MIN_N=${PAPER_MIN_N:-1e4}
PAPER_STAGE_N=${PAPER_STAGE_N:-1e6,2.5e7,1e8}
PAPER_CAPACITY_MIN_N=${PAPER_CAPACITY_MIN_N:-1e6}
PAPER_FIG03_N=${PAPER_FIG03_N:-25e6}
PAPER_FIG07_N=${PAPER_FIG07_N:-1e4,1e5,1e6}
# the CPU arm runs the Pallas kernels in interpret mode: seconds per call at 4096, minutes at 1e5
PAPER_FIG07_CPU_MAX_N=${PAPER_FIG07_CPU_MAX_N:-131072}
LADDER=$(paper_ladder "$PAPER_MIN_N" "$PAPER_MAX_N")
STAGE_N=$(paper_upto "$PAPER_STAGE_N" "$PAPER_MAX_N")
CAPACITY_N=$(paper_upto "$LADDER" "$PAPER_MAX_N" | tr ',' '\n' | awk -v lo="$PAPER_CAPACITY_MIN_N" '$1 + 0 >= lo * 0.999')
FIG03_N=$PAPER_FIG03_N
FIG07_N=$PAPER_FIG07_N
# the paper runs: the benches' own defaults (repeats, warm-ups, accuracy targets) unless set here (every
# argument array starts with COMMON: never empty, which bash < 4.4 refuses under set -u)
COMMON=(--seed 0 --gpu-select none)
W_ARGS=("${COMMON[@]}") C_ARGS=("${COMMON[@]}") S_ARGS=("${COMMON[@]}") K_ARGS=("${COMMON[@]}") P_ARGS=("${COMMON[@]}")
M_ARGS=("${COMMON[@]}" --eps 1e-3,3e-4,1e-4,3e-5,1e-5 --theta 0.5,0.6,0.7,0.8,0.9)
if [ "${SMOKE:-}" = 1 ]; then
  # tests/unit/test_bench_smoke.py's arguments (the CPU routes, interpreted kernels; seconds to minutes per row)
  LADDER=2048,4096 STAGE_N=2048 CAPACITY_N="2048" FIG03_N=2048 FIG07_N=2048 PAPER_FIG07_CPU_MAX_N=4096
  W_ARGS+=(--repeats 1 --warmup 0 --direct-max-n 4096 --accuracy-max-n 4096 --accuracy-targets 256 --fit-min-n 0)
  C_ARGS+=(--fit-min-n 0)
  S_ARGS+=(--repeats 1 --warmup 0 --trace-calls 1)
  K_ARGS+=(--fit-min-n 0 --no-grad)
  M_ARGS=("${COMMON[@]}" --eps 1e-3,1e-4 --theta 0.6,0.8 --repeats 1 --warmup 0 --accuracy-targets 256)
  P_ARGS+=(--repeats 1 --warmup 0)
fi
echo "ladder $LADDER; stage $STAGE_N; capacity $(echo $CAPACITY_N); fig03 $FIG03_N on ${DISC_IC:-?}; fig07 $FIG07_N"
export CUDA_VISIBLE_DEVICES=$FIRST_CARD

paper_step fig04_wallclock "${PB[@]}" bench.scaling.wallclock --n "$LADDER" "${W_ARGS[@]}" \
  --json-out "$PAPER_RES/scaling/wallclock_vs_n.json"
paper_step fig05_interaction_counts "${PB[@]}" bench.scaling.interaction_counts --n "$LADDER" "${C_ARGS[@]}" \
  --json-out "$PAPER_RES/scaling/interaction_counts.json"
paper_step fig06_stage_breakdown "${PB[@]}" bench.scaling.stage_breakdown --n "$STAGE_N" "${S_ARGS[@]}" \
  --trace-dir "$OUT/traces/stage_breakdown" --json-out "$PAPER_RES/scaling/stage_breakdown.json"
for n in $CAPACITY_N; do
  paper_step "capacity_n$n" "${PB[@]}" bench.scaling.capacity --n "$n" "${K_ARGS[@]}" \
    --json-out "$PAPER_RES/scaling/capacity_n$n.json"
done
# the per-process files merged (measures nothing; refuses mixed devices / card sizes) and the largest N per card
# fitted over all of them: scaling/capacity.json, which fig_04b_capacity reads beside the per-N files
rm -f "$OUT/steps/capacity_merge.done"   # always re-merged from what is there
paper_step capacity_merge "${PB[@]}" bench.scaling.capacity --merge-from "$PAPER_RES/scaling/capacity_n*.json" \
  --json-out "$PAPER_RES/scaling/capacity.json"
if [ -s "${DISC_IC:-}" ]; then
  paper_step fig03_mac_comparison "${PB[@]}" bench.validation.mac_comparison --n "$FIG03_N" --ic-npz "$DISC_IC" \
    "${M_ARGS[@]}" --json-out "$PAPER_RES/validation/mac_comparison.json"
else
  echo "    FAILED fig03_mac_comparison: no disc IC at '${DISC_IC:-}' (bench/slurm/h0/stage_data.sh)"
fi
paper_step fig07_gpu "${PB[@]}" bench.scaling.gpu_vs_cpu_speedup --n "$FIG07_N" "${P_ARGS[@]}" \
  --json-out "$PAPER_RES/scaling/per_step_gpu.json"
paper_step fig07_cpu env JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= "${PB[@]}" bench.scaling.gpu_vs_cpu_speedup \
  --n "$FIG07_N" --cpu-max-n "$PAPER_FIG07_CPU_MAX_N" "${P_ARGS[@]}" \
  --json-out "$PAPER_RES/scaling/per_step_cpu.json"
if [ "${SMOKE:-}" = 1 ]; then
  # both arms ran on the CPU here: --pair refuses a "gpu" run that is not one, by design
  echo "--- fig07_pair: skipped in the smoke (both arms on the CPU)"
else
  paper_step fig07_pair "$H0_PY" -m bench.scaling.gpu_vs_cpu_speedup --pair "$PAPER_RES/scaling/per_step_gpu.json" \
    "$PAPER_RES/scaling/per_step_cpu.json" --json-out "$PAPER_RES/scaling/gpu_vs_cpu.json"
fi
h0_done
