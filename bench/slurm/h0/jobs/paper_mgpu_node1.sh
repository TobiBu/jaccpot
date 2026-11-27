#!/bin/bash
# HoreKa job "paper_mgpu_node1" (ESTIMATE ~5 h; one exclusive node, its four NVLink cards, one process at a time
# driving k of them): the Jaccpot I paper's multi-GPU figures that are not the scaling matrix's (that is job
# paper_scaling_node1), on the fused mesh lane (preset="galaxy"):
#   fig11 load_balance: the per-device census from the mesh force's own needs, 2 and 4 cards, Plummer, uniform and
#     the 25M disc + bulge prefix, PAPER_MGPU_PER_CARD particles per card;
#   fig10 comm_overhead: collective vs compute device time per step (profiler trace + HLO dump), 2 and 4 cards;
#   fig12's mesh point: autodiff_overhead --mode mesh (WP-G, multigpu_grad_gate.py) on 2 and 4 cards at
#     PAPER_MESH_GRAD_N, one (cards, N) per process;
#   fig20 multigpu_scaling: the distributed fit on 1, 2 and 4 cards, ONE device count per process (the September
#     path deadlocked on a second mesh size), each with the explicit cross capacities distributed_caps_probe
#     prints for that count and N (its docstring: a timing run passes them), and the ceiling ladder
#     PAPER_FIG20_CEILING; then merged. 8 cards would need two nodes, which one process cannot drive.
# Replaces bench/multigpu/h0_paper_mgpu.sh (figs 10-11 only). Artifacts: $OUT/results/{multigpu,differentiability,
# density_reconstruction}/*.json (README "Jaccpot I paper jobs").
# shellcheck source=_prologue.sh
source "$H0_JACCPOT/bench/slurm/h0/jobs/_prologue.sh"
# shellcheck source=_paper.sh
source "$H0_JACCPOT/bench/slurm/h0/jobs/_paper.sh"
h0_need_preflight paper_mgpu
# figs 10-11 at the weak tier's 4e6 per card (the matrix's); the mesh's per-card ceiling on 40 GB is ~6-7e7
PAPER_MGPU_PER_CARD=${PAPER_MGPU_PER_CARD:-4000000}
PAPER_MGPU_CARDS=${PAPER_MGPU_CARDS:-2,4}
# fig12's mesh point: 1e8 is the paper's (autodiff_overhead's docstring); at 2 cards that is 5e7 per card of
# gradient (~325 B/particle forward + temporaries): a failure there is recorded, not hidden
PAPER_MESH_GRAD_N=${PAPER_MESH_GRAD_N:-3e7,1e8}
PAPER_MESH_GRAD_CARDS=${PAPER_MESH_GRAD_CARDS:-2,4}
# fig20: the fit's N (the bench's default), its device counts, and the ceiling ladder (sources, largest last;
# the sweep records where it fails: out of memory = the ceiling, a verdict failure = a capacity setting)
PAPER_FIG20_N=${PAPER_FIG20_N:-262144}
PAPER_FIG20_CARDS=${PAPER_FIG20_CARDS:-1,2,4}
PAPER_FIG20_CEILING=${PAPER_FIG20_CEILING:-1048576,4194304,16777216,67108864}
COMMON=(--seed 0 --gpu-select none)
LB_ARGS=("${COMMON[@]}" --segments 2 --steps 8) CO_ARGS=("${COMMON[@]}" --steps 8)
AM_ARGS=("${COMMON[@]}") MG_ARGS=("${COMMON[@]}" --ceiling-ladder "$PAPER_FIG20_CEILING")
CP_ARGS=("${COMMON[@]}")
PER=$PAPER_MGPU_PER_CARD MESH_N=$PAPER_MESH_GRAD_N FIG20_N=$PAPER_FIG20_N
DISTS=plummer,uniform
if [ -s "${DISC_IC:-}" ]; then DISTS=$DISTS,disc; LB_ARGS+=(--disc-ic "$DISC_IC"); fi
if [ "${SMOKE:-}" = 1 ]; then
  # the benches' own CPU smokes (tests/unit/test_bench_smoke.py, the docstrings): forced host devices, 2 cards
  PAPER_MGPU_CARDS=2 PAPER_MESH_GRAD_CARDS=2 PAPER_FIG20_CARDS=1,2 PER=512 MESH_N=2048 FIG20_N=128 DISTS=plummer
  LB_ARGS=("${COMMON[@]}" --mac dehnen --segments 0)
  CO_ARGS=("${COMMON[@]}" --mac dehnen --steps 1 --warm-segments 1 --time-segments 1 --trace-segments 1 --trace-force 0)
  AM_ARGS=("${COMMON[@]}" --distribution cube --softening 1e-2 --mac dehnen --theta 0.8 --order 2 --reps 2 --dtype float64)
  MG_ARGS=("${COMMON[@]}" --cpu-interpret --jit-within-epoch --tracers 32 --iterations 2 --rebuild-cadence 2
    --order 3 --leaf-size 16)
  CP_ARGS=("${COMMON[@]}" --cpu-interpret --tracers 32 --order 3 --leaf-size 16)
fi
echo "figs 10-11: $PER per card on $PAPER_MGPU_CARDS cards ($DISTS); fig12 mesh: N $MESH_N on $PAPER_MESH_GRAD_CARDS;" \
  "fig20: N $FIG20_N on $PAPER_FIG20_CARDS, ceiling $PAPER_FIG20_CEILING"

# figure 11, then 10: one process per (distribution, device count) point, spawned by the bench (its own subsets)
paper_step fig11_load_balance "$H0_PY" -m bench.multigpu.load_balance --ndevs "$PAPER_MGPU_CARDS" \
  --per-device-n "$PER" --distributions "$DISTS" "${LB_ARGS[@]}" --json-out "$PAPER_RES/multigpu/load_balance.json"
paper_step fig10_comm_overhead "$H0_PY" -m bench.multigpu.comm_overhead --ndevs "$PAPER_MGPU_CARDS" \
  --per-device-n "$PER" "${CO_ARGS[@]}" --keep-trace-dir "$OUT/traces/comm_overhead" \
  --json-out "$PAPER_RES/multigpu/comm_overhead.json"

# figure 12's mesh point: one (cards, N) per process, on the node's first k cards
for k in ${PAPER_MESH_GRAD_CARDS//,/ }; do
  for n in ${MESH_N//,/ }; do
    paper_step "fig12_mesh_${k}c_n$n" env CUDA_VISIBLE_DEVICES="$(paper_cards "$k")" "${PB[@]}" \
      bench.differentiability.autodiff_overhead --mode mesh --ndev "$k" --n "$n" "${AM_ARGS[@]}" \
      --json-out "$PAPER_RES/differentiability/autodiff_overhead_mesh_${k}c_n$n.json"
  done
done

# figure 20: per device count, the probe's caps (two cards or more: one device has no cross exchange), the fit
MERGE=()
for k in ${PAPER_FIG20_CARDS//,/ }; do
  cards=$(paper_cards "$k")
  caps=()
  if [ "$k" -gt 1 ]; then
    probe=$PAPER_RES/density_reconstruction/distributed_caps_probe_${k}.json
    paper_step "fig20_caps_probe_${k}c" env CUDA_VISIBLE_DEVICES="$cards" "${PB[@]}" \
      bench.payoff_static.distributed_caps_probe --device-count "$k" --n "$FIG20_N" "${CP_ARGS[@]}" --json-out "$probe"
    # the probe's data.suggested_caps[*].cli for this N (empty when it suggested none)
    cli=$("$H0_PY" -c 'import json, sys
d = json.load(open(sys.argv[1]))["data"]
w = int(float(sys.argv[2]))
print(next((s["cli"] for s in d.get("suggested_caps", []) if int(s["N"]) == w and s.get("cli")), ""))' \
      "$probe" "$FIG20_N" 2> /dev/null || true)
    if [ -n "$cli" ]; then
      caps=(--caps "$cli")
    else
      echo "    fig20 at $k cards: the probe suggested no caps; the fit runs on cross_caps=auto (prepare times then" \
        "include the sizing compiles: its record says caps {})"
    fi
  fi
  out=$PAPER_RES/density_reconstruction/multigpu_scaling_${k}c.json
  # caps=() is empty on one card: the ${caps[@]+...} form keeps bash < 4.4 quiet under set -u
  paper_step "fig20_fit_${k}c" env CUDA_VISIBLE_DEVICES="$cards" "${PB[@]}" bench.payoff_static.multigpu_scaling \
    --device-counts "$k" --n "$FIG20_N" "${MG_ARGS[@]}" ${caps[@]+"${caps[@]}"} --json-out "$out"
  [ -s "$out" ] && MERGE+=("$out")
done
if [ ${#MERGE[@]} -gt 0 ]; then
  rm -f "$OUT/steps/fig20_merge.done"   # always re-merged from what is there
  paper_step fig20_merge "$H0_PY" -m bench.payoff_static.multigpu_scaling \
    --merge-from "$(IFS=,; echo "${MERGE[*]}")" --json-out "$PAPER_RES/density_reconstruction/multigpu_scaling.json"
fi
h0_done
