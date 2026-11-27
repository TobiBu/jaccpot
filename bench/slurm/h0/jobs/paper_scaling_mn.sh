#!/bin/bash
# HoreKa job "paper_scaling_mn" (ESTIMATE ~4 h on FOUR nodes = 16 cards, ~16 node-hours; with PAPER_MN_CARDS=8,16
# ~1.75 h, ~7 node-hours): the Jaccpot I paper's multi-node points, the scaling matrix's mp tier
# (bench/multigpu_scaling_matrix.py --tiers mp: bench/multiprocess_gate.py run, the PRODUCTION runner,
# ProductionRunner(mesh=MeshRunConfig), migration on) as N processes x 1 GPU over up to all the allocation's nodes
# (a step above one node's cards: srun --nodes=ceil(k/4) --ntasks=k --ntasks-per-node=4 --gres=gpu:4, as
# jobs/m3_node4.sh), next to one process driving k <= 4 cards (sp) where that exists; card counts PAPER_MN_CARDS:
#   strong: Plummer PAPER_MN_STRONG (fixed N; "N@K" = from K cards up: the first count at ~6.25e7 per card);
#   weak: Plummer PAPER_MN_WEAK_PER_CARD per card (the first MAC).
# Then bench/multigpu/from_matrix.py: the mp records (keyed by launch, ranks, nodes) into
# $OUT/results/multigpu/{strong,weak}_scaling_mn.json.
# Host memory: every process draws the WHOLE Plummer IC (~200 B/particle at its peak) and keeps its range, so rows
# of 4e8 and more draw one process per node at a time (--serial-ic: 1e9 then takes ~4 x 3.5 min) and rows of 1e8
# and more save no arrays (--no-save; bench/multigpu_scaling_matrix.py MP_SERIAL_IC_N / MP_NO_SAVE_N).
# shellcheck source=_prologue.sh
source "$H0_JACCPOT/bench/slurm/h0/jobs/_prologue.sh"
# shellcheck source=_paper.sh
source "$H0_JACCPOT/bench/slurm/h0/jobs/_paper.sh"
h0_need_preflight scaling_mp
GPN=${H0_GPUS_PER_NODE:-4}
NODES=${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-4}}
# strong top: 1e9 = 16 x 6.25e7, the mesh's per-card ceiling on a 40 GB card (~6-7e7: jobs/m3_node4.sh, the
# memory tier of jobs/scaling_a.sh); with more nodes (H0 accounts allow? README) raise it with the node count
PAPER_MN_STRONG_MAX_N=${PAPER_MN_STRONG_MAX_N:-1e9}
# weak top: the same per-card ceiling
PAPER_MN_WEAK_MAX_PER_CARD=${PAPER_MN_WEAK_MAX_PER_CARD:-6e7}
PAPER_MN_STRONG=${PAPER_MN_STRONG:-plummer:2.5e8@4,plummer:$PAPER_MN_STRONG_MAX_N@16}
PAPER_MN_WEAK_PER_CARD=${PAPER_MN_WEAK_PER_CARD:-1.6e7,$PAPER_MN_WEAK_MAX_PER_CARD}
PAPER_MN_CARDS=${PAPER_MN_CARDS:-1,2,4,8,16}
PAPER_MN_MACS=${PAPER_MN_MACS:-dehnen_error}
PAPER_MN_REPS=${PAPER_MN_REPS:-1}
# a row's srun step: compile + 2 repeats, and at 1e9 the serial draw (~15 min): 3 h before it is killed
PAPER_MN_ROW_TIMEOUT=${PAPER_MN_ROW_TIMEOUT:-10800}
M_ARGS=(--out-dir "$OUT/matrix" --tiers mp --reps "$PAPER_MN_REPS" --macs "$PAPER_MN_MACS" --disc-ic "$DISC_IC"
  --mp-strong-sizes "$PAPER_MN_STRONG" --mp-weak-per-card "$PAPER_MN_WEAK_PER_CARD" --mp-card-counts "$PAPER_MN_CARDS"
  --nodes "$NODES" --gpus-per-node "$GPN" --timeout "$PAPER_MN_ROW_TIMEOUT")
if [ "${SMOKE:-}" = 1 ]; then
  # every row at 2048 on gloo (bench/slurm/h0/local_srun.py; the smoke's four "nodes" have one "GPU" each): the
  # one-process row, and a two-"node" mp row of a 1e9 size, which takes the serial draw and --no-save
  M_ARGS+=(--smoke-n 2048 --mp-strong-sizes "plummer:1e9@2")
  export MATRIX_ROWS=${MATRIX_ROWS:-'^mp_(P1.6e7pc_de_1c_sp|P1e9_de_2c_mp)_a$'}
fi
[ -n "${MATRIX_ROWS:-}" ] && M_ARGS+=(--rows "$MATRIX_ROWS")
echo "nodes $NODES x $GPN cards; cards $PAPER_MN_CARDS; strong $PAPER_MN_STRONG; weak $PAPER_MN_WEAK_PER_CARD per card"
nvidia-smi topo -m > "$OUT/topology.txt" 2>&1 || true

rm -f "$OUT/steps/matrix.done"   # the matrix skips the rows it holds already: always run it
paper_step matrix "$H0_PY" bench/multigpu_scaling_matrix.py "${M_ARGS[@]}"
paper_matrix_failures "$OUT/matrix"
rm -f "$OUT/steps/from_matrix.done"
paper_step from_matrix "$H0_PY" -m bench.multigpu.from_matrix --matrix-dir "$OUT/matrix" --tiers mp \
  --strong-out "$PAPER_RES/multigpu/strong_scaling_mn.json" --weak-out "$PAPER_RES/multigpu/weak_scaling_mn.json"
h0_done
