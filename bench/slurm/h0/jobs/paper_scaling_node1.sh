#!/bin/bash
# HoreKa job "paper_scaling_node1" (ESTIMATE ~5.5 h; one exclusive node, its four NVLink cards): the Jaccpot I
# paper's figures 08 and 09 as size LADDERS, measured by the library's scaling matrix (bench/multigpu_scaling_matrix.py:
# every row bench/multigpu_segment_gate.py in a fresh process, one process driving k cards, the fused mesh lane),
# its strong and weak tiers on 1 / 2 / 4 cards, then converted by bench/multigpu/from_matrix.py:
#   strong: the 25M disc + bulge and Plummer PAPER_STRONG_SIZES (each MAC of PAPER_SCALING_MACS; one card = the
#     one-device mesh AND the single-card lane, "solo"). At the top (1.9e8) the one-device mesh runs out of
#     device memory on a 40 GB card (the single-card lane holds it): that failure is recorded, not hidden, and
#     the solo row then reads the smallest card count's dump (the matrix's docstring);
#   weak: Plummer PAPER_WEAK_PER_CARD per card (the first MAC), up to near the mesh's per-card ceiling.
# Artifacts: $OUT/results/multigpu/{strong,weak}_scaling.json (+ the matrix under $OUT/matrix).
# shellcheck source=_prologue.sh
source "$H0_JACCPOT/bench/slurm/h0/jobs/_prologue.sh"
# shellcheck source=_paper.sh
source "$H0_JACCPOT/bench/slurm/h0/jobs/_paper.sh"
h0_need_preflight scaling
# strong top: 1.9e8 = the one-card forward ceiling of a 40 GB A100 (the single-card lane; ~200-280 B/particle);
# a k-card mesh holds ~k x 6-7e7 (the next line)
PAPER_STRONG_MAX_N=${PAPER_STRONG_MAX_N:-1.9e8}
# weak top: the mesh's per-card ceiling on 40 GB is ~6-7e7 (jobs/scaling_a.sh's memory tier climbs to 7e7, the
# extrapolated ~6.9e7 explicit-capacity ceiling; jobs/m3_node4.sh: 1.25e8 per card is past it)
PAPER_WEAK_MAX_PER_CARD=${PAPER_WEAK_MAX_PER_CARD:-6e7}
PAPER_STRONG_SIZES=${PAPER_STRONG_SIZES:-disc:2.5e7,plummer:1e7,plummer:6e7,plummer:$PAPER_STRONG_MAX_N}
PAPER_WEAK_PER_CARD=${PAPER_WEAK_PER_CARD:-4e6,1.6e7,$PAPER_WEAK_MAX_PER_CARD}
PAPER_SCALING_CARDS=${PAPER_SCALING_CARDS:-1,2,4}
PAPER_SCALING_MACS=${PAPER_SCALING_MACS:-dehnen_error,dehnen}
M_ARGS=(--out-dir "$OUT/matrix" --tiers strong,weak --macs "$PAPER_SCALING_MACS" --disc-ic "$DISC_IC"
  --strong-sizes "$PAPER_STRONG_SIZES" --weak-per-card "$PAPER_WEAK_PER_CARD" --card-counts "$PAPER_SCALING_CARDS")
if [ "${SMOKE:-}" = 1 ]; then
  # every row at 2048 (the matrix's --smoke-n); one row per distinct argument pattern, two forced host devices
  M_ARGS+=(--smoke-n 2048 --max-cards 2)
  export MATRIX_ROWS=${MATRIX_ROWS:-'^(strong_P1e7_de_(1c|solo|2c)|weak_P1.6e7pc_(1c|2c))$'}
fi
[ -n "${MATRIX_ROWS:-}" ] && M_ARGS+=(--rows "$MATRIX_ROWS")
nvidia-smi topo -m > "$OUT/topology.txt" 2>&1 || true

# the matrix skips the rows it holds already (a resubmission, or a raised ladder, continues): always run it
rm -f "$OUT/steps/matrix.done"
paper_step matrix "$H0_PY" bench/multigpu_scaling_matrix.py "${M_ARGS[@]}"
paper_matrix_failures "$OUT/matrix"
# the paper artifacts (always rebuilt from what the matrix holds; invalid points are kept with their reasons)
rm -f "$OUT/steps/from_matrix.done"
paper_step from_matrix "$H0_PY" -m bench.multigpu.from_matrix --matrix-dir "$OUT/matrix" --tiers strong,weak \
  --strong-out "$PAPER_RES/multigpu/strong_scaling.json" --weak-out "$PAPER_RES/multigpu/weak_scaling.json"
h0_done
