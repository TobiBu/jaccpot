# HoreKa bundle: the Jaccpot I paper jobs' shared lines (sourced after _prologue.sh by jobs/paper_*.sh).
#
# Every paper bench writes its artifact (examples/jaccpot_paper/common/jsonio: config + meta + data) under
# $OUT/results/<the bench/results/ path the notebooks read>, e.g. $OUT/results/scaling/wallclock_vs_n.json;
# collect.sh gathers every paper job's results/ into $H0_RUN/paper_results/ (README "Jaccpot I paper jobs").
# shellcheck shell=bash
PAPER_RES=$OUT/results
mkdir -p "$PAPER_RES" "$OUT/logs" "$OUT/steps"

# paper_step NAME COMMAND...: one step of a paper job. Its output goes to $OUT/logs/NAME.log; a step that
# finished before (a resubmission into the same run, H0_RUN_ID=...) is skipped; a failed step is a FAILED line
# (submit_all.sh's smoke counts them; collect.sh keeps the log) and the job goes on to its next step.
paper_step() {
  local name=$1 start=$SECONDS rc=0
  shift
  if [ -f "$OUT/steps/$name.done" ]; then
    echo "--- $name: done before, skipped"
    return 0
  fi
  echo "--- $name: $*"
  "$@" > "$OUT/logs/$name.log" 2>&1 || rc=$?
  if [ "$rc" = 0 ]; then
    echo "$((SECONDS - start)) s" > "$OUT/steps/$name.done"
    echo "    ok in $((SECONDS - start)) s"
  else
    echo "    FAILED $name rc=$rc in $((SECONDS - start)) s (log $OUT/logs/$name.log)"
  fi
}

# paper_ladder MIN MAX: a log ladder 1, 3 per decade from MIN up to (not including) MAX, then MAX itself,
# comma separated in the benches' float notation (paper_ladder 1e4 1.9e8 -> 1e4,3e4,...,1e8,1.9e8)
paper_ladder() {
  awk -v lo="$1" -v hi="$2" 'BEGIN {
    out = ""; d = lo + 0
    while (d < hi * 0.999) {
      split("1 3", m, " ")
      for (i = 1; i <= 2; i++) { v = d * m[i]; if (v >= lo * 0.999 && v < hi * 0.999) out = out sprintf("%g,", v) }
      d *= 10
    }
    printf "%s%g\n", out, hi + 0 }' | sed 's/e+0*/e/g'
}

# paper_upto LIST MAX: the items of LIST (comma separated) at most MAX
paper_upto() {
  echo "$1" | tr ',' '\n' | awk -v hi="$2" 'NF && $1 + 0 <= hi * 1.0001' | paste -sd, -
}

# paper_cards K: the first K cards of this node (the single-process benches see only their own); empty on the CPU
paper_cards() {
  [ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { echo ""; return 0; }
  echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | head -n "$1" | paste -sd, -
}

# The CPU smoke (SMOKE=1): the single-card paper benches take their own CPU routes, exactly as
# tests/unit/test_bench_smoke.py runs them, so the bundle's smoke shim is made inert for them (H0_SMOKE_CPU=0);
# the mesh benches (comm_overhead, load_balance and the matrix's gate rows) keep it, as their drivers expect.
PB=("$H0_PY" -m)
if [ "${SMOKE:-}" = 1 ]; then
  PB=(env H0_SMOKE_CPU=0 "$H0_PY" -m)
fi

# paper_matrix_failures DIR: the matrix's rows whose process failed (a FAILED line: the CPU smoke's check; on a
# node an expected one, e.g. a ladder's top past a card count's memory, is recorded in the artifacts as invalid)
paper_matrix_failures() {
  local f bad=()
  for f in "$1"/*.smi.txt; do
    [ -f "$f" ] || continue
    grep -qE '"rc": ([1-9-]|"timeout")' "$f" && bad+=("$(basename "$f" .smi.txt)")
  done
  [ ${#bad[@]} = 0 ] || echo "    FAILED matrix rows (rc != 0; invalid points in the artifacts): ${bad[*]}"
}
