#!/bin/bash
# HoreKa bundle: copy THIS bundle's jaccpot to HoreKa from the DEVELOPMENT MACHINE (run it here, not on HoreKa):
# HoreKa wants code synced with rsync, not cloned or edited on its login nodes. A fresh clone of the GitHub repo
# at REF (default: origin/main), .git included (the jobs' provenance.json records its commit and status),
# rsynced to DEST/jaccpot with .gitignore honoured; site.local.env (the account and the workspace, untracked)
# goes along when this checkout has one, and an existing one on HoreKa is never deleted.
#
#   bash bench/slurm/h0/stage_code.sh hk2-x86:/path/to/H0_ROOT            # origin/main
#   bash bench/slurm/h0/stage_code.sh hk2-x86:/path/to/H0_ROOT <commit>   # another commit or branch
#
# The sibling repos (yggdrax, nornax, mimirax, Odisseo at pins.env's commits) and the pip packages are fetched
# by setup_env.sh's job on HoreKa (its compute nodes reach GitHub and PyPI); the data by stage_data.sh.
set -euo pipefail
H0_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[ $# -ge 1 ] || { sed -n '2,12p' "$0"; exit 2; }
DEST=${1%/}
REF=${2:-origin/main}
URL=${H0_JACCPOT_URL:-https://github.com/TobiBu/jaccpot.git}

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git clone --quiet "$URL" "$tmp/jaccpot"
git -C "$tmp/jaccpot" checkout --quiet --detach "$REF"
echo "stage_code: jaccpot $(git -C "$tmp/jaccpot" log -1 --format='%h %cs %s') -> $DEST/jaccpot"
# ':- .gitignore': ignored files are neither sent nor deleted there. site.local.env is ignored too: sent first
# (an include ahead of the .gitignore rules) when this checkout has one, else protected there ('P')
local_rule=(--filter='P /bench/slurm/h0/site.local.env')
if [ -f "$H0_DIR/site.local.env" ]; then
  cp "$H0_DIR/site.local.env" "$tmp/jaccpot/bench/slurm/h0/site.local.env"
  local_rule=(--filter='+ /bench/slurm/h0/site.local.env')
fi
rsync -a --delete "${local_rule[@]}" --filter=':- .gitignore' --exclude='.venv/' --exclude='venv*/' \
  "$tmp/jaccpot/" "$DEST/jaccpot/"
echo "stage_code: done. On HoreKa: bash ${DEST#*:}/jaccpot/bench/slurm/h0/setup_env.sh --submit"
