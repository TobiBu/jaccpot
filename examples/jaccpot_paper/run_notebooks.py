"""Execute the figure notebooks in place, which is what writes the PDFs.

Executing rather than just rendering matters: a notebook whose stored output was
produced by an older artifact is a figure nobody can trust. This runs each one
against whatever is currently in ``results/`` and saves the executed copy, so the
committed notebook and its PDF always agree.

    python examples/jaccpot_paper/run_notebooks.py                # all
    python examples/jaccpot_paper/run_notebooks.py fig_01 fig_04  # a subset

Against another results tree (e.g. CPU-smoke artifacts), without touching the
committed notebooks or ``bench/results``::

    python examples/jaccpot_paper/run_notebooks.py \
        --results-root /tmp/nb_results --executed-dir /tmp/nb_executed

``--results-root`` sets ``JACCPOT_PAPER_RESULTS_ROOT`` for the kernels (see
``common/jsonio.py``), so artifacts are read from, and PDFs written to, that
tree; ``--executed-dir`` writes the executed copies there instead of in place.

A notebook whose artifact is missing is reported and skipped rather than failing
the whole run, so a partial set of benchmark results still regenerates the
figures it can.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys

import nbformat as nbf
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]


def run_one(path: pathlib.Path, out: pathlib.Path | None = None) -> tuple[bool, str]:
    out = out or path
    nb = nbf.read(str(path), as_version=4)
    client = NotebookClient(
        nb,
        timeout=1200,
        kernel_name="python3",
        # Run with the repo root as cwd so `results/` resolves the same way it
        # does for the bench scripts.
        resources={"metadata": {"path": str(REPO_ROOT)}},
    )
    try:
        client.execute()
    except CellExecutionError as exc:
        message = str(exc)
        nbf.write(nb, str(out))
        # Classify on the exception's own name, not on the message: the message
        # embeds the cell's source, which may itself mention FileNotFoundError.
        if getattr(exc, "ename", "") == "FileNotFoundError":
            return False, "artifact missing - run the bench script first"
        ename, evalue = getattr(exc, "ename", ""), getattr(exc, "evalue", "")
        if ename:
            return False, f"{ename}: {evalue}"[:200]
        return False, message.strip().splitlines()[-1][:200]
    except Exception as exc:  # pragma: no cover
        return False, f"{type(exc).__name__}: {exc}"[:200]
    nbf.write(nb, str(out))
    return True, "ok"


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("wanted", nargs="*", help="substrings of notebook names")
    ap.add_argument(
        "--results-root",
        default=None,
        help="read artifacts from (and write figures to) this tree instead of "
        "bench/results (exported to the kernels as JACCPOT_PAPER_RESULTS_ROOT)",
    )
    ap.add_argument(
        "--executed-dir",
        default=None,
        help="write executed notebooks here instead of overwriting them in place",
    )
    args = ap.parse_args(argv[1:])
    if args.results_root:
        os.environ["JACCPOT_PAPER_RESULTS_ROOT"] = str(
            pathlib.Path(args.results_root).expanduser().resolve()
        )
    # imported after the override so RESULTS_ROOT reflects it
    sys.path.insert(0, str(REPO_ROOT))
    from examples.jaccpot_paper.common import jsonio

    executed = pathlib.Path(args.executed_dir) if args.executed_dir else None
    if executed:
        executed.mkdir(parents=True, exist_ok=True)
    wanted = args.wanted
    notebooks = sorted(HERE.glob("fig_*.ipynb"))
    if wanted:
        notebooks = [p for p in notebooks if any(w in p.stem for w in wanted)]
    if not notebooks:
        print("no matching notebooks")
        return 1

    failures = []
    for path in notebooks:
        ok, message = run_one(path, executed / path.name if executed else None)
        status = "OK  " if ok else "FAIL"
        print(f"[{status}] {path.name}: {message}", flush=True)
        if not ok:
            failures.append((path.name, message))

    print()
    fig_dir = jsonio.RESULTS_ROOT / "figures"
    pdfs = sorted(fig_dir.glob("*.pdf"))
    print(f"{len(pdfs)} PDF(s) in {fig_dir}:")
    for pdf in pdfs:
        print(f"  {pdf.name}  ({pdf.stat().st_size // 1024} KiB)")

    if failures:
        print(f"\n{len(failures)} notebook(s) failed:")
        for name, message in failures:
            print(f"  {name}: {message}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
