"""Figures 08 and 09 data: convert a scaling-matrix run into the paper's artifacts.

The paper does not keep a multi-GPU harness of its own. Strong and weak scaling are
measured by the library's scaling matrix (``bench/multigpu_scaling_matrix.py``: every
row is ``bench/multigpu_segment_gate.py`` in a fresh process on the fused mesh lane,
``MeshSegmentRunner`` + ``FusedMeshForce``, ``preset="galaxy"``), which is also what
the HoreKa bundle runs (``bench/slurm/h0``: jobs ``paper_scaling_node1`` and
``paper_scaling_mn``, the paper's size ladders; ``scaling_a``, the default rows). This
script reads a matrix ``--out-dir`` and writes

* ``bench/results/multigpu/strong_scaling.json`` (rows ``strong_*``: fixed N on
  1 / 2 / 4 cards, plus the single-card lane's reference row ``*_solo``), and
* ``bench/results/multigpu/weak_scaling.json`` (rows ``weak_*``: fixed N per card),

and, when the run has them, the matrix's **mp tier** in the same two artifacts (rows
``mp_*``: the production runner, ``bench/multiprocess_gate.py run``, as N processes x
1 GPU -- ``launch`` ``mp``, possibly over several nodes -- or one process driving N
GPUs -- ``launch`` ``sp``; a fixed total N goes to the strong artifact, an N per card
(``...pc``) to the weak one). An mp record carries ``tier`` ``"mp"``, ``lane``
``"mesh_runner"``, ``launch``, ``ranks``, ``nodes`` (distinct hosts of its ranks),
``hosts`` and ``rep``, and its ``series`` ends in ``_sp`` / ``_mp``, so a multi-node
point never merges with a one-node one,

through ``examples/jaccpot_paper/common/jsonio``. It imports no device and measures
nothing; every number in its output is read from the matrix's files.

What it reads, per row ``TAG``
------------------------------
``TAG.json``
    The gate's record (segment mode: ``segment_s``, ``steps``, ``force_only_ms``,
    ``reports`` / ``start_report`` with the overflow ``bits`` and ``needs``,
    ``rel_l2_start`` / ``rel_l2_end``, ``peak_bytes_per_particle``, ``counts0``,
    ``devices``; solo mode: ``solo_start`` / ``solo_end`` with ``ok``, ``rel_l2`` and
    ``force_ms``). The gate writes it only when the row completed.
``TAG.smi.txt``
    The matrix's own record of the row: the return code, the cards, and
    ``contended`` (another process on the row's cards before or after it ran).
    A row whose process failed has this file and no ``TAG.json``; it is recorded as
    an invalid point with its return code and the tail of ``TAG.log``.
``rows.jsonl``
    The matrix's summary (``--summary``); copied into each record as
    ``matrix_summary`` when present, so a figure value can be checked against
    ``SUMMARY.md``.
``provenance.json``
    ``bench/slurm/h0/provenance.py``'s header (the bundle writes it in the job
    directory, the matrix's parent; ``bench/multigpu/run_matrix.py`` writes it in the
    out-dir). The device type is its ``nvidia-smi`` name column and the interconnect
    is read from its ``nvidia-smi topo -m`` matrix (``NV#``: NVLink; ``PIX`` /
    ``PXB`` / ``PHB`` / ``NODE`` / ``SYS``: PCIe). Without it both stay ``unknown``
    unless ``--device-kind`` / ``--interconnect`` say otherwise, in which case the
    artifact records that the label was asserted by the operator, not measured.

``TAG/result_p<rank>.json`` (an mp-tier row)
    One record per process of the step (``multiprocess_gate.py``'s ``run``): ``arm``,
    ``processes``, ``devices`` (the global mesh), ``host``, ``pid``,
    ``num_particles``, ``ic``, ``mac``, ``segments``, ``steps``, ``runs`` (per repeat:
    ``wall_s``, ``edges`` with ``wall_s`` and ``diagnostics``, ``retries``),
    ``peak_bytes`` of the process's cards, ``smi_apps_before`` / ``smi_apps_after``
    (the node's compute processes). The gate writes it after its last repeat, so a
    rank that failed has none. ``TAG.smi.txt`` and ``TAG.log`` are the matrix's, as
    for a gate row; ``rows_mp.jsonl`` is its mp summary.

Validity
--------
A point is plotted only when ``valid`` is true, and ``valid`` requires all of

* the row completed (``TAG.json`` exists; return code 0 when recorded);
* the capacity verdict held: every kept run's overflow ``bits`` (the start force
  and every segment) clear of ``fused_topology.OVERFLOW_FAIL_MASK``; for a solo
  row ``solo_start.ok`` and ``solo_end.ok``;
* a finite end-of-run rel-L2 against the gate's fp64 direct sum;
* a steady-state time exists (more than three segments, as the matrix summary);
* the cards were free: ``contended`` is false in ``TAG.smi.txt``. A contended row
  and a row with no card record are kept, with the reason, but not plotted;
* the row ran on a GPU (``devices`` in the gate record). A CPU smoke's rows are
  structurally complete and always invalid: emulated devices share one CPU.

``capacity_ok``, ``contended`` and ``invalid_reasons`` are carried separately, so
an overflowed point is visible in the artifact as the finding it is.

An mp-tier row is valid under the same rules, read from its own records:

* complete: every rank ``0 .. processes - 1`` wrote ``result_p<rank>.json`` (and the
  matrix's return code is 0 when recorded), with a warm repeat (two runs or more);
* the verdict held on every rank: the production runner raises when a segment's
  capacities cannot be re-planned, so a written record ran every segment within its
  plan (re-plans are counted in ``retries``); and no edge's energy row is blind
  (``diagnostics.energy_ok`` false: the potential overflowed its plan). The gate
  records no overflow bits; none are inferred;
* the cards were free on every rank: the matrix's ``contended`` (the driver's node)
  is false, and on every rank's node ``smi_apps_before`` / ``smi_apps_after`` list no
  compute process but the step's own ranks there (node-wide: any foreign process on
  the node counts). A rank without that record makes the load unknown: not plotted;
* every rank ran on a GPU (``devices``).

``step_s`` of an mp row is the matrix summary's: the median of the warm repeat's edge
walls after the first (that segment starts the run) divided by ``steps``.

Times
-----
``step_s``: median of the gate's ``segment_s`` after the third segment (an uncached
process compiles in the first three) divided by ``steps``: one velocity-Verlet
step including the force, the drift, the migration and the repartition between
segments (the matrix summary's ``step ms``). ``step_s_gate``: the gate's own
``step_ms_steady`` (segments after the second). ``force_s``: the minimum of
``force_only_ms`` (the start program alone at the final positions: force without
integrator). ``median_s`` is ``step_s``, kept so the September notebooks' key
still resolves; it is a STEP time now, not a force-evaluation time.

Usage
-----
::

    python -m bench.multigpu.from_matrix --matrix-dir H0_RUN/scaling_a/matrix
    python -m bench.multigpu.from_matrix --matrix-dir OUT --tiers strong \\
        --strong-out multigpu/strong_scaling_local.json

CPU smoke (a tiny real matrix on two emulated devices, then the conversion;
every point comes out invalid by design)::

    JAX_PLATFORMS=cpu H0_SMOKE_CPU=1 JAX_ENABLE_X64=1 \\
    PYTHONPATH=$PWD/bench/slurm/h0/smoke_site:$PWD \\
    BENCH_DIR=$PWD/bench/slurm/h0/harness/benchmark_multigpu \\
    python bench/multigpu_scaling_matrix.py --out-dir /tmp/m --tiers strong,weak \\
        --macs dehnen --smoke-n 2048 --steps 2 --segments 5 --max-cards 2 \\
        --rows '^(strong_P8e6_geo_(1c|solo|2c)|weak_P4e6pc_(1c|2c))$'
    python -m bench.multigpu.from_matrix --matrix-dir /tmp/m \\
        --strong-out /tmp/strong.json --weak-out /tmp/weak.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import re
import statistics
import sys
from typing import Any, Optional

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.jaccpot_paper.common import jsonio, runmeta  # noqa: E402

STRONG_OUT = "multigpu/strong_scaling.json"
WEAK_OUT = "multigpu/weak_scaling.json"

#: What ``bench/multigpu_segment_gate.py`` passes to ``MeshSegmentRunner.fused`` /
#: ``FusedForceProvider.prepare`` as literals in its source; its record does not
#: carry them. Recorded under ``gate_constants`` and flagged as read from source.
GATE_CONSTANTS = {
    "preset": "galaxy",
    "leaf_size": 64,
    "max_order": 6,
    "theta": 0.8,
    "cross": "library (cross_caps='auto') unless the record says otherwise",
}

_TOPO_LINK = re.compile(r"^(NV\d+|PIX|PXB|PHB|NODE|SYS|X)$")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog="See the module docstring for the validity rules and the CPU smoke.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--matrix-dir",
        type=pathlib.Path,
        required=True,
        help="a bench/multigpu_scaling_matrix.py --out-dir (TAG.json, TAG.smi.txt)",
    )
    p.add_argument(
        "--tiers",
        default="strong,weak,mp",
        help="which rows to convert: strong_* and weak_* (each its artifact), mp_* "
        "(into both: fixed N -> strong, N per card -> weak)",
    )
    p.add_argument("--strong-out", default=STRONG_OUT)
    p.add_argument("--weak-out", default=WEAK_OUT)
    p.add_argument(
        "--provenance",
        type=pathlib.Path,
        default=None,
        help="provenance.json (default: the matrix dir's, else its parent's)",
    )
    p.add_argument(
        "--device-kind",
        default=None,
        help="only without a provenance.json: the card type, recorded as asserted",
    )
    p.add_argument(
        "--interconnect",
        default=None,
        help="only without a provenance.json: e.g. 'NVLink' or 'PCIe', recorded as "
        "asserted",
    )
    return p.parse_args()


# --------------------------------------------------------------------------- #
# provenance: device type and interconnect, read, never guessed
# --------------------------------------------------------------------------- #


def _interconnect_from_topo(topo: str) -> Optional[dict[str, Any]]:
    """Classify ``nvidia-smi topo -m`` GPU-to-GPU links.

    Parameters
    ----------
    topo : str
        The command's output.

    Returns
    -------
    dict or None
        ``{"kind": "NVLink" | "PCIe" | "mixed", "links": [...]}`` from the GPU rows'
        GPU columns, or ``None`` when no GPU-to-GPU cell could be read.
    """
    lines = [ln.rstrip() for ln in (topo or "").splitlines() if ln.strip()]
    if not lines:
        return None
    header = lines[0].split()
    gpu_cols = [i for i, h in enumerate(header) if re.fullmatch(r"GPU\d+", h)]
    links: list[str] = []
    for ln in lines[1:]:
        cells = ln.split()
        if not cells or not re.fullmatch(r"GPU\d+", cells[0]):
            continue
        # row label first, then one cell per header column
        for col in gpu_cols:
            if col + 1 < len(cells):
                cell = cells[col + 1]
                if _TOPO_LINK.match(cell) and cell != "X":
                    links.append(cell)
    if not links:
        return None
    nv = [c for c in links if c.startswith("NV")]
    kind = "NVLink" if len(nv) == len(links) else ("PCIe" if not nv else "mixed")
    return {"kind": kind, "links": sorted(set(links))}


def _provenance(args: argparse.Namespace) -> dict[str, Any]:
    """Device type and interconnect from ``provenance.json``, or labelled unknown."""
    candidates = (
        [args.provenance]
        if args.provenance
        else [
            args.matrix_dir / "provenance.json",
            args.matrix_dir.parent / "provenance.json",
        ]
    )
    for path in candidates:
        if path and path.exists():
            prov = json.loads(path.read_text())
            gpus = prov.get("gpus") or {}
            rows = str(gpus.get("rows") or "")
            names = sorted(
                {
                    parts[1].strip()
                    for parts in (r.split(",") for r in rows.splitlines())
                    if len(parts) > 1 and not rows.startswith("unavailable")
                }
            )
            link = _interconnect_from_topo(str(gpus.get("topology") or ""))
            return {
                "source": str(path),
                "device_kind": ", ".join(names) if names else "unknown",
                "interconnect": link["kind"] if link else "unknown",
                "interconnect_links": link["links"] if link else None,
                "host": prov.get("host"),
                "jaccpot_git": (prov.get("git") or {}).get("jaccpot"),
                "yggdrax_git": (prov.get("git") or {}).get("yggdrax"),
                "packages": prov.get("packages"),
                "time": prov.get("time"),
                "asserted_by_operator": False,
            }
    asserted = bool(args.device_kind or args.interconnect)
    return {
        "source": None,
        "device_kind": args.device_kind or "unknown",
        "interconnect": args.interconnect or "unknown",
        "interconnect_links": None,
        "asserted_by_operator": asserted,
    }


# --------------------------------------------------------------------------- #
# one row
# --------------------------------------------------------------------------- #


def _library_layout() -> tuple[int, tuple[str, ...]]:
    """``OVERFLOW_FAIL_MASK`` and the needs vector's field names, from the library.

    Imported, not copied, so a changed layout cannot be misread. No device is used
    (``JAX_PLATFORMS`` defaults to ``cpu`` here, so a converter on a GPU node never
    initialises a card).
    """
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    from jaccpot.distributed.cross import CROSS_NEEDS_FIELDS
    from jaccpot.runtime.fused_topology import NEEDS_FIELDS, OVERFLOW_FAIL_MASK

    return int(OVERFLOW_FAIL_MASK), (*NEEDS_FIELDS, *CROSS_NEEDS_FIELDS)


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(float(x))


def _platform(devices: list[str]) -> str:
    """``gpu`` / ``cpu`` / ``unknown`` from the gate record's device strings."""
    joined = " ".join(devices or []).lower()
    if "cuda" in joined or "gpu" in joined or "rocm" in joined:
        return "gpu"
    if "cpu" in joined:
        return "cpu"
    return "unknown"


def _tail(path: pathlib.Path, n: int = 2000) -> Optional[str]:
    return path.read_text(errors="replace")[-n:] if path.exists() else None


def _row(
    tag: str,
    mdir: pathlib.Path,
    fail_mask: int,
    needs_fields: tuple[str, ...],
    summary: dict[str, dict],
) -> dict[str, Any]:
    """One matrix row as a paper record (see the module docstring)."""
    smi_path = mdir / f"{tag}.smi.txt"
    smi = json.loads(smi_path.read_text()) if smi_path.exists() else None
    rec: dict[str, Any] = {
        "tag": tag,
        "tier": tag.split("_", 1)[0],
        "rc": None if smi is None else smi.get("rc"),
        "cards": None if smi is None else smi.get("cards"),
        "contended": None if smi is None else smi.get("contended"),
        "row_wall_s": None if smi is None else smi.get("wall_s"),
        "gate_args": None if smi is None else smi.get("gate_args"),
        "matrix_summary": summary.get(tag),
    }
    reasons: list[str] = []
    jpath = mdir / f"{tag}.json"
    if not jpath.exists():
        rec.update(
            valid=False,
            capacity_ok=None,
            invalid_reasons=[f"row did not complete (rc {rec['rc']}): no {tag}.json"],
            log_tail=_tail(mdir / f"{tag}.log"),
        )
        return rec
    d = json.loads(jpath.read_text())
    ndev = int(d.get("ndev", 1))
    n = int(d["n"])
    platform = _platform(d.get("devices") or [])
    rec.update(
        mode=d.get("mode"),
        lane="solo" if d.get("mode") == "solo" else "mesh",
        ic=d.get("ic"),
        n=n,
        ndev=ndev,
        per_device_n=-(-n // ndev),
        mac=d.get("mac"),
        migrate=bool(d.get("migrate")),
        softening=d.get("softening"),
        platform=platform,
        devices=d.get("devices"),
        cuda_visible=d.get("cuda_visible"),
        xla_flags=d.get("xla_flags"),
        gate_smi_before=d.get("smi_before"),
        gate_smi_after=d.get("smi_after"),
    )
    if rec["rc"] not in (0, None):
        reasons.append(f"rc {rec['rc']}")

    if d.get("mode") == "solo":
        start, end = d.get("solo_start") or {}, d.get("solo_end") or {}
        cap_ok = bool(start.get("ok")) and bool(end.get("ok"))
        force_ms = start.get("force_ms") or []
        rec.update(
            capacity_ok=cap_ok,
            leaf_capacity=start.get("leaf_capacity"),
            rel_l2_start=start.get("rel_l2"),
            rel_l2_end=end.get("rel_l2"),
            # the solo mode times the force alone; it has no step
            force_ms_all=force_ms,
            force_s=(min(force_ms) / 1e3) if force_ms else None,
            step_s=None,
            peak_bytes=d.get("peak_bytes"),
        )
        rel_end = end.get("rel_l2")
        if not cap_ok:
            reasons.append("capacity verdict failed (solo ok false)")
        if not force_ms:
            reasons.append("no force time")
    else:
        reports = list(d.get("reports") or [])
        kept = ([d["start_report"]] if d.get("start_report") else []) + reports
        bits = [int(r.get("bits", 0)) for r in kept]
        cap_ok = bool(kept) and all((b & fail_mask) == 0 for b in bits)
        seg = list(d.get("segment_s") or [])
        steps = int(d.get("steps") or 1)
        step_s = statistics.median(seg[3:]) / steps if len(seg) > 3 else None
        force_ms = d.get("force_only_ms") or []
        needs_max = None
        if reports and all(len(r.get("needs", [])) == len(needs_fields) for r in kept):
            needs_max = {
                name: max(int(r["needs"][i]) for r in kept)
                for i, name in enumerate(needs_fields)
            }
        rec.update(
            capacity_ok=cap_ok,
            bits=sorted(set(bits)),
            retries=sum(int(r.get("retries", 0)) for r in kept),
            declined_repartitions=sum(1 for r in reports if r.get("declined")),
            counts0=d.get("counts0"),
            counts_per_segment=[r.get("counts") for r in reports],
            migrated=sum(int(r.get("migrated", 0)) for r in reports),
            needs_max=needs_max,
            leaf_capacity=d.get("leaf_capacity"),
            plan=d.get("plan"),
            cross_caps_final=d.get("cross_caps_final"),
            rel_l2_start=d.get("rel_l2_start"),
            rel_l2_end=d.get("rel_l2_end"),
            steps=steps,
            segments=d.get("segments"),
            segment_s=seg,
            setup_s=d.get("setup_s"),
            start_s=d.get("start_s"),
            step_s=step_s,
            step_s_gate=(
                d["step_ms_steady"] / 1e3 if _finite(d.get("step_ms_steady")) else None
            ),
            force_ms_all=force_ms,
            force_s=(min(force_ms) / 1e3) if force_ms else None,
            peak_bytes=d.get("peak_bytes"),
            peak_bytes_per_particle=d.get("peak_bytes_per_particle"),
        )
        rel_end = d.get("rel_l2_end")
        if not cap_ok:
            reasons.append(f"capacity verdict failed (bits {sorted(set(bits))})")
        if step_s is None:
            reasons.append(f"no steady step time ({len(seg)} segments, need > 3)")

    if not _finite(rel_end):
        reasons.append(f"rel_l2_end not finite ({rel_end!r})")
    if platform != "gpu":
        reasons.append(f"platform {platform}: not a timing (emulated devices)")
    elif rec["contended"] is None:
        reasons.append("card load unknown (no TAG.smi.txt)")
    elif rec["contended"]:
        reasons.append("contended: another process on the row's cards")
    # the September notebooks' keys, kept where they still mean something
    t = rec.get("step_s") if rec.get("lane") == "mesh" else rec.get("force_s")
    rec["median_s"] = t
    rec["median_s_is"] = "step" if rec.get("lane") == "mesh" else "force"
    rec["throughput_particles_per_s"] = (n / t) if t else None
    rec["overflowed"] = [] if rec.get("capacity_ok") else ["capacity verdict"]
    rec["invalid_reasons"] = reasons
    rec["valid"] = not reasons
    return rec


#: an mp-tier tag: ``mp_<IC><N>[pc]_<mac>_<k>c_<sp|mp>_<rep>``
_MP_TAG = re.compile(r"^mp_(?P<base>.+)_(?P<k>\d+)c_(?P<arm>sp|mp)_(?P<rep>[a-h])$")


def _series_key(rec: dict[str, Any]) -> str:
    """The matrix's own name of the row's series: its tag without tier and cards.

    ``strong_D2.5e7_de_4c`` -> ``D2.5e7_de`` (IC initial and N, MAC: ``de`` =
    ``dehnen_error``, ``geo`` = ``dehnen``); ``weak_P4e6pc_2c`` -> ``P4e6pc``. An mp
    row keeps its launch arm: ``mp_P2.5e8_de_16c_mp_a`` -> ``P2.5e8_de_mp`` (its
    repetition is ``rep``). Taken from the tag so a row that never wrote its record
    still lands in its series.
    """
    m = _MP_TAG.match(rec["tag"])
    if m:
        return f"{m['base']}_{m['arm']}"
    return re.sub(r"^(strong|weak)_", "", re.sub(r"_(\d+c|solo)$", "", rec["tag"]))


def _mp_tier_of(tag: str) -> Optional[str]:
    """Which artifact an mp row belongs to: ``weak`` (N per card) or ``strong``."""
    m = _MP_TAG.match(tag)
    if not m:
        return None
    return "weak" if re.search(r"pc_[a-z]+$", m["base"]) else "strong"


def _foreign_apps(rank_rec: dict[str, Any], own_pids: set) -> Optional[list]:
    """Compute processes on the rank's node that are not the step's (None: unknown)."""
    seen = []
    for key in ("smi_apps_before", "smi_apps_after"):
        apps = rank_rec.get(key)
        if apps is None:
            return None
        seen += [a for a in apps if int(a.get("pid", -1)) not in own_pids]
    return seen


def _mp_row(tag: str, mdir: pathlib.Path, summary: dict[str, dict]) -> dict[str, Any]:
    """One mp-tier row (``TAG/result_p<rank>.json``) as a paper record."""
    smi_path = mdir / f"{tag}.smi.txt"
    smi = json.loads(smi_path.read_text()) if smi_path.exists() else None
    m = _MP_TAG.match(tag)
    gate_args = None if smi is None else smi.get("gate_args")
    rec: dict[str, Any] = {
        "tag": tag,
        "tier": "mp",
        "launch": m["arm"] if m else None,
        "rep": m["rep"] if m else None,
        "lane": "mesh_runner",
        "rc": None if smi is None else smi.get("rc"),
        "cards": None if smi is None else smi.get("cards"),
        "contended_driver_node": None if smi is None else smi.get("contended"),
        "row_wall_s": None if smi is None else smi.get("wall_s"),
        "gate_args": gate_args,
        "matrix_summary": summary.get(tag),
    }
    results: dict[int, dict] = {}
    for path in sorted((mdir / tag).glob("result_p*.json")):
        rank = path.name[len("result_p") : -len(".json")]
        if rank.isdigit():
            results[int(rank)] = json.loads(path.read_text())
    if 0 not in results:
        rec.update(
            valid=False,
            capacity_ok=None,
            contended=None,
            invalid_reasons=[
                f"row did not complete (rc {rec['rc']}): no {tag}/result_p0.json"
            ],
            log_tail=_tail(mdir / f"{tag}.log"),
        )
        return rec
    r0 = results[0]
    ranks = int(r0["processes"])
    missing = [p for p in range(ranks) if p not in results]
    n = int(r0["num_particles"])
    ndev = len(r0.get("devices") or []) or 1
    hosts = sorted({str(r.get("host")) for r in results.values()})
    platforms = sorted({_platform(r.get("devices") or []) for r in results.values()})
    platform = platforms[0] if len(platforms) == 1 else "mixed"
    steps = int(r0.get("steps") or 1)
    runs = list(r0.get("runs") or [])
    warm = runs[-1] if runs else {}
    walls = [e["wall_s"] for e in warm.get("edges", []) if e.get("wall_s") is not None]
    step_walls = walls[1:] if len(walls) > 1 else walls
    peaks = {p: list(r.get("peak_bytes") or []) for p, r in results.items()}
    all_peaks = [b for v in peaks.values() for b in v]
    blind = []
    for p, r in sorted(results.items()):
        for i, run in enumerate(r.get("runs") or []):
            for e in run.get("edges") or []:
                if (e.get("diagnostics") or {}).get("energy_ok") is False:
                    blind.append(f"rank {p} run {i} step {e.get('step')}")
    own_by_host: dict[str, set] = {}
    for r in results.values():
        own_by_host.setdefault(str(r.get("host")), set()).add(int(r.get("pid", -1)))
    foreign, unknown = {}, []
    for p, r in sorted(results.items()):
        f = _foreign_apps(r, own_by_host[str(r.get("host"))])
        if f is None:
            unknown.append(p)
        elif f:
            foreign[p] = f
    last = (warm.get("edges") or [{}])[-1].get("diagnostics") or {}
    rec.update(
        mode="runner",
        ranks=ranks,
        ranks_reported=sorted(results),
        nodes=len(hosts),
        hosts=hosts,
        ic=r0.get("ic"),
        n=n,
        ndev=ndev,
        per_device_n=-(-n // ndev),
        mac=r0.get("mac"),
        migrate=None if gate_args is None else "--no-migrate" not in gate_args,
        softening=r0.get("softening"),
        G=r0.get("G"),
        dt=r0.get("dt"),
        platform=platform,
        devices=r0.get("devices"),
        xla_flags=r0.get("xla_flags"),
        serial_ic=r0.get("serial_ic"),
        ic_s={p: r.get("ic_s") for p, r in sorted(results.items())},
        segments=r0.get("segments"),
        steps=steps,
        repeats=len(runs),
        run_wall_s=[run.get("wall_s") for run in runs],
        warm_edge_wall_s=walls,
        step_s=(statistics.median(step_walls) / steps) if step_walls else None,
        retries={
            p: [int(x) for x in (r["runs"][-1].get("retries") or [])]
            for p, r in sorted(results.items())
            if r.get("runs")
        },
        energy_blind_edges=blind,
        energy_drift_end=last.get("energy_drift"),
        peak_bytes={p: v for p, v in sorted(peaks.items())},
        peak_bytes_per_particle=(max(all_peaks) / (n / ndev) if all_peaks else None),
        foreign_processes=foreign,
        card_load_unknown_ranks=unknown,
        force_s=None,
    )
    reasons: list[str] = []
    if rec["rc"] not in (0, None):
        reasons.append(f"rc {rec['rc']}")
    if missing:
        reasons.append(f"rank(s) {missing} of {ranks} wrote no result")
    if len(runs) < 2:
        reasons.append(f"no warm repeat ({len(runs)} run(s))")
    cap_ok = not missing and not blind
    rec["capacity_ok"] = cap_ok
    if blind:
        reasons.append(f"energy blind (potential overflowed its plan) at {blind[:3]}")
    if rec["step_s"] is None:
        reasons.append("no step time (no edge walls)")
    if platform != "gpu":
        reasons.append(f"platform {platform}: not a timing (emulated devices)")
    else:
        if rec["contended_driver_node"] is None:
            reasons.append("card load unknown on the driver's node (no TAG.smi.txt)")
        if unknown:
            reasons.append(f"card load unknown on rank(s) {unknown} (no smi_apps)")
    contended = bool(rec["contended_driver_node"]) or bool(foreign)
    rec["contended"] = contended
    if contended:
        reasons.append("contended: a foreign compute process on a rank's node")
    t = rec["step_s"]
    rec["median_s"] = t
    rec["median_s_is"] = "step"
    rec["throughput_particles_per_s"] = (n / t) if t else None
    rec["overflowed"] = [] if cap_ok else ["verdict"]
    rec["invalid_reasons"] = reasons
    rec["valid"] = not reasons
    return rec


def _seed(records: list[dict[str, Any]]) -> Any:
    """The gate's ``--seed`` from the rows' recorded arguments (its default is 0)."""
    seeds = set()
    for r in records:
        argv = r.get("gate_args") or []
        seeds.add(int(argv[argv.index("--seed") + 1]) if "--seed" in argv else 0)
    return seeds.pop() if len(seeds) == 1 else sorted(seeds)


def _write(
    tier: str,
    out: str,
    records: list[dict[str, Any]],
    prov: dict[str, Any],
    mdir: pathlib.Path,
) -> pathlib.Path:
    for r in records:
        r["series"] = _series_key(r)
    valid = [r for r in records if r["valid"]]
    invalid = [r for r in records if not r["valid"]]
    if invalid:
        print(f"[{tier}] {len(invalid)} of {len(records)} row(s) NOT plottable:")
        for r in invalid:
            print(f"  {r['tag']}: {'; '.join(r['invalid_reasons'])}")
    has_mp = any(r.get("tier") == "mp" for r in records)
    config = {
        # jsonio.REQUIRED_CONFIG_KEYS
        "n": sorted({r["n"] for r in records if r.get("n") is not None}),
        "theta": GATE_CONSTANTS["theta"],
        "order": GATE_CONSTANTS["max_order"],
        "basis": "real",
        "seed": _seed(records),
        "device": prov["device_kind"],
        # the gate does not record its working dtype: an explicit "not recorded"
        "precision": None,
        # the rest
        "source": "bench/multigpu_scaling_matrix.py -> bench/multigpu_segment_gate.py"
        + (
            " (strong/weak rows), bench/multiprocess_gate.py run (mp rows)"
            if has_mp
            else ""
        ),
        "launches": sorted({r["launch"] for r in records if r.get("launch")}),
        "nodes": sorted({r["nodes"] for r in records if r.get("nodes")}),
        "matrix_dir": str(mdir),
        "tier": tier,
        "series": sorted({r["series"] for r in records}),
        "ndevs": sorted({r["ndev"] for r in records if r.get("ndev")}),
        "macs": sorted({r["mac"] for r in records if r.get("mac")}),
        "leaf_size": GATE_CONSTANTS["leaf_size"],
        "gate_constants": GATE_CONSTANTS,
        "gate_constants_from_source": True,
        "interconnect": prov["interconnect"],
        "interconnect_links": prov.get("interconnect_links"),
        "device_label_asserted_by_operator": prov["asserted_by_operator"],
        "n_valid": len(valid),
        "n_invalid": len(invalid),
        "time_definitions": {
            "step_s": "median(segment_s[3:]) / steps: one step incl. force, drift, "
            "migration and the repartition between segments",
            "step_s_gate": "the gate's step_ms_steady (segments after the second)",
            "force_s": "min(force_only_ms): the start program alone",
            "median_s": "step_s on the mesh lane, force_s on a solo row (legacy key)",
            "step_s (mp rows)": "median of the warm repeat's edge walls after the "
            "first, / steps (the production runner, energy at every edge)",
        },
        "notes": [
            "seed: the matrix passes no --seed, so the gate's default 0 (its "
            "Plummer draw); the 25M disc + bulge is a prefix of a shuffled IC",
            "precision: the gate does not record its working dtype (preset "
            "'galaxy'; positions are passed as float32)",
            "theta/order/leaf_size: literals of the gate's source, not its record",
        ]
        + (
            [
                "mp rows: bench/multiprocess_gate.py builds FastMultipoleMethod("
                "preset='galaxy') (its theta, order and leaf are the preset's, not "
                "recorded) inside ProductionRunner(mesh=MeshRunConfig(...)); the "
                "Plummer IC is its own seeded draw (seed 11), not the segment gate's"
            ]
            if has_mp
            else []
        ),
    }
    if tier == "weak":
        per = sorted({r["per_device_n"] for r in records if r.get("per_device_n")})
        config["per_device_n_fixed"] = per[0] if len(per) == 1 else per
    meta: dict[str, Any] = dict(runmeta.git_meta())
    meta.update(
        {
            "argv": sys.argv[1:],
            "converter": "bench/multigpu/from_matrix.py",
            "converter_measured_nothing": True,
            "measurement_provenance": prov,
        }
    )
    path = jsonio.write_result(out, config=config, meta=meta, data={"records": records})
    print(f"[{tier}] wrote {path} ({len(valid)} plottable, {len(invalid)} not)")
    return path


def main() -> int:
    """Convert the matrix's strong / weak (and mp) rows; 0 when a row was found."""
    args = _parse_args()
    mdir = args.matrix_dir.resolve()
    if not mdir.is_dir():
        raise SystemExit(f"--matrix-dir {mdir} is not a directory")
    fail_mask, needs_fields = _library_layout()
    summary: dict[str, dict] = {}
    for name in ("rows.jsonl", "rows_mp.jsonl"):
        rows_jsonl = mdir / name
        if rows_jsonl.exists():
            for line in rows_jsonl.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    summary[row.get("tag", "")] = row
    tags = sorted(
        {p.name[: -len(".json")] for p in mdir.glob("*.json")}
        | {p.name[: -len(".smi.txt")] for p in mdir.glob("*.smi.txt")}
    )
    mp_tags = sorted(
        {t for t in tags if _MP_TAG.match(t)}
        | {p.parent.name for p in mdir.glob("mp_*/result_p0.json")}
    )
    tiers = args.tiers.split(",")
    prov = _provenance(args)
    wrote = 0
    for tier, out in (("strong", args.strong_out), ("weak", args.weak_out)):
        records = []
        if tier in tiers:
            records += [
                _row(t, mdir, fail_mask, needs_fields, summary)
                for t in tags
                if t.startswith(f"{tier}_")
            ]
        if "mp" in tiers:
            records += [
                _mp_row(t, mdir, summary) for t in mp_tags if _mp_tier_of(t) == tier
            ]
        if not records:
            print(
                f"[{tier}] no {tier} rows ({','.join(tiers)}) in {mdir}; nothing written"
            )
            continue
        _write(tier, out, records, prov, mdir)
        wrote += 1
    return 0 if wrote else 1


if __name__ == "__main__":
    raise SystemExit(main())
