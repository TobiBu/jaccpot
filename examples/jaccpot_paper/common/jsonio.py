"""Read/write the paper's ``results/**/*.json`` artifacts.

Stdlib only, and no JAX at module scope: every GPU bench script must be able to
import this before it has selected a device.

The contract this module enforces is the one the manuscript depends on -- a
figure value must never be typed from memory, so every artifact carries the
configuration that produced it. :func:`write_result` refuses to write a record
whose ``config`` is missing any of :data:`REQUIRED_CONFIG_KEYS`, which is what
makes "traceable" a property of the pipeline rather than of whoever ran it.
"""

from __future__ import annotations

import json
import os
import pathlib
from typing import Any, Iterable, Mapping, Optional

__all__ = [
    "REQUIRED_CONFIG_KEYS",
    "RESULTS_ENV",
    "RESULTS_ROOT",
    "plottable",
    "read_result",
    "read_results",
    "repo_root",
    "results_path",
    "write_result",
]

# `parents[4]` walks examples/jaccpot_paper/common/jsonio.py -> repo root.
_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]

#: Environment variable that relocates :data:`RESULTS_ROOT`, read once at import.
#: Unset (the normal case) it is ``bench/results``. Set, it lets the whole
#: pipeline -- benches writing relative paths, notebooks reading them, the
#: figures directory, ``run_notebooks.py`` and ``export_to_paper_repo.py`` -- run
#: against a scratch tree (e.g. CPU-smoke artifacts) without touching the
#: tracked results.
RESULTS_ENV = "JACCPOT_PAPER_RESULTS_ROOT"
RESULTS_ROOT = (
    pathlib.Path(os.environ[RESULTS_ENV]).expanduser().resolve()
    if os.environ.get(RESULTS_ENV)
    else _REPO_ROOT / "bench" / "results"
)

# The axes that make a number reproducible. A bench script that cannot fill one
# of these in does not yet know what it measured.
REQUIRED_CONFIG_KEYS: tuple[str, ...] = (
    "n",
    "theta",
    "order",
    "basis",
    "seed",
    "device",
    "precision",
)


def repo_root() -> pathlib.Path:
    """Return the repository root, independent of the caller's cwd."""

    return _REPO_ROOT


def results_path(*parts: str) -> pathlib.Path:
    """Return ``bench/results/<parts...>``, e.g. ``results_path("validation", "x.json")``."""

    return RESULTS_ROOT.joinpath(*parts)


def _missing_config_keys(
    config: Mapping[str, Any], required: Iterable[str]
) -> list[str]:
    missing = []
    for key in required:
        if key not in config:
            missing.append(key)
        elif config[key] is None:
            # An explicit None is how a script says "this axis does not apply"
            # (e.g. `order` for a direct-sum-only run). That is a deliberate
            # statement and is allowed; simply omitting the key is not.
            continue
    return missing


def write_result(
    path: str | pathlib.Path,
    *,
    config: Mapping[str, Any],
    data: Any,
    meta: Optional[Mapping[str, Any]] = None,
    required_config_keys: Iterable[str] = REQUIRED_CONFIG_KEYS,
    indent: int = 2,
) -> pathlib.Path:
    """Write ``{"config": ..., "meta": ..., "data": ...}`` to ``path``.

    Idempotent: rerunning a bench script overwrites the same path rather than
    accumulating timestamped siblings, so a figure always has exactly one input.

    Parameters
    ----------
    path : str | pathlib.Path
        Destination. A relative path resolves under :data:`RESULTS_ROOT`.
    config : Mapping[str, Any]
        The axes that make the number reproducible; see
        :data:`REQUIRED_CONFIG_KEYS`.
    data : Any
        The measurement itself, as JSON-serialisable values.
    meta : Optional[Mapping[str, Any]]
        Provenance that is not a measurement axis (git revision, device name,
        wall-clock). Defaults to an empty mapping.
    required_config_keys : Iterable[str]
        Keys ``config`` must carry. Defaults to :data:`REQUIRED_CONFIG_KEYS`.
    indent : int
        Indentation passed to :func:`json.dumps`.

    Returns
    -------
    pathlib.Path
        The resolved path actually written.

    Raises
    ------
    ValueError
        If ``config`` omits any of ``required_config_keys``. Pass an explicit
        ``None`` for an axis that genuinely does not apply to the measurement.
    """

    missing = _missing_config_keys(config, required_config_keys)
    if missing:
        raise ValueError(
            "result config is missing required key(s) "
            f"{missing}; every artifact must record the config that produced it "
            "so the manuscript stays traceable. Pass an explicit None for an "
            "axis that does not apply to this measurement."
        )

    out = pathlib.Path(path)
    if not out.is_absolute():
        out = RESULTS_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "config": dict(config),
        "meta": dict(meta or {}),
        "data": data,
    }
    # Write via a sibling temp file so an interrupted run cannot leave a
    # half-written JSON that a notebook would then happily plot.
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=indent, sort_keys=False) + "\n")
    tmp.replace(out)
    return out


def read_result(
    path: str | pathlib.Path,
    *,
    require_config_keys: Iterable[str] = (),
) -> dict[str, Any]:
    """Load an artifact written by :func:`write_result`.

    Notebooks call this and nothing else -- if a figure needs a number that is
    not in here, the fix is to add it to the bench script and rerun, never to
    compute it in the notebook.
    """

    src = pathlib.Path(path)
    if not src.is_absolute():
        src = RESULTS_ROOT / src
    if not src.exists():
        raise FileNotFoundError(
            f"{src} does not exist. Run the bench script that produces it first; "
            "figure notebooks never recompute."
        )
    payload = json.loads(src.read_text())

    for key in ("config", "meta", "data"):
        if key not in payload:
            raise ValueError(f"{src} is not a paper result artifact (no {key!r} key)")

    missing = _missing_config_keys(payload["config"], require_config_keys)
    if missing:
        raise ValueError(f"{src} config is missing required key(s) {missing}")
    return payload


def read_results(pattern: str) -> list[tuple[str, dict[str, Any]]]:
    """Load every artifact matching a glob under :data:`RESULTS_ROOT`.

    For figures whose data is written one file per point (one ``N`` per process,
    so each device peak is its own) and merged at plot time, e.g.
    ``read_results("differentiability/autodiff_overhead_n*.json")``.

    Returns
    -------
    list[tuple[str, dict]]
        ``(path relative to RESULTS_ROOT, payload)``, sorted by path. Empty when
        nothing matches -- the caller decides whether that is an error.
    """

    out = []
    for src in sorted(RESULTS_ROOT.glob(pattern)):
        if src.suffix != ".json" or not src.is_file():
            continue
        out.append((str(src.relative_to(RESULTS_ROOT)), read_result(src)))
    return out


def plottable(record: Mapping[str, Any]) -> bool:
    """True when a record is a measurement a figure may draw.

    The benches mark a point that must not be plotted in several ways: a failed
    capacity or gradient verdict, a contended card, a CPU smoke whose timings are
    interpreted kernels, a crashed point. Any of ``valid: false``,
    ``invalid: true``, an ``error``, ``failed: true`` or ``skipped: true``
    excludes it. A record that carries none of these keys (older schemas) is
    plottable.
    """

    if record.get("valid") is False or record.get("invalid"):
        return False
    if record.get("failed") or record.get("skipped"):
        return False
    return "error" not in record


def config_caption(config: Mapping[str, Any], keys: Iterable[str] = ()) -> str:
    """Render a compact ``k=v`` provenance string for a figure caption/annotation.

    Lets a figure state the config it was measured at without any risk of the
    annotation drifting from the data it sits next to.
    """

    selected = tuple(keys) or tuple(config.keys())
    parts = []
    for key in selected:
        if key not in config or config[key] is None:
            continue
        value = config[key]
        if isinstance(value, (list, tuple)):
            # A swept axis is stored as a list. Rendering it raw puts Python
            # syntax in a figure caption (`basis=['real']`), so collapse a
            # single value to a scalar and abbreviate a long grid to its range.
            if len(value) == 1:
                value = value[0]
            elif len(value) > 3:
                value = f"{value[0]}..{value[-1]}"
            else:
                value = ",".join(str(v) for v in value)
        parts.append(f"{key}={value}")
    return "  ".join(parts)
