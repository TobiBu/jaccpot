"""Generate the ``fig_*.ipynb`` figure notebooks.

The notebooks are the figure layer: each loads its artifact from ``results/``
(or, where a bench writes one file per point, every file of one glob, merged by
key) and writes exactly one PDF. None of them recompute anything, so a figure
can never disagree with the JSON it claims to plot. Only rows the bench marked
valid are drawn; an artifact with none still produces its PDF, saying so, so
the pipeline runs end to end on partial or CPU-smoke results.

They are generated rather than hand-written so that the parts that must be
identical across nine notebooks -- the style import, the artifact load, the
provenance annotation, the PDF path -- are identical by construction. Edit this
file and rerun it; do not hand-edit the notebooks, since the next regeneration
would discard the change:

    python examples/jaccpot_paper/build_notebooks.py

Then execute them (which is what actually writes the PDFs):

    python examples/jaccpot_paper/run_notebooks.py
"""

from __future__ import annotations

import pathlib
import textwrap

import nbformat as nbf

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

PREAMBLE = """\
import pathlib, sys
sys.path.insert(0, str(pathlib.Path.cwd().parents[1] if pathlib.Path.cwd().name == "jaccpot_paper" else pathlib.Path.cwd()))

import numpy as np
import matplotlib.pyplot as plt

from examples.jaccpot_paper.common import jsonio, style

style.apply()
FIG_DIR = jsonio.RESULTS_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
"""


def notebook(title: str, blurb: str, source: str, caption: str) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(f"# {title}\n\n{blurb}"),
        nbf.v4.new_code_cell(PREAMBLE),
        nbf.v4.new_code_cell(source.lstrip("\n")),
        nbf.v4.new_markdown_cell(f"## Caption\n\n{caption}"),
    ]
    nb.metadata.kernelspec = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata.language_info = {"name": "python", "version": "3.12"}
    return nb


def guard_empty(head: str, cond: str, pdf: str, why: str, body: str) -> str:
    """Return ``head`` + ``body``, with ``body`` run only when ``cond`` holds.

    When it does not (an artifact with no plottable rows: a CPU smoke, every
    point failed), the notebook still writes its PDF -- one panel saying why --
    instead of raising, so a pipeline run over partial or smoke results completes
    and the empty figure cannot be mistaken for a measured one. The body is
    indented at generation time, so it is written flat here like every other
    figure.
    """

    guard = (
        f"\nif not ({cond}):\n"
        "    fig, ax = style.figure(width=style.TWO_COL, height=2.4)\n"
        f"    style.no_data(ax, {why!r})\n"
        f"    style.save(fig, str(FIG_DIR / {pdf!r}))\n"
        "else:\n"
    )
    return head.rstrip("\n") + "\n" + guard + textwrap.indent(body, "    ")


# --------------------------------------------------------------------------- #
# figure 01 -- force error vs expansion order
# --------------------------------------------------------------------------- #

FIG01 = """\
art = jsonio.read_result("validation/force_error_vs_order.json")
cfg, recs = art["config"], art["data"]["records"]

bases = list(cfg["basis"])
dists = list(cfg["distribution"])

# The real and solidfmm bases agree to float64 round-off at every point of this
# sweep (ratio 1.0000, max |diff| 4.5e-13 -- solidfmm and complex are in fact
# bit-identical, being the same code path). Drawing them as two curves therefore
# hides one behind the other and says nothing. Plot one basis, and report the
# cross-basis agreement as its own number: two independent expansion bases
# reproducing each other to round-off is a stronger cross-validation statement
# than two indistinguishable lines.
ref_basis = bases[0]
idx = {(r["basis"], r["distribution"], r["order"]): r for r in recs}
worst_gap, worst_at = 0.0, None
for (b, d, o), r in idx.items():
    other = idx.get((ref_basis, d, o))
    if b == ref_basis or other is None or not other["rel_l2"]:
        continue
    gap = abs(r["rel_l2"] - other["rel_l2"]) / other["rel_l2"]
    if gap > worst_gap:
        worst_gap, worst_at = gap, (b, d, o)

fig, axes = style.figure(width=style.TWO_COL, height=2.7, ncols=2, sharex=True)
for ax, field, label in (
    (axes[0], "rel_l2", "relative $L_2$ force error"),
    (axes[1], "worst_component", "worst component error / rms$|a|$"),
):
    for di, dist in enumerate(dists):
        sel = sorted(
            (r for r in recs if r["basis"] == ref_basis and r["distribution"] == dist),
            key=lambda r: r["order"],
        )
        if not sel:
            continue
        ax.plot(
            [r["order"] for r in sel],
            [r[field] for r in sel],
            marker=style.MARKERS[di % len(style.MARKERS)],
            color=style.CATEGORICAL[di % len(style.CATEGORICAL)],
            label=dist,
        )
    ax.set_yscale("log")
    ax.set_xlabel("expansion order $p$")
    ax.set_ylabel(label)
    style.finish(ax, legend=(ax is axes[0]), legend_kwargs={"loc": "lower left"})

agreement = ""
if worst_at is not None:
    agreement = f"   {' vs '.join(bases)} agree to {worst_gap:.1e} over the sweep"
    print(f"worst cross-basis relative gap {worst_gap:.3e} at {worst_at}")

fig.tight_layout()
# Both the config and the cross-basis agreement go in the footer: inside the axes
# the note grazed the first Plummer marker, and a caption over data is worse than
# a caption below the figure.
fig.tight_layout()
style.footer(
    fig,
    f"basis {ref_basis}  " + jsonio.config_caption(
        cfg, ["n", "theta", "leaf_size", "preset", "precision", "device", "seed"]
    ) + agreement,
)
style.save(fig, FIG_DIR / "fig01_force_error_vs_order.pdf")
"""

FIG01_CAPTION = """\
Force error against an exact direct summation as a function of expansion order
$p$, at fixed $N$ and opening angle, for the real (Dehnen) and solidfmm bases on
a uniform cube and a Plummer sphere. **Left:** relative $L_2$ error over the whole
acceleration field. **Right:** the largest single-component error, normalised by
the rms $|a|$ -- reported alongside the $L_2$ norm because an $L_2$ norm averages
away the tail that actually limits an integrator. Exact configuration is
annotated; all values are read from
`bench/results/validation/force_error_vs_order.json`.
"""

# --------------------------------------------------------------------------- #
# figure 02 -- force error vs theta
# --------------------------------------------------------------------------- #

FIG02 = """\
art = jsonio.read_result("validation/error_vs_theta.json")
cfg, recs = art["config"], art["data"]["records"]

dists = list(cfg["distribution"])
orders = sorted({r["order"] for r in recs})
# Order is an ORDERED axis, so it gets the sequential ramp, not categorical hues.
ramp = style.sequential_colors(len(orders))

fig, axes = style.figure(
    width=style.TWO_COL, height=2.7, ncols=len(dists), sharey=True
)
axes = np.atleast_1d(axes)

for ax, dist in zip(axes, dists):
    for oi, order in enumerate(orders):
        sel = sorted(
            (r for r in recs if r["distribution"] == dist and r["order"] == order),
            key=lambda r: r["theta"],
        )
        if not sel:
            continue
        theta = [r["theta"] for r in sel]
        err = [r["rel_l2"] for r in sel]
        ax.plot(theta, err, "-", color=ramp[oi], label=f"$p={order}$", zorder=3)
        # Split the markers: a filled point had a far field to approximate, an
        # open one did not, and its error is round-off rather than convergence.
        empty = [r.get("far_field_empty", False) for r in sel]
        for filled, marker_set in ((False, "filled"), (True, "open")):
            xs = [t for t, e in zip(theta, empty) if e == filled]
            ys = [v for v, e in zip(err, empty) if e == filled]
            if not xs:
                continue
            ax.plot(
                xs, ys, style.MARKERS[oi % len(style.MARKERS)],
                color=ramp[oi], zorder=4,
                markerfacecolor=("white" if filled else ramp[oi]),
                markeredgecolor=ramp[oi],
            )
    ax.set_yscale("log")
    ax.set_xlabel(r"opening angle $\\theta$")
    ax.set_title(dist, fontsize=9)
    style.finish(ax, legend=(ax is axes[0]), legend_kwargs={"loc": "lower right"})
axes[0].set_ylabel("relative $L_2$ force error")

if any(r.get("far_field_empty") for r in recs):
    axes[0].text(
        0.02, 0.98,
        "open marker: far field empty\\n(exact P2P; error is round-off)",
        transform=axes[0].transAxes, va="top", ha="left",
        fontsize=6.5, color=style.INK_MUTED,
    )
style.footer(
    fig,
    jsonio.config_caption(cfg, ["n", "basis", "leaf_size", "preset", "precision", "device"]),
)
style.save(fig, FIG_DIR / "fig02_error_vs_theta.pdf")
"""

FIG02_CAPTION = """\
Relative $L_2$ force error against opening angle $\\theta$ at fixed $N$, with
expansion orders overlaid (light to dark), for a uniform cube and a Plummer
sphere. Orders use a single-hue sequential ramp because $p$ is an ordered
quantity. **Open markers mark configurations whose far field is empty**: there the
solver has degenerated to an exact P2P direct sum, so the error is float64
round-off and says nothing about the expansion -- a flat low-$\\theta$ tail would
otherwise read as convergence. Values from
`bench/results/validation/error_vs_theta.json`.
"""

# --------------------------------------------------------------------------- #
# figure 03 -- force error vs wall clock: dehnen_error vs geometric MAC
# --------------------------------------------------------------------------- #

FIG03 = r"""
art = jsonio.read_result("validation/mac_comparison.json")
cfg, data = art["config"], art["data"]
recs = data["records"]
comps = data.get("comparisons") or []
pair = data.get("preset_pair")

# (arm, legend label, knob key, knob symbol, colour entity). The dehnen_error arm
# is Dehnen's mass-dependent criterion, so it takes the "mass" colour.
ARMS = [
    ("dehnen_error", r"dehnen_error (sweep $\epsilon$)", "adaptive_eps", r"$\epsilon$", "mass"),
    ("geometric", r"geometric (sweep $\theta$)", "theta", r"$\theta$", "geometric"),
]
arm_names = {a[0] for a in ARMS}
ok = [r for r in recs if r.get("arm") in arm_names and jsonio.plottable(r)]
bad = [r for r in recs if not jsonio.plottable(r)]

fig, axes = style.figure(width=style.TWO_COL, height=2.8, ncols=2)

# -- left: every valid point at (per-step wall clock, force error) ----------- #
ax = axes[0]
if ok:
    for i, (arm, label, knob, sym, entity) in enumerate(ARMS):
        sel = sorted((r for r in ok if r["arm"] == arm), key=lambda r: r["step"]["min_s"])
        if not sel:
            continue
        xs = [r["step"]["min_s"] for r in sel]
        ys = [r["rel_l2"] for r in sel]
        ax.plot(xs, ys, marker=style.MARKERS[i % len(style.MARKERS)],
                color=style.entity_color(entity), label=label, markersize=3.6)
        # each point names its own knob value, so the sweep is readable
        for r, x, y in zip(sel, xs, ys):
            ax.annotate(f"{r[knob]:g}", (x, y), textcoords="offset points",
                        xytext=(3, 2), fontsize=5.0, color=style.INK_MUTED)
    if pair:
        # the two presets' own points, ringed
        ax.scatter(list(pair["step_s"].values()), list(pair["rel_l2"].values()),
                   s=70, facecolor="none", edgecolor=style.INK, linewidth=0.7,
                   zorder=5, label="the presets' points")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("wall-clock per step [s]")
    ax.set_ylabel("relative $L_2$ force error")
    style.finish(ax, legend_kwargs={"loc": "upper right", "fontsize": 5.6})
else:
    style.no_data(ax, "no valid rows in mac_comparison.json",
                  f"{len(recs)} row(s), none plottable")

# -- right: the two arms compared at matched error / matched cost ------------ #
ax = axes[1]
cost = sorted((c for c in comps if c.get("cost_ratio")), key=lambda c: c["adaptive_eps"])
err = sorted((c for c in comps if c.get("error_ratio")), key=lambda c: c["adaptive_eps"])
if cost or err or pair:
    if cost:
        ax.plot([c["adaptive_eps"] for c in cost], [c["cost_ratio"] for c in cost],
                marker=style.MARKERS[0], color=style.CATEGORICAL[1],
                label="step time ratio at matched error (< 1 favours dehnen_error)")
    if err:
        ax.plot([c["adaptive_eps"] for c in err], [c["error_ratio"] for c in err],
                marker=style.MARKERS[1], linestyle="--", color=style.CATEGORICAL[2],
                label="error ratio at matched cost (> 1 favours dehnen_error)")
    if pair:
        eps0 = pair["dehnen_error_eps"]
        ax.scatter([eps0], [pair["cost_ratio"]], marker="*", s=60, zorder=5,
                   color=style.CATEGORICAL[1],
                   label=r"preset pair, cost: $\epsilon$=%g vs $\theta$=%g"
                   % (eps0, pair["geometric_theta"]))
        ax.scatter([eps0], [pair["error_ratio"]], marker="*", s=60, zorder=5,
                   color=style.CATEGORICAL[2], label="preset pair, error ratio")
        ref = pair.get("reference_25M_disc") or {}
        if ref:
            ax.scatter([eps0, eps0], [ref["cost_ratio"], ref["error_ratio"]],
                       marker="o", s=26, facecolor="none", zorder=4,
                       edgecolor=style.INK_MUTED,
                       label="stored reference, 25M disc (%.2gx / %.2gx)"
                       % (ref["cost_ratio"], ref["error_ratio"]))
    ax.axhline(1.0, color=style.INK_MUTED, linewidth=0.8, zorder=1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"adaptive_eps $\epsilon$ of the dehnen_error point")
    ax.set_ylabel("ratio (see legend for direction)")
    style.finish(ax, legend_kwargs={"loc": "best", "fontsize": 5.0})
    outside = [c["adaptive_eps"] for c in comps
               if not c.get("cost_ratio") and not c.get("error_ratio")]
    if outside:
        ax.text(0.02, 0.02,
                r"outside the geometric arm's range (no ratio): $\epsilon$ = "
                + ", ".join(f"{e:g}" for e in outside),
                transform=ax.transAxes, fontsize=5.4, color=style.INK_MUTED)
else:
    style.no_data(ax, "no matched comparison",
                  "needs valid points on both arms with overlapping ranges")

fig.tight_layout()
note = jsonio.config_caption(cfg, ["n", "order", "leaf_size", "preset", "precision",
                                   "distribution", "device", "seed"])
if bad:
    note += "   not plotted: " + "; ".join(
        f"{r.get('mac_type')} {r.get('adaptive_eps') or r.get('theta')}: "
        + (r.get("invalid_reason") or (r.get("error") or "invalid")[:60])
        for r in bad)
style.footer(fig, note)
style.save(fig, FIG_DIR / "fig03_mac_comparison.pdf")

for r in sorted(recs, key=lambda r: (r.get("arm", ""), r.get("adaptive_eps") or r.get("theta") or 0)):
    knob = r.get("adaptive_eps") if r.get("arm") == "dehnen_error" else r.get("theta")
    step = (r.get("step") or {}).get("min_s")
    print(f"{r.get('arm', '?'):<13s} knob={knob!s:<8s} valid={jsonio.plottable(r)!s:<5s} "
          f"step={step} rel_l2={r.get('rel_l2')}")
for c in comps:
    print(f"eps={c['adaptive_eps']:g}: cost_ratio={c.get('cost_ratio')} "
          f"error_ratio={c.get('error_ratio')}")
if pair:
    print(f"preset pair: cost {pair['cost_ratio']:.2f}x for {pair['error_ratio']:.2f}x "
          f"lower rel-L2 (stored reference {pair.get('reference_25M_disc')})")
"""

FIG03_CAPTION = """\
Force error against per-step wall clock on the fused lane (`preset="galaxy"`), for
the preset's mass-dependent criterion (`dehnen_error`, Dehnen 2014 eq. 16a, swept
over `adaptive_eps` $\\epsilon$) and the geometric criterion (swept over
$\\theta$); only the MAC and its knob move off the preset. **Left:** every valid
point at (rel-$L_2$ of the step's acceleration against an fp64 direct sum,
`FusedForceProvider.step` wall clock: rebuild + evaluate, minimum over repeats),
each labelled with its knob; the two presets' own points ($\\epsilon=10^{-4}$,
$\\theta=0.8$) are ringed. **Right:** each `dehnen_error` point compared with the
geometric arm log-interpolated to it: the step-time ratio at matched error
(below one favours `dehnen_error`) and the error ratio at matched cost (above one
favours `dehnen_error`); a point outside the geometric arm's range gets no ratio
rather than an extrapolated one. Stars: the preset pair's direct cost and error
ratios; open circles: the stored reference on the 25M disc + bulge (1.12x the
cost for 2.8x lower error), drawn for comparison, not copied. A point whose
capacity verdict failed (the force is wrong) or that ran beside another job is
not plotted and is named in the footer. Values from
`bench/results/validation/mac_comparison.json`.
"""

# --------------------------------------------------------------------------- #
# figure 04 -- wall-clock vs N
# --------------------------------------------------------------------------- #

FIG04 = r"""
art = jsonio.read_result("scaling/wallclock_vs_n.json")
cfg, recs = art["config"], art["data"]["records"]
fits = art["data"].get("fits") or {}

# (series key, legend label, colour entity, linestyle). jaccpot_step is the
# headline: rebuild + evaluate, what a simulation pays per step.
SERIES = [
    ("jaccpot_step", "jaccpot step (rebuild + evaluate)", "jaccpot", "-"),
    ("jaccpot_evaluate", "jaccpot evaluate only", "jaccpot", "--"),
    ("jaccpot_potential", "jaccpot potential", "jaccpot", ":"),
    ("jaxfmm_potential", "jaxFMM potential, matched accuracy", "jaxfmm", "-"),
    ("jaxfmm_potential_full", "jaxFMM hierarchy + potential", "jaxfmm", "--"),
    ("direct_acceleration", "direct sum $O(N^2)$", "direct", "-"),
]
sets = sorted({r.get("param_set") for r in recs if r.get("param_set")})
set_name = "galaxy" if "galaxy" in sets or not sets else sets[0]
rows = [r for r in recs if r.get("param_set", set_name) == set_name]
valid = sorted((r for r in rows if jsonio.plottable(r)), key=lambda r: r["n"])
bad = [r for r in rows if not jsonio.plottable(r)]


def jaxfmm_match(r):
    # "measured": (p, theta) matched to jaccpot's accuracy AT this N;
    # "reused": the match from a smaller N (matched_at_n) carried up;
    # None: no candidate reached jaccpot's accuracy -- never plotted.
    j = r.get("jaxfmm") or {}
    if j.get("matched") is True and j.get("matched_at_n") == r["n"]:
        return "measured"
    if j.get("matched") is None and j.get("matched_at_n"):
        return "reused"
    return None


def fit_suffix(key, sel):
    # An exponent is a complexity statement only if the power law fits AND the
    # series actually grew: R^2 >= 0.95, >= 3 points and >= 4x growth over the
    # fitted range. Anything else is labelled overhead-bound, not given a number.
    fit = fits.get(f"{set_name}:{key}", {})
    alpha = fit.get("exponent")
    lo = fit.get("fit_min_n") or 0
    span = [r["timings"][key]["min_s"] for r in sel if r["n"] >= lo]
    dynamic = (max(span) / min(span)) if span and min(span) > 0 else 0.0
    if (alpha is not None and np.isfinite(alpha) and fit.get("n_points", 0) >= 3
            and dynamic >= 4.0 and (fit.get("r_squared") or 0.0) >= 0.95):
        return f"  ($\\alpha={alpha:.2f}$)"
    ns = [r["n"] for r in sel if r["n"] >= lo]
    if dynamic and dynamic < 4.0 and len(ns) >= 2 and max(ns) >= 4 * min(ns):
        return "  (overhead-bound)"
    return ""


fig, ax = style.figure(width=style.ONE_COL, height=3.0)
drawn = 0
for i, (key, label, entity, ls) in enumerate(SERIES):
    sel = [r for r in valid if (r["timings"].get(key) or {}).get("min_s")]
    if key.startswith("jaxfmm"):
        sel = [r for r in sel if jaxfmm_match(r)]
    if not sel:
        continue
    xs = [r["n"] for r in sel]
    ys = [r["timings"][key]["min_s"] for r in sel]
    color = style.entity_color(entity)
    marker = style.MARKERS[i % len(style.MARKERS)]
    ax.plot(xs, ys, marker=marker, linestyle=ls, color=color, markersize=3.4,
            label=label + fit_suffix(key, sel))
    if key.startswith("jaxfmm"):
        reused = [(x, y) for r, x, y in zip(sel, xs, ys) if jaxfmm_match(r) == "reused"]
        if reused:
            ax.plot([p[0] for p in reused], [p[1] for p in reused], marker,
                    color=color, markerfacecolor="white", markersize=3.4, zorder=5)
    drawn += 1

if drawn:
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("$N$")
    ax.set_ylabel("wall-clock per step [s]")
    style.finish(ax, legend_kwargs={"loc": "upper left", "fontsize": 5.4})
    if any(jaxfmm_match(r) == "reused" for r in valid):
        ax.text(0.98, 0.02, "open jaxFMM marker: (p, $\\theta$) matched at a smaller $N$",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=5.0,
                color=style.INK_MUTED)
else:
    style.no_data(ax, detail=f"{len(rows)} row(s) in wallclock_vs_n.json, none valid")

fig.tight_layout()
note = jsonio.config_caption(
    cfg, ["order", "theta", "leaf_size", "preset", "precision", "device", "seed"]
) + f"   exponent fitted for N >= {cfg.get('fit_min_n')}"
if bad:
    note += "   not plotted: " + ", ".join(
        f"N={r['n']:,} ({r.get('invalid_reason') or (r.get('error') or 'capacity verdict failed')[:50]})"
        for r in bad)
style.footer(fig, note)
style.save(fig, FIG_DIR / "fig04_wallclock_vs_n.pdf")

for name, fit in sorted(fits.items()):
    if not name.startswith(set_name + ":"):
        continue
    print(f"{name:<40s} alpha={fit.get('exponent')} R2={fit.get('r_squared')} "
          f"n={fit.get('n_points')} N={fit.get('fit_min_n')}..{fit.get('fit_max_n')}")
for r in sorted(rows, key=lambda r: r["n"]):
    t = {k: (v or {}).get("min_s") for k, v in (r.get("timings") or {}).items()}
    print(f"N={r['n']:<11d} valid={jsonio.plottable(r)!s:<5s} jaxfmm={jaxfmm_match(r)} {t}")
"""

FIG04_CAPTION = """\
Wall-clock per step against $N$ on one card, on the fused lane
(`preset="galaxy"`: cell leaves of 64, $p=6$, `dehnen_error` at
$\\epsilon=10^{-4}$, fp32), log-log, with fitted power-law exponents $\\alpha$ in
the legend where the fit is a complexity statement (labelled overhead-bound
where the series did not grow). **The headline is jaccpot's step**
(`FusedForceProvider.step`, jitted: topology rebuild + evaluation, what a
simulation pays per step); evaluation only on the prepared topology is dashed,
so the rebuild's share reads off the gap. jaccpot and jaxFMM are compared
potential-to-potential, and only at matched accuracy: jaxFMM's $(p, \\theta)$ is
the cheapest candidate whose potential error is within the tolerance of
jaccpot's; an open marker reuses the match made at a smaller $N$, and an $N$
where no candidate matched is not plotted. The $O(N^2)$ direct sum is cut off
where it becomes unaffordable. Rows whose capacity verdict failed (a wrong
force, not a slow one) or that ran beside another job are not plotted and are
named in the footer. Values from `bench/results/scaling/wallclock_vs_n.json`.
"""

# --------------------------------------------------------------------------- #
# figure 04b -- memory per particle and the largest N per card
# --------------------------------------------------------------------------- #

FIG04B = r"""
# One N per process gives each row a clean device peak, so the paper run writes
# scaling/capacity_<N>.json per N; a multi-N run writes scaling/capacity.json.
# Both are read and merged here, keyed on N.
arts = jsonio.read_results("scaling/capacity*.json")
if not arts:
    raise FileNotFoundError("no scaling/capacity*.json: run bench/scaling/capacity.py first")
cfg = arts[-1][1]["config"]
rows, extrap, limits = {}, [], set()
for path, art in arts:
    if art["config"].get("card_bytes"):
        limits.add(art["config"]["card_bytes"])
    for kind in ("step_program", "device_peak"):
        c = (art["data"].get("capacity") or {}).get(kind) or {}
        if c.get("largest_n_extrapolated"):
            extrap.append((kind, c, path))
    for r in art["data"]["records"]:
        if not jsonio.plottable(r):
            continue
        prev = rows.get(r["n"])
        # prefer a row whose device peak is its own (first in its process)
        if prev is None or (prev.get("peak_includes_earlier_rows")
                            and not r.get("peak_includes_earlier_rows")):
            rows[r["n"]] = r
valid = [rows[n] for n in sorted(rows)]
bad = [(p, r) for p, a in arts for r in a["data"]["records"] if not jsonio.plottable(r)]
largest_measured = max((r["n"] for r in valid), default=None)

fig, axes = style.figure(width=style.TWO_COL, height=2.8, ncols=2)

# -- left: bytes per particle ---------------------------------------------- #
ax = axes[0]
SERIES = [
    # (label, getter, colour index, linestyle)
    ("step program (arg + out + temp - alias)", lambda r: r.get("step_program_B_per_p"), 1, "-"),
    ("step program temporaries", lambda r: (r.get("forward") or {}).get("temp_B_per_p"), 1, ":"),
    ("gradient temporaries", lambda r: r.get("grad_temp_B_per_p"), 2, "--"),
    ("device peak (GPU)", lambda r: r.get("device_peak_B_per_p"), 0, "-"),
]
drawn = 0
for i, (label, get, ci, ls) in enumerate(SERIES):
    pts = [(r["n"], get(r), r.get("peak_includes_earlier_rows")) for r in valid if get(r)]
    if not pts:
        continue
    color = style.CATEGORICAL[ci]
    marker = style.MARKERS[i % len(style.MARKERS)]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=marker, linestyle=ls,
            color=color, markersize=3.4, label=label)
    if "peak" in label:
        # a process's peak is a high-water mark: after its first row it also
        # holds the earlier rows' programs, so those points are drawn open
        dirty = [p for p in pts if p[2]]
        if dirty:
            ax.plot([p[0] for p in dirty], [p[1] for p in dirty], marker, color=color,
                    markerfacecolor="white", markersize=3.4, zorder=5)
    drawn += 1
if drawn:
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("$N$"); ax.set_ylabel("bytes per particle")
    style.finish(ax, legend_kwargs={"loc": "upper right", "fontsize": 5.4})
else:
    style.no_data(ax, "no valid capacity rows")

# -- right: bytes against the card, and the largest N --------------------- #
ax = axes[1]
pts_prog = [(r["n"], r["step_program_bytes"]) for r in valid if r.get("step_program_bytes")]
pts_peak = [(r["n"], r["device_peak_bytes"]) for r in valid
            if r.get("device_peak_bytes") and not r.get("peak_includes_earlier_rows")]
if pts_prog or pts_peak:
    for i, (label, pts, ci) in enumerate((("step program", pts_prog, 1),
                                          ("device peak", pts_peak, 0))):
        if pts:
            ax.plot([p[0] for p in pts], [p[1] / 2**30 for p in pts],
                    marker=style.MARKERS[i], color=style.CATEGORICAL[ci], label=label)
    for lim in sorted(limits):
        ax.axhline(lim / 2**30, color=style.INK_MUTED, linewidth=0.8, linestyle=":")
        ax.text(0.98, lim / 2**30, "card limit %.1f GiB " % (lim / 2**30), ha="right",
                transform=ax.get_yaxis_transform(), va="bottom", fontsize=5.4,
                color=style.INK_MUTED)
    for j, (kind, c, path) in enumerate(extrap):
        ax.axvline(c["largest_n_extrapolated"], color=style.CATEGORICAL[1 if kind == "step_program" else 0],
                   linewidth=0.8, linestyle="--",
                   label="largest N, %s fit (extrapolated)" % kind.replace("_", " "))
    if largest_measured:
        ax.axvline(largest_measured, color=style.INK, linewidth=0.8,
                   label="largest N measured: %s" % style.n_label(largest_measured))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("$N$"); ax.set_ylabel("bytes [GiB]")
    style.finish(ax, legend_kwargs={"loc": "upper left", "fontsize": 5.0})
else:
    style.no_data(ax, "no valid capacity rows")

fig.tight_layout()
note = jsonio.config_caption(cfg, ["preset", "order", "theta", "leaf_size", "precision",
                                   "distribution", "device", "seed"])
grad_missing = [r["n"] for r in valid if (r.get("gradient") or {}).get("error")]
if grad_missing:
    note += "   gradient not measured at N = " + ", ".join(f"{n:,}" for n in grad_missing)
if bad:
    note += "   not plotted: " + ", ".join(
        f"N={r.get('n')} ({r.get('invalid_reason') or (r.get('error') or 'verdict failed')[:40]})"
        for _, r in bad)
style.footer(fig, note)
style.save(fig, FIG_DIR / "fig04b_capacity.pdf")

for r in valid:
    print(f"N={r['n']:<11d} step {r.get('step_program_B_per_p')} B/p, "
          f"grad temp {r.get('grad_temp_B_per_p')} B/p, peak {r.get('device_peak_B_per_p')} B/p"
          + ("  (peak includes earlier rows)" if r.get("peak_includes_earlier_rows") else ""))
for kind, c, path in extrap:
    print(f"{path}: {kind} {c['bytes_per_particle']:.1f} B/p + {c['fixed_bytes'] / 2**30:.2f} GiB"
          f" -> largest N ~ {c['largest_n_extrapolated']:.3e} (extrapolated, "
          f"fit over N={c.get('fit_min_n')}..{c.get('fit_max_n')})")
if not extrap:
    print("no artifact carries an extrapolated largest N (needs >= 2 rows and a card "
          "limit in ONE artifact; per-N files each hold one row)")
"""

FIG04B_CAPTION = """\
Memory on the fused lane (`preset="galaxy"`), read from the compiled programs'
`memory_analysis()` and, on a GPU, the device's `memory_stats()`. **Left:** bytes
per particle against $N$: the step program (arguments + outputs + temporaries -
aliases, the program a simulation runs every step), its temporaries alone, the
temporaries of `jax.grad` through `differentiable_step` (positions and masses;
the only setting off the preset is `retain_far_pairs=True`, which the gradient
plan reads), and the device peak. A device peak is a per-process high-water
mark, so a row that was not first in its process is drawn open: its peak may
include earlier rows' programs. **Right:** the same in bytes against the card's
limit. The largest $N$ that ran is measured; the largest $N$ that fits is an
EXTRAPOLATION of a linear fit made by the bench over one artifact's rows, drawn
dashed and labelled as such, and it does not cover fragmentation. A standalone
companion to figure 4 (REBASE_PLAN: "memory per particle and largest N per
card"). Values from `bench/results/scaling/capacity*.json`.
"""

# --------------------------------------------------------------------------- #
# figure 05 -- interaction counts vs N
# --------------------------------------------------------------------------- #

FIG05 = """\
art = jsonio.read_result("scaling/interaction_counts.json")
cfg, recs, fits = art["config"], art["data"]["records"], art["data"]["fits"]
# only valid rows: a failed capacity verdict means the lists overflowed, so the
# counts are of a truncated walk
recs = [r for r in recs if jsonio.plottable(r)]

fig, axes = style.figure(width=style.TWO_COL, height=2.7, ncols=2)

# Left: raw counts. Right: counts per particle, which is where an O(N) result
# either shows up as a flat line or does not.
for ax, per_particle in ((axes[0], False), (axes[1], True)):
    for i, (field, label) in enumerate(
        ((\"far_pairs\", \"M2L (far) pairs\"), (\"near_pairs\", \"P2P (near) pairs\"))
    ):
        sel = sorted((r for r in recs if r.get(field)), key=lambda r: r[\"n\"])
        if not sel:
            continue
        ys = [
            (r[field] / r[\"n\"]) if per_particle else r[field] for r in sel
        ]
        fit = fits.get(field, {})
        alpha = fit.get(\"exponent\")
        suffix = \"\" if per_particle or not alpha else f\"  ($\\\\alpha={alpha:.2f}$)\"
        ax.plot(
            [r[\"n\"] for r in sel], ys,
            marker=style.MARKERS[i % len(style.MARKERS)],
            color=style.CATEGORICAL[i],
            label=label + suffix,
            markersize=3.4,
        )
    ax.set_xscale(\"log\")
    ax.set_yscale(\"log\")
    ax.set_xlabel(\"$N$\")
    ax.set_ylabel(\"interactions per particle\" if per_particle else \"interaction count\")
    style.finish(ax, legend_kwargs={\"loc\": \"best\", \"fontsize\": 6.4})

fig.tight_layout()
# A ladder point that failed is stated, not quietly dropped: silently omitting it
# would make the sweep look like it covered a range it did not reach.
failed = [r for r in art[\"data\"][\"records\"] if not jsonio.plottable(r)]
if failed:
    axes[0].text(
        0.02, 0.98,
        \"not measured:\\n\"
        + \"\\n\".join(f\"N = {r['n']:,}: {str(r.get('error') or r.get('invalid_reason') or 'capacity verdict failed')[:48]}\" for r in failed),
        transform=axes[0].transAxes, va=\"top\", ha=\"left\",
        fontsize=6.0, color=style.INK_MUTED,
    )
    print(\"not measured:\", [(r[\"n\"], str(r.get(\"error\") or r.get(\"invalid_reason\"))[:60]) for r in failed])

style.footer(
    fig,
    jsonio.config_caption(cfg, [\"order\", \"theta\", \"basis\", \"leaf_size\", \"device\", \"seed\"])
    + f\"   exponent fitted for N >= {cfg.get('fit_min_n')}\",
)
style.save(fig, FIG_DIR / \"fig05_interaction_counts.pdf\")

for name, fit in sorted(fits.items()):
    print(f\"{name:<12s} alpha={fit['exponent']:.3f} R2={fit['r_squared']:.4f} \"
          f\"n={fit['n_points']} over N={fit.get('fit_min_n')}..{fit.get('fit_max_n')}\")
"""

FIG05_CAPTION = """\
Accepted M2L (far) and P2P (near) interaction counts against $N$ at fixed opening
angle and leaf size, with fitted power-law exponents. These are properties of the
tree and the acceptance criterion alone, independent of hardware, and so are a
cleaner statement of complexity than wall-clock (figure 4), which additionally
mixes in memory bandwidth and kernel launch overhead.

**Both exponents exceed one** -- $\\alpha = 1.32$ for M2L and $1.20$ for P2P
($R^2 = 0.996$ and $0.9995$) -- and the right panel shows why: the counts *per
particle* are not constant but grow, from 2.6 to 7.7 M2L pairs per particle across
a factor of 32 in $N$. A factor of ~3 in response to a factor of 32 in $N$ is
$\\log N$ growth, so the measurement is consistent with $O(N \\log N)$ rather than
strictly linear, which is what a fixed leaf size and a fixed opening angle should
give: the tree deepens with $N$, and each cell acquires more well-separated
partners. The fitted single exponent is the power law that best approximates
$N \\log N$ over this range, not evidence of a different asymptotic class.

Counts come from the solver's public runtime diagnostics after `prepare_state`.
Any ladder point that could not be measured is named on the figure. Values from
`bench/results/scaling/interaction_counts.json`.
"""

# --------------------------------------------------------------------------- #
# figure 06 -- per-stage breakdown
# --------------------------------------------------------------------------- #

FIG06 = r"""
art = jsonio.read_result("scaling/stage_breakdown.json")
cfg, all_recs = art["config"], art["data"]["records"]
recs = sorted((r for r in all_recs if jsonio.plottable(r)), key=lambda r: r["n"])
bad = [r for r in all_recs if not jsonio.plottable(r)]

# Display order and labels. The band list is still derived from the artifact:
# a key not named here is plotted at the end under its raw name, so a stage the
# bench gains can never silently drop out of the bars.
LABELS = {
    "tree_build": "tree build",
    "upward": "upward (P2M + M2M)",
    "mac_geometry": "MAC geometry",
    "walk": "walk / lists",
    "m2l": "M2L (+ downward glue)",
    "l2l": "L2L",
    "nearfield_p2p": "near field (P2P)",
    "l2p": "L2P",
    "evaluate_other": "evaluation glue",
    "memcpy_memset": "memcpy / memset",
    "unscoped": "unscoped device time",
    "unmapped": "unmapped (no op_name)",
    "unattributed": "device idle (launch gaps, syncs)",
    # split mode (--attribution none, or a failed trace)
    "rebuild": "rebuild (step - evaluate)",
    "evaluate": "evaluate",
}
# Not-yet-attributed device time is greyed out, not hidden; idle time is hatched.
GREY = {"unscoped": "#b8b8b4", "unmapped": "#d3d3cf"}
present = {k for r in recs for k in r["stages_s"]}
ORDER = [(k, LABELS[k]) for k in LABELS if k in present]
ORDER += [(k, k) for k in sorted(present - set(LABELS))]

fig, axes = style.figure(width=style.TWO_COL, height=3.0, ncols=2)
if recs:
    ns = [r["n"] for r in recs]
    x = np.arange(len(ns), dtype=float)
    totals = np.array([sum(r["stages_s"].get(k, 0.0) for k, _ in ORDER) for r in recs])
    walls = np.array([r["per_step_wall_s"] for r in recs], dtype=float)
    over = [r["n"] for r, t, w in zip(recs, totals, walls) if w > 0 and t > 1.01 * w]
    for ax, normalise in ((axes[0], False), (axes[1], True)):
        bottom = np.zeros(len(ns))
        ci = 0
        for key, label in ORDER:
            vals = np.array([r["stages_s"].get(key, 0.0) for r in recs], dtype=float)
            if normalise:
                # shares of the bar's own total, which is the wall clock whenever
                # device time fits inside it (always on a GPU: idle = wall - busy)
                vals = np.where(totals > 0, vals / totals * 100.0, 0.0)
            if not vals.any():
                continue
            kw = dict(edgecolor="white", linewidth=1.0)
            if key == "unattributed":
                kw = dict(color="white", edgecolor=style.INK_MUTED, hatch="////", linewidth=0.6)
            elif key in GREY:
                kw["color"] = GREY[key]
            else:
                # more stages than palette colours: the second pass is dotted
                kw["color"] = style.CATEGORICAL[ci % len(style.CATEGORICAL)]
                if ci >= len(style.CATEGORICAL):
                    kw["hatch"] = "...."
                ci += 1
            ax.bar(x, vals, bottom=bottom, width=0.68, label=label, zorder=3, **kw)
            bottom += vals
        labels = []
        for r in recs:
            tr = r.get("trace") or {}
            extra = ""
            if tr.get("busy_fraction") is not None:
                extra += "\nbusy %.0f%%" % (100 * tr["busy_fraction"])
            if tr.get("launches_per_step") is not None:
                extra += "\n%d launches" % tr["launches_per_step"]
            labels.append(style.n_label(r["n"]) + extra)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=6.0)
        ax.set_xlabel("$N$")
        ax.set_ylabel("share of per-step time [%]" if normalise else "per-step time [s]")
        # Linear, not log: on a log axis stacked segment heights stop being
        # proportional to the values they represent.
        ax.grid(True, axis="y"); ax.grid(False, axis="x")
        style.finish(ax, legend=normalise, legend_kwargs={
            "loc": "center left", "bbox_to_anchor": (1.01, 0.5), "fontsize": 5.8})
    if over:
        axes[0].text(0.02, 0.98,
                     "bands exceed the wall clock at N = " + ", ".join(f"{n:,}" for n in over)
                     + "\n(concurrent CPU thunks); shares are of the band sum",
                     transform=axes[0].transAxes, va="top", fontsize=5.4,
                     color=style.INK_MUTED)
else:
    for ax in axes:
        style.no_data(ax, detail=f"{len(all_recs)} row(s) in stage_breakdown.json, none valid")

fig.tight_layout()
note = jsonio.config_caption(cfg, ["order", "theta", "leaf_size", "preset", "precision",
                                   "device", "seed"])
froms = sorted({r.get("stages_from", "?") for r in recs})
if froms:
    note += "   bands from: " + "; ".join(froms)
le = cfg.get("launch_env")
if isinstance(le, dict) and "command_buffers" in le:
    note += f"   command buffers: {le['command_buffers']}"
if bad:
    note += "   not plotted: " + ", ".join(
        f"N={r.get('n')} ({r.get('invalid_reason') or (r.get('error') or 'invalid')[:50]})"
        for r in bad)
style.footer(fig, note)
style.save(fig, FIG_DIR / "fig06_stage_breakdown.pdf")

for r in recs:
    tr = r.get("trace") or {}
    share = {k: round(100 * v / r["per_step_wall_s"], 1) for k, v in r["stages_s"].items()
             if r["per_step_wall_s"]}
    print(f"N={r['n']:<11d} wall={r['per_step_wall_s'] * 1e3:.2f} ms "
          f"busy_fraction={tr.get('busy_fraction')} launches/step={tr.get('launches_per_step')}"
          f" attributed={r.get('attributed_fraction')}\n    % of wall: {share}")
"""

FIG06_CAPTION = """\
Where a fused-lane step's time goes, per stage, against $N$: absolute (left) and
as shares (right). The step is one jitted program, so the bands come from the
device's side: a `jax.profiler` trace of warm steps, each device event credited
to the innermost `fmm_*` named scope of the HLO instruction that launched it.
Device time that no scope claims is kept and greyed out -- *unscoped* (under no
`fmm_*` scope: the step's scatter, its verdict) and *unmapped* (instructions XLA
inserted, with no `op_name`) -- rather than folded into a stage; the hatched band
is the wall clock minus all device time, i.e. the device sitting idle (launch
gaps, host syncs). Under each bar: the trace's busy fraction and kernel launches
per step, which, not this figure, decide whether the step is launch-bound. CUDA
graphs are off under tracing (inside a graph a trace names the graph, not the
kernels), so this run's step time is not figure 4's; the footer says which launch
environment ran. Rows whose capacity verdict failed are not plotted. A CPU
breakdown (interpreted kernels, concurrent thunks) says nothing about a GPU.
Values from `bench/results/scaling/stage_breakdown.json`.
"""

# --------------------------------------------------------------------------- #
# figure 07 -- GPU vs CPU
# --------------------------------------------------------------------------- #

FIG07 = r"""
art = jsonio.read_result("scaling/gpu_vs_cpu.json")
cfg, recs = art["config"], art["data"]["records"]
recs = sorted(recs, key=lambda r: r["n"])
gpu_name = (cfg.get("gpu_config") or {}).get("device") or "GPU"
cpu_name = (cfg.get("cpu_config") or {}).get("device") or "CPU"

fig, axes = style.figure(width=style.TWO_COL, height=2.7, ncols=2)

# Left: the two raw curves, so the ratio on the right is auditable.
ax = axes[0]
drawn = 0
for i, (key, label, entity) in enumerate(
    (("cpu_min_s", "CPU (" + str(cpu_name) + ")", "cpu"),
     ("gpu_min_s", "GPU (" + str(gpu_name) + ")", "gpu"))
):
    sel = [r for r in recs if r.get(key)]
    if not sel:
        continue
    ax.plot([r["n"] for r in sel], [r[key] for r in sel],
            marker=style.MARKERS[i % len(style.MARKERS)],
            color=style.entity_color(entity), label=label, markersize=3.4)
    drawn += 1
if drawn:
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("$N$"); ax.set_ylabel("wall-clock per step [s]")
    style.finish(ax, legend_kwargs={"loc": "upper left", "fontsize": 5.6})
else:
    style.no_data(ax, detail="no valid row in either arm")

# Right: the speedup, only where BOTH arms were measured.
ax = axes[1]
sel = [r for r in recs if r.get("speedup")]
if sel:
    ax.plot([r["n"] for r in sel], [r["speedup"] for r in sel],
            marker="o", color=style.entity_color("gpu"), markersize=3.8)
    ax.axhline(1.0, color=style.INK_MUTED, linewidth=0.8, zorder=1)
    ax.text(0.98, 1.0, " parity", transform=ax.get_yaxis_transform(),
            ha="right", va="bottom", fontsize=6.5, color=style.INK_MUTED)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("$N$"); ax.set_ylabel("speedup, CPU time / GPU time (per step)")
    # tick exactly at the measured N, whatever they are
    ticks = [r["n"] for r in sel]
    ax.set_xticks(ticks)
    ax.set_xticklabels([style.n_label(n) for n in ticks])
    ax.minorticks_off()
    style.finish(ax, legend=False)
else:
    style.no_data(ax, "no N with both arms valid")

notes = []
skipped = [r["n"] for r in recs if r.get("cpu_skipped")]
if skipped:
    notes.append(f"CPU arm not run above N={min(skipped):,}; not extrapolated")
# A point that failed is named with its own error, not dropped.
for arm in ("gpu", "cpu"):
    failed = [(r["n"], r[arm + "_error"]) for r in recs if r.get(arm + "_error")]
    if failed:
        notes.append(arm.upper() + " not measured: " + ", ".join(
            f"N={n:,} ({str(e)[:40]})" for n, e in failed))
        print(arm, "not measured:", failed)

fig.tight_layout()
style.footer(
    fig,
    jsonio.config_caption(cfg, ["order", "theta", "leaf_size", "preset", "precision", "seed"])
    + ("   " + "  |  ".join(notes) if notes else ""),
)
style.save(fig, FIG_DIR / "fig07_gpu_vs_cpu.pdf")

# Per the plan this may become a table row: the same numbers, as one.
print("| N | GPU per step [ms] | CPU per step [ms] | speedup |")
print("|---|---|---|---|")
for r in recs:
    g, c, s = r.get("gpu_min_s"), r.get("cpu_min_s"), r.get("speedup")
    print(f"| {r['n']:,} | {g * 1e3 if g else float('nan'):.2f} | "
          f"{c * 1e3 if c else float('nan'):.2f} | {s if s else float('nan'):.1f} |")
print(cfg.get("cpu_route", ""))
"""

FIG07_CAPTION = """\
The same fused-lane code on one GPU and on the CPU: per-step wall clock
(`FusedForceProvider.step`, rebuild + evaluate, minimum over repeats; left) and
the resulting speedup (right), at the same $N$, seed, distribution and
softening, so that only the backend differs. The CPU arm runs the lane's Pallas
kernels in interpret mode (the CPU route), so the ratio is "this code on this
CPU against this code on this GPU", not a CPU-FMM comparison; it is a few
numbers rather than a curve, and the notebook also prints them as the table row
the plan may turn this into. A row whose capacity verdict failed has no ratio
and is named in the footer with its error. Values from
`bench/results/scaling/gpu_vs_cpu.json` (`gpu_vs_cpu_speedup.py --pair`).
"""

# --------------------------------------------------------------------------- #
# figure 12 -- autodiff overhead
# --------------------------------------------------------------------------- #

FIG12 = r"""
# One N per process (each device peak is its own): the paper run writes
# differentiability/autodiff_overhead_n<N>.json per N and the multi-GPU point to
# autodiff_overhead_mesh.json. Every autodiff_overhead*.json is merged, keyed on
# (lane, mode, N, devices); a later file (per-N, mesh) replaces the combined
# autodiff_overhead.json's row for the same key unless only the earlier is valid.
arts = jsonio.read_results("differentiability/autodiff_overhead*.json")
if not arts:
    raise FileNotFoundError("no differentiability/autodiff_overhead*.json: run "
                            "bench/differentiability/autodiff_overhead.py first")
cfg = next((a["config"] for p, a in arts if a["config"].get("mode") == "single"), arts[0][1]["config"])
rows = {}
for path, art in arts:
    for r in art["data"]["records"]:
        key = (r.get("lane", "fused"), r.get("mode"), r["n"], r.get("ndev", 1))
        prev = rows.get(key)
        if prev is None or jsonio.plottable(r) or not jsonio.plottable(prev):
            rows[key] = dict(r, _source=path)
allrows = sorted(rows.values(), key=lambda r: (r.get("lane", ""), r.get("mode", ""), r["n"]))
valid = [r for r in allrows if jsonio.plottable(r)]
bad = [r for r in allrows if not jsonio.plottable(r)]


def g(r):
    # cfg.wrt is ["both"]: one reverse pass gives d/dx and d/dm
    grads = r.get("grads") or {}
    return grads.get("both") or next(iter(grads.values()), {})


step = sorted((r for r in valid if r.get("lane") != "mesh" and r.get("mode") == "step"
               and g(r).get("ratio")), key=lambda r: r["n"])
fixed = sorted((r for r in valid if r.get("lane") != "mesh" and r.get("mode") == "fixed_topology"
                and g(r).get("ratio")), key=lambda r: r["n"])
mesh = sorted((r for r in valid if r.get("lane") == "mesh" and g(r).get("ratio")),
              key=lambda r: r["n"])
jvp = [r for r in step if (r.get("jvp") or {}).get("ratio")]

fig, axes = style.figure(width=style.TWO_COL, height=2.8, ncols=2)

# -- left: THE figure: gradient cost relative to one production step --------- #
ax = axes[0]
if step or fixed or mesh:
    if step:
        ax.plot([r["n"] for r in step], [g(r)["ratio"] for r in step],
                marker=style.MARKERS[0], color=style.entity_color("forward_backward"),
                label="gradient step / production step (rebuild + evaluate)")
    if fixed:
        ax.plot([r["n"] for r in fixed], [g(r)["ratio"] for r in fixed],
                marker=style.MARKERS[1], linestyle="--", color=style.entity_color("forward"),
                markerfacecolor="white",
                label="fixed topology: reverse kernels / evaluation only")
    for r in mesh:
        ax.scatter([r["n"]], [g(r)["ratio"]], marker="D", s=34, zorder=5,
                   color=style.CATEGORICAL[0],
                   label="mesh lane, %d devices (step)" % r.get("ndev", 0))
    if jvp:
        ax.scatter([r["n"] for r in jvp], [r["jvp"]["ratio"] for r in jvp], marker="x",
                   s=22, color=style.INK_MUTED, zorder=4,
                   label="forward mode (jvp, one direction) / step")
    ax.axhline(1.0, color=style.INK_MUTED, linewidth=0.8, zorder=1)
    ax.set_xscale("log")
    ax.set_ylim(bottom=0)
    ax.set_xlabel("$N$")
    ax.set_ylabel("value_and_grad / forward (min over reps)")
    style.finish(ax, legend_kwargs={"loc": "best", "fontsize": 5.2})
else:
    reasons = sorted({r.get("invalid_reason") or (r.get("error") or "invalid")[:60] for r in bad})
    style.no_data(ax, detail=f"{len(bad)} row(s) not plotted: " + "; ".join(reasons))

# -- right: the absolute times behind the ratios ----------------------------- #
ax = axes[1]
if step or fixed or mesh:
    for sel, name, mk, alpha in ((step, "step", 0, 1.0), (fixed, "fixed topology", 1, 0.6)):
        if not sel:
            continue
        ax.plot([r["n"] for r in sel], [r["forward_min_s"] for r in sel],
                marker=style.MARKERS[mk], linestyle="-", alpha=alpha,
                color=style.entity_color("forward"), label=f"forward, {name}")
        ax.plot([r["n"] for r in sel], [g(r)["forward_backward_min_s"] for r in sel],
                marker=style.MARKERS[mk], linestyle="--", alpha=alpha,
                color=style.entity_color("forward_backward"), label=f"value_and_grad, {name}")
    for r in mesh:
        ax.scatter([r["n"], r["n"]], [r["forward_min_s"], g(r)["forward_backward_min_s"]],
                   marker="D", s=26, color=style.CATEGORICAL[0], zorder=5,
                   label="mesh, %d devices: forward, value_and_grad" % r.get("ndev", 0))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("$N$"); ax.set_ylabel("wall-clock [s]")
    style.finish(ax, legend_kwargs={"loc": "upper left", "fontsize": 5.0})
else:
    style.no_data(ax, detail="")

fig.tight_layout()
note = jsonio.config_caption(cfg, ["preset", "order", "theta", "mac_type", "leaf_size",
                                   "precision", "device"])
if bad:
    note += "   not plotted: " + ", ".join(
        f"{r.get('lane')}/{r.get('mode')} N={r['n']:,}" for r in bad)
style.footer(fig, note)
style.save(fig, FIG_DIR / "fig12_autodiff_overhead.pdf")

for r in allrows:
    gg = g(r)
    print(f"{r.get('lane', '?'):<6s} {r.get('mode', '?'):<15s} N={r['n']:<11d} ndev={r.get('ndev', 1)} "
          f"ratio={gg.get('ratio')} grad_only={gg.get('grad_only_ratio')} "
          f"jvp={(r.get('jvp') or {}).get('ratio')} valid={jsonio.plottable(r)} "
          f"{r.get('invalid_reason') or r.get('error') or ''}  [{r['_source']}]")
"""

FIG12_CAPTION = """\
What a gradient costs, as a multiple of the forward, against $N$, on the fused
lane (`preset="galaxy"`). **Left, the headline (solid):** `jax.value_and_grad` of
$L=\\sum w\\cdot a$ through `differentiable_step` with respect to positions AND
masses (one reverse pass), over the production step `FusedForceProvider.step` --
both rebuild the topology, so this is what a user pays per gradient step relative
to one simulation step. **Dashed, a second series:** the same ratio on a fixed
topology (`differentiable_accelerations` with its gradient plan over evaluation
only), which isolates the reverse kernels; it is the methodology of the earlier
4.1-4.4x figure and is not the same quantity. The diamond is the multi-GPU point
on the mesh lane (`FusedMeshForce` + `make_mesh_grad_fn`, same loss and timing
protocol); crosses, where measured, are one forward-mode `jax.jvp` direction over
the step. **Right:** the absolute times behind the ratios. Every program is
jitted with every array an argument and compiled before timing; ratios use the
minima of interleaved series. A row whose capacity or gradient verdict failed,
whose card was shared, or that ran on the CPU route (interpreted kernels) is not
a measurement and is not plotted. Values from
`bench/results/differentiability/autodiff_overhead*.json`.
"""

# --------------------------------------------------------------------------- #
# figure 13 -- FD vs autodiff
# --------------------------------------------------------------------------- #

FIG13 = r"""
art = jsonio.read_result("differentiability/grad_correctness.json")
cfg, data = art["config"], art["data"]
recs = [r for r in data["records"] if jsonio.plottable(r)]
bad = [r for r in data["records"] if not jsonio.plottable(r)]
oracle = [o for o in (data.get("oracle") or []) if jsonio.plottable(o)]

# The x axis is the MAC's own knob (mac_param), one panel per criterion: theta
# for the geometric "dehnen", adaptive_eps (log) for "dehnen_error".
MACS = [("dehnen", r"opening angle $\theta$ (geometric MAC)", "linear"),
        ("dehnen_error", r"adaptive_eps $\epsilon$ (dehnen_error MAC)", "log")]
macs = [m for m in MACS if any(r.get("mac_type") == m[0] for r in recs)]
wrts = list(cfg.get("wrt") or sorted({r["wrt"] for r in recs}))

ncols = max(1, len(macs)) + 1
fig, axes = style.figure(width=style.TWO_COL, height=2.8, ncols=ncols)
axes = np.atleast_1d(axes)

if macs:
    for ax, (mac, xlabel, scale) in zip(axes, macs):
        for wi, wrt in enumerate(wrts):
            sel = sorted((r for r in recs if r["mac_type"] == mac and r["wrt"] == wrt),
                         key=lambda r: r["mac_param"])
            if not sel:
                continue
            color = style.entity_color(wrt, wi)
            # frozen topology: autodiff vs FD of the SAME function -- the autodiff test
            ax.plot([r["mac_param"] for r in sel], [r["frozen_rel_l2"] for r in sel],
                    marker=style.MARKERS[wi % len(style.MARKERS)], color=color,
                    label=f"d/d {wrt}, frozen topology")
            # full pipeline (rebuild at x +- h), on samples whose topology did not
            # switch; the switched ones are excluded and counted
            full = [r for r in sel if r.get("full_pipeline_rel_l2") is not None]
            if full:
                ax.plot([r["mac_param"] for r in full],
                        [r["full_pipeline_rel_l2"] for r in full],
                        marker=style.MARKERS[wi % len(style.MARKERS)], linestyle="--",
                        color=color, markerfacecolor="white",
                        label=f"d/d {wrt}, full pipeline")
            for r in sel:
                if r.get("full_pipeline_samples"):
                    y = r.get("full_pipeline_rel_l2") or r["frozen_rel_l2"]
                    ax.annotate("%d/%d switched" % (r.get("full_pipeline_switched", 0),
                                                    r["full_pipeline_samples"]),
                                (r["mac_param"], y), textcoords="offset points",
                                xytext=(3, -8), fontsize=4.8, color=style.INK_MUTED)
        ax.set_xscale(scale); ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("relative $L_2$, autodiff vs FD")
        style.finish(ax, legend_kwargs={"loc": "best", "fontsize": 5.4})
else:
    style.no_data(axes[0], "no valid FD rows",
                  f"{len(bad)} row(s) with a failed verdict or an error")

# -- the oracle: the FMM's gradient against the exact direct sum's ---------- #
ax = axes[-1]
if oracle:
    oracle = sorted(oracle, key=lambda o: o["order"])
    for i, (key, label) in enumerate((("grad_x_rel_l2", "gradient, d/d positions"),
                                      ("grad_m_rel_l2", "gradient, d/d masses"),
                                      ("force_rel_l2", "force vs A4 reference"))):
        pts = [o for o in oracle if o.get(key) is not None]
        if pts:
            ax.plot([o["order"] for o in pts], [o[key] for o in pts],
                    marker=style.MARKERS[i], linestyle="--" if key == "force_rel_l2" else "-",
                    color=style.CATEGORICAL[(i + 1) % len(style.CATEGORICAL)], label=label)
    ax.set_yscale("log")
    ax.set_xticks(sorted({o["order"] for o in oracle}))
    ax.set_xlabel("expansion order $p$")
    ax.set_ylabel("relative $L_2$ vs exact fp64 direct sum")
    ax.set_title("FMM vs exact (%s)" % oracle[0].get("mac_type", "?"), fontsize=7)
    style.finish(ax, legend_kwargs={"loc": "best", "fontsize": 5.4})
else:
    style.no_data(ax, "no oracle rows")

fig.tight_layout()
note = jsonio.config_caption(cfg, ["n", "order", "leaf_size", "precision", "device"])
note += f"   FD: {cfg.get('fd_samples')} coords, eps={cfg.get('fd_eps')}"
if bad:
    note += "   not plotted: " + ", ".join(
        f"{r.get('mac_type')} {r.get('mac_param')} {r.get('wrt', '')}".strip() for r in bad)
style.footer(fig, note)
style.save(fig, FIG_DIR / "fig13_grad_correctness.pdf")

for r in data["records"]:
    print(f"{r.get('mac_type', '?'):<13s} {r.get('mac_param')!s:<8s} {r.get('wrt', '?'):<9s} "
          f"frozen={r.get('frozen_rel_l2')} full={r.get('full_pipeline_rel_l2')} "
          f"switched={r.get('full_pipeline_switched')}/{r.get('full_pipeline_samples')} "
          f"far_pairs={r.get('far_pairs')} valid={jsonio.plottable(r)}")
for o in data.get("oracle") or []:
    print(f"oracle p={o.get('order')}: grad_x={o.get('grad_x_rel_l2')} "
          f"grad_m={o.get('grad_m_rel_l2')} force={o.get('force_rel_l2')} "
          f"valid={jsonio.plottable(o)}")
"""

FIG13_CAPTION = """\
Two questions about the gradient, kept apart. **The criterion panels** (one per
MAC, against the MAC's own knob: $\\theta$ for the geometric criterion,
`adaptive_eps` on a log axis for `dehnen_error`): is autodiff the derivative of
the function the FMM computes? Solid: the *frozen-topology* check -- autodiff and
central finite differences of the same function on one pinned topology
(`differentiable_accelerations` on the prepare's topology); this is the test of
autodiff. Dashed: finite differences of the full production step, which rebuilds
the tree at $x\\pm h$, kept only on samples whose rebuilt topology is identical at
$+h$, $-h$ and the centre; the annotation counts the samples whose topology
switched and were excluded -- they measure topology sensitivity (the criterion is
piecewise constant in the positions), not autodiff. **The last panel:** how far
the FMM's gradient is from the exact one -- the autodiff gradient against that of
an exact fp64 direct sum with the solver's pair law, by expansion order, next to
the force's own error against the reference force: the gradient cannot
reasonably be tighter than the force it differentiates. Rows whose capacity or
gradient verdict failed are not plotted. Values from
`bench/results/differentiability/grad_correctness.json`.
"""

# --------------------------------------------------------------------------- #
# figure 08 -- strong scaling
# --------------------------------------------------------------------------- #

MULTIGPU_LOADER = r"""
# Contention on a shared host is additive and intermittent, so a sweep's own
# median can be inflated at any point -- measured: two of three invocations of the
# six-device weak point read 455 and 399 ms against a true 229. The MINIMUM across
# independent invocations is the estimator section 5 quotes, so the figures use it
# too. Invocations are every multigpu/<stem>*.json (bench/multigpu/from_matrix.py
# output); a PCIe run and an NVLink run are separate artifacts and are never
# merged: the minimum is keyed on (interconnect, series, lane, ndev).
def _min_over_invocations(stem):
    arts = jsonio.read_results("multigpu/" + stem + "*.json")
    if not arts:
        raise FileNotFoundError(f"no multigpu/{stem}*.json: run bench/multigpu/from_matrix.py")
    best, cfgs, invalid = {}, {}, []
    for path, art in arts:
        cfg = art["config"]
        link = cfg.get("interconnect") or "unknown"
        cfgs.setdefault(link, cfg)
        for r in art["data"]["records"]:
            if not jsonio.plottable(r) or not r.get("median_s"):
                invalid.append(r)
                continue
            key = (link, r.get("series", "?"), r.get("lane", "mesh"), r["ndev"])
            if key not in best or r["median_s"] < best[key]["median_s"]:
                best[key] = r
    return best, cfgs, invalid


def _why(r):
    # invalid now means a failed verdict, a contended card or a failed row
    text = " ".join(r.get("invalid_reasons") or [r.get("invalid_reason") or "invalid"])
    if "did not complete" in text or text.startswith("rc "):
        return "failed row"
    if "capacity verdict" in text:
        return "failed verdict"
    if "contended" in text or "card load unknown" in text:
        return "contended card"
    if "platform" in text:
        return "not a GPU run"
    return text[:40]


def _invalid_summary(invalid):
    if not invalid:
        return ""
    tally = {}
    for r in invalid:
        tally[_why(r)] = tally.get(_why(r), 0) + 1
    return f"{len(invalid)} row(s) not plotted: " + ", ".join(
        f"{k} x{v}" for k, v in sorted(tally.items()))


def _link_note(cfgs):
    return "   ".join(
        f"[{link}] device {cfg.get('device')}, interconnect {cfg.get('interconnect')}"
        + (" (asserted by operator)" if cfg.get("device_label_asserted_by_operator") else "")
        for link, cfg in sorted(cfgs.items()))

"""

FIG08 = MULTIGPU_LOADER + r"""
best, cfgs, invalid = _min_over_invocations("strong_scaling")
links = sorted(cfgs)
groups = sorted({(k[0], k[1]) for k in best})
any_mesh = any(k[2] == "mesh" for k in best)

fig, axes = style.figure(width=style.TWO_COL, height=2.8, ncols=2)
if any_mesh:
    ndev_all = set()
    for gi, (link, series) in enumerate(groups):
        color = style.CATEGORICAL[(gi + 1) % len(style.CATEGORICAL)]
        name = series + (f" [{link}]" if len(links) > 1 else "")
        mesh = sorted((r for k, r in best.items() if k[:2] == (link, series) and k[2] == "mesh"),
                      key=lambda r: r["ndev"])
        solo = [r for k, r in best.items() if k[:2] == (link, series) and k[2] == "solo"]
        if not mesh:
            continue
        nd = [r["ndev"] for r in mesh]
        ndev_all.update(nd)
        # median_s is a STEP time on mesh rows (force + drift + migration +
        # repartition); the force alone is plotted beside it.
        axes[0].plot(nd, [r["median_s"] for r in mesh], marker=style.MARKERS[gi % 6],
                     color=color, label=name + ", step")
        force = [r for r in mesh if r.get("force_s")]
        if force:
            axes[0].plot([r["ndev"] for r in force], [r["force_s"] for r in force],
                         marker=style.MARKERS[gi % 6], linestyle="--", color=color,
                         markerfacecolor="white", label=name + ", force only")
        # efficiency against the ONE-card mesh row: the same code path now
        ref = next((r for r in mesh if r["ndev"] == 1), mesh[0])
        eff = [(ref["median_s"] * ref["ndev"]) / (r["median_s"] * r["ndev"]) for r in mesh]
        axes[1].plot(nd, eff, marker=style.MARKERS[gi % 6], color=color,
                     label=name + ("" if ref["ndev"] == 1 else f" (ref. {ref['ndev']} cards)"))
        # the single-card lane's row, a reference marker (its time is a FORCE time)
        for s in solo:
            if s.get("force_s"):
                axes[0].scatter([1], [s["force_s"]], marker="*", s=60, color=color, zorder=5,
                                label=name + ", single-card lane (force)")
                m1 = next((r for r in mesh if r["ndev"] == 1 and r.get("force_s")), None)
                if m1:
                    axes[1].scatter([1], [s["force_s"] / m1["force_s"]], marker="*", s=60,
                                    color=color, zorder=5,
                                    label="single-card lane / 1-card mesh, force")
    ticks = sorted(ndev_all)
    for ax in axes:
        ax.set_xticks(ticks)
        ax.set_xlabel("devices")
    axes[0].set_ylabel("time per step [s]")
    axes[0].set_yscale("log")
    axes[0].set_title("wall clock at fixed $N$", fontsize=8)
    style.finish(axes[0], legend_kwargs={"loc": "best", "fontsize": 5.2})
    axes[1].axhline(1.0, linestyle=":", linewidth=0.8, color="0.5", label="ideal")
    top = max([1.15] + [float(np.max(l.get_ydata())) * 1.1 for l in axes[1].get_lines()
                         if len(l.get_ydata())])
    axes[1].set_ylim(0, top)
    axes[1].set_ylabel("parallel efficiency (ref. 1-card mesh)")
    axes[1].set_title("efficiency", fontsize=8)
    style.finish(axes[1], legend_kwargs={"loc": "best", "fontsize": 5.2})
else:
    for ax in axes:
        style.no_data(ax, detail=_invalid_summary(invalid))

fig.tight_layout()
cfg0 = cfgs[links[0]]
note = jsonio.config_caption(cfg0, ["order", "theta", "leaf_size", "preset"]) + "   " + _link_note(cfgs)
if invalid:
    note += "   " + _invalid_summary(invalid)
style.footer(fig, note)
style.save(fig, FIG_DIR / "fig08_strong_scaling.pdf")

for k, r in sorted(best.items()):
    print(f"{k}: n={r.get('n')} per_dev={r.get('per_device_n')} step={r.get('step_s')} "
          f"force={r.get('force_s')} median_s({r.get('median_s_is')})={r.get('median_s')}")
for r in invalid:
    print(f"NOT PLOTTED {r.get('tag')}: {'; '.join(r.get('invalid_reasons') or [])}")
"""

FIG08_CAPTION = """\
Strong scaling at fixed total $N$ on the fused mesh lane (`MeshSegmentRunner` +
`FusedMeshForce`, `preset="galaxy"`), from the library's scaling matrix
(`bench/multigpu_scaling_matrix.py`, converted by `bench/multigpu/from_matrix.py`).
**Left:** time per step -- one velocity-Verlet step including the force, the
drift, the migration and the repartition between segments -- and, dashed, the
force alone; the star is the single-card lane's row (a force time), a reference
rather than a point of the curve. **Right:** parallel efficiency against the
one-card MESH row, which is now the same code path as the multi-card rows; the
star is the single-card lane's force time over the one-card mesh's. Each point is
the minimum over independent invocations. A point is plotted only when it is
valid: a row is invalid when its capacity verdict failed (an overflowed list
truncates the force, so the run is a fast wrong answer, not a slow right one),
when its cards were shared with another process, or when the row failed to
complete; the footer counts the excluded rows by reason. Runs on different
interconnects (PCIe, NVLink) are separate artifacts and separate lines, never
merged; the footer states each run's device and interconnect.\
"""

# --------------------------------------------------------------------------- #
# figure 09 -- weak scaling
# --------------------------------------------------------------------------- #

FIG09 = MULTIGPU_LOADER + r"""
best, cfgs, invalid = _min_over_invocations("weak_scaling")
links = sorted(cfgs)
groups = sorted({(k[0], k[1]) for k in best})
any_mesh = any(k[2] == "mesh" for k in best)

fig, axes = style.figure(width=style.TWO_COL, height=2.8, ncols=2)
if any_mesh:
    ndev_all = set()
    for gi, (link, series) in enumerate(groups):
        color = style.CATEGORICAL[(gi + 1) % len(style.CATEGORICAL)]
        name = series + (f" [{link}]" if len(links) > 1 else "")
        mesh = sorted((r for k, r in best.items() if k[:2] == (link, series) and k[2] == "mesh"),
                      key=lambda r: r["ndev"])
        solo = [r for k, r in best.items() if k[:2] == (link, series) and k[2] == "solo"]
        if not mesh:
            continue
        nd = [r["ndev"] for r in mesh]
        ndev_all.update(nd)
        # throughput = N / step time (from_matrix's throughput_particles_per_s):
        # perfect weak scaling is linear in the device count
        thru = [r["throughput_particles_per_s"] for r in mesh]
        ref = next((r for r in mesh if r["ndev"] == 1), mesh[0])
        axes[0].plot(nd, thru, marker=style.MARKERS[gi % 6], color=color, label=name)
        axes[0].plot(nd, [ref["throughput_particles_per_s"] * d / ref["ndev"] for d in nd],
                     linestyle=":", linewidth=0.8, color=color,
                     label=name + " ideal" + ("" if ref["ndev"] == 1 else f" (ref. {ref['ndev']} cards)"))
        # time per step: flat is ideal
        axes[1].plot(nd, [r["median_s"] for r in mesh], marker=style.MARKERS[gi % 6],
                     color=color, label=name + ", step")
        axes[1].axhline(ref["median_s"], linestyle=":", linewidth=0.8, color=color)
        for s in solo:
            if s.get("force_s"):
                axes[1].scatter([1], [s["force_s"]], marker="*", s=60, color=color, zorder=5,
                                label=name + ", single-card lane (force)")
    ticks = sorted(ndev_all)
    for ax in axes:
        ax.set_xticks(ticks)
        ax.set_xlabel("devices")
    axes[0].set_ylabel("throughput per step [particles s$^{-1}$]")
    axes[0].set_title("throughput at fixed load per device", fontsize=8)
    style.finish(axes[0], legend_kwargs={"loc": "best", "fontsize": 5.4})
    axes[1].set_ylabel("time per step [s]")
    axes[1].set_title("cost per step (flat is ideal)", fontsize=8)
    style.finish(axes[1], legend_kwargs={"loc": "best", "fontsize": 5.4})
else:
    for ax in axes:
        style.no_data(ax, detail=_invalid_summary(invalid))

fig.tight_layout()
cfg0 = cfgs[links[0]]
note = jsonio.config_caption(cfg0, ["order", "theta", "leaf_size", "preset"])
note += f"   {cfg0.get('per_device_n_fixed')} particles/device   " + _link_note(cfgs)
if invalid:
    note += "   " + _invalid_summary(invalid)
style.footer(fig, note)
style.save(fig, FIG_DIR / "fig09_weak_scaling.pdf")

for k, r in sorted(best.items()):
    print(f"{k}: n={r.get('n')} step={r.get('step_s')} force={r.get('force_s')} "
          f"throughput={r.get('throughput_particles_per_s')}")
for r in invalid:
    print(f"NOT PLOTTED {r.get('tag')}: {'; '.join(r.get('invalid_reasons') or [])}")
"""

FIG09_CAPTION = """\
Weak scaling on the fused mesh lane: the particle count per device is held fixed
and devices are added, so the ideal throughput (dotted, from the one-card mesh
row) is linear in the device count and the ideal time per step is flat.
Throughput is $N$ divided by the time per step (force, drift, migration and
repartition), and each point is the minimum over independent invocations. The
per-device particle count is what the capacity plan is sized against, so this is
the regime the code is built to run in. A point is plotted only when valid (its
capacity verdict held, its cards were free, the row completed); the footer
counts the excluded rows by reason and states the device and interconnect of
each run. PCIe and NVLink runs are separate artifacts and separate lines.\
"""

# --------------------------------------------------------------------------- #
# figure 10 -- communication vs computation on the mesh lane
# --------------------------------------------------------------------------- #

FIG10 = r"""
art = jsonio.read_result("multigpu/comm_overhead.json")
cfg, recs = art["config"], art["data"]["records"]
# A CPU record is meaningless_on_cpu (emulated devices share one CPU and an
# XLA:CPU collective is a thread rendezvous) and is never valid; it proves the
# plumbing only and is not drawn.
ok = sorted((r for r in recs if jsonio.plottable(r) and not r.get("meaningless_on_cpu")
             and r.get("per_step_mesh")), key=lambda r: r["ndev"])
bad = [r for r in recs if r not in ok]

fig, axes = style.figure(width=style.TWO_COL, height=2.8, ncols=2)

# -- left: per-device time per step, compute vs exposed collective ----------- #
# Max over devices (the slowest device sets the step). Bars stack the compute
# union and the EXPOSED collective time (collective with no compute running:
# what a faster interconnect could remove); the outline is the busy union.
# Per step (force + drift + migration + repartition) and, hatched, per force call.
ax = axes[0]
if ok:
    x = np.arange(len(ok), dtype=float)
    blocks = [("per_step_mesh", "per step", 0.0, None)]
    if any(r.get("per_force_call_mesh") for r in ok):
        blocks = [("per_step_mesh", "per step", -0.2, None),
                  ("per_force_call_mesh", "per force call", 0.2, "////")]
    width = 0.36 if len(blocks) > 1 else 0.6
    for key, label, dx, hatch in blocks:
        comp = np.array([((r.get(key) or {}).get("compute_us_max") or 0.0) / 1e3 for r in ok])
        expo = np.array([((r.get(key) or {}).get("exposed_collective_us_max") or 0.0) / 1e3 for r in ok])
        busy = np.array([((r.get(key) or {}).get("busy_us_max") or 0.0) / 1e3 for r in ok])
        ax.bar(x + dx, comp, width=width, color=style.CATEGORICAL[1], hatch=hatch,
               edgecolor="white", linewidth=0.6, zorder=3, label=f"compute, {label}")
        ax.bar(x + dx, expo, bottom=comp, width=width, color=style.CATEGORICAL[2],
               hatch=hatch, edgecolor="white", linewidth=0.6, zorder=3,
               label=f"exposed collective, {label}")
        ax.scatter(x + dx, busy, marker="_", s=80, color=style.INK, zorder=4,
                   label=f"busy (any event), {label}")
        for xi, r in zip(x + dx, ok):
            frac = (r.get(key) or {}).get("exposed_collective_over_busy_max")
            if frac is not None:
                ax.text(xi, ((r.get(key) or {}).get("busy_us_max") or 0.0) / 1e3,
                        f"{100 * frac:.1f}%", ha="center", va="bottom", fontsize=5.4,
                        color=style.INK_MUTED)
    ax.set_xticks(x)
    ax.set_xticklabels([str(r["ndev"]) for r in ok])
    ax.set_xlabel("devices")
    ax.set_ylabel("device time, max over devices [ms]")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.5)  # headroom for the legend
    ax.grid(True, axis="y"); ax.grid(False, axis="x")
    style.finish(ax, legend_kwargs={"loc": "upper left", "fontsize": 5.0})
else:
    style.no_data(ax, detail="CPU records are meaningless_on_cpu and never valid"
                  if any(r.get("meaningless_on_cpu") for r in recs) else "")

# -- right: collective time by opcode, per step ------------------------------ #
ax = axes[1]
if ok:
    kinds = sorted({k for r in ok for d in (r.get("per_step") or {}).get("devices", {}).values()
                    for k in (d.get("collective_by_kind_us") or {})})
    if kinds:
        x = np.arange(len(ok), dtype=float)
        width = 0.8 / len(kinds)
        for ki, kind in enumerate(kinds):
            vals = [max((d.get("collective_by_kind_us") or {}).get(kind, 0.0)
                        for d in (r.get("per_step") or {}).get("devices", {}).values()) / 1e3
                    for r in ok]
            ax.bar(x + (ki - (len(kinds) - 1) / 2) * width, vals, width=width,
                   color=style.CATEGORICAL[ki % len(style.CATEGORICAL)],
                   edgecolor="white", linewidth=0.4, zorder=3, label=kind)
        ax.set_xticks(x)
        ax.set_xticklabels([str(r["ndev"]) for r in ok])
        ax.set_xlabel("devices")
        ax.set_ylabel("summed kernel time per step, max over devices [ms]")
        ax.grid(True, axis="y"); ax.grid(False, axis="x")
        style.finish(ax, legend_kwargs={"loc": "upper left", "fontsize": 5.2})
    else:
        style.no_data(ax, "no collective events in the trace")
else:
    style.no_data(ax, detail="")

fig.tight_layout()
note = jsonio.config_caption(cfg, ["preset", "order", "theta", "leaf_size", "mac",
                                   "distribution", "device", "seed"])
note += f"   {cfg.get('per_device_n_fixed')} particles/device, migrate={cfg.get('migrate')}"
note += f", command buffers kept={cfg.get('command_buffers_kept')}"
if bad:
    note += "   not plotted: " + "; ".join(
        f"ndev={r.get('ndev')} ({', '.join(x.split(':')[0] for x in r.get('invalid_reasons') or [r.get('error') or 'invalid'])})"
        for r in bad)
style.footer(fig, note)
style.save(fig, FIG_DIR / "fig10_comm_overhead.pdf")

for r in sorted(recs, key=lambda r: r.get("ndev", 0)):
    m = r.get("per_step_mesh") or {}
    f = r.get("per_force_call_mesh") or {}
    print(f"ndev={r.get('ndev')} valid={r.get('valid')} cpu={r.get('meaningless_on_cpu')} "
          f"step: busy={m.get('busy_us_max')} us exposed={m.get('exposed_collective_us_max')} us "
          f"({m.get('exposed_collective_over_busy_max')}); force: busy={f.get('busy_us_max')} "
          f"exposed={f.get('exposed_collective_us_max')}")
    for reason in r.get("invalid_reasons") or []:
        print("    not valid:", reason)
"""

FIG10_CAPTION = """\
Communication against computation on the fused mesh lane
(`MeshSegmentRunner.fused`, the configuration of figures 8 and 9), from a
`jax.profiler` trace of warm steps with no instrumentation inside the program.
Every device event is classified by the opcode of the HLO instruction that
launched it (read from the optimized-HLO dump, so the attribution survives
fusion): collectives (all-to-all, all-gather, all-reduce, collective-permute,
...) against everything else. **Left:** per device and per step, the maximum
over devices of the compute time and of the EXPOSED collective time -- collective
time with no compute event running, which is what a faster interconnect could
remove -- with the busy time marked and the exposed share printed above each
bar; hatched bars are the force call alone (the start program), separating the
force's exchanges from the migration's. **Right:** collective kernel time per
step by opcode. A collective's duration is transfer plus waiting for the slowest
peer, so load imbalance appears here as collective time on the devices that wait:
read it next to figure 11. CUDA graphs are off under tracing. Only valid GPU
records are drawn; a CPU run is plumbing only (`meaningless_on_cpu`). Values
from `bench/results/multigpu/comm_overhead.json`.
"""

# --------------------------------------------------------------------------- #
# figure 11 -- load balance on a clustered distribution
# --------------------------------------------------------------------------- #

FIG11 = r"""
art = jsonio.read_result("multigpu/load_balance.json")
cfg, recs = art["config"], art["data"]["records"]
ok = [r for r in recs if jsonio.plottable(r)]
bad = [r for r in recs if not jsonio.plottable(r)]
dists = [d for d in cfg["distributions"] if any(r["distribution"] == d for r in ok)]

fig, axes = style.figure(width=style.TWO_COL, height=2.7, ncols=2)

# Left: pair-list entries per device at the largest device count. A
# space-filling-curve split balances *particles* by construction, so a uniform
# cube looks perfect whatever the partition does; the clustered case is the one
# that can disagree, because the device holding the dense centre is handed more
# pair-list entries than the ones holding the outskirts.
if ok:
    width = 0.8 / max(1, len(dists))
    ndev_max = 0
    for di, dist in enumerate(dists):
        sel = [r for r in ok if r["distribution"] == dist]
        r = max(sel, key=lambda r: r["ndev"])
        work = r["per_device_work_total"]
        ndev_max = max(ndev_max, len(work))
        xs = [i + (di - (len(dists) - 1) / 2) * width for i in range(len(work))]
        axes[0].bar(xs, work, width=width, label=f"{dist} ({r['ndev']} devices)",
                    color=style.entity_color(dist, di), edgecolor="white", linewidth=0.4)
    axes[0].set_xlabel("device")
    axes[0].set_ylabel("pair-list entries")
    axes[0].set_xticks(range(ndev_max))
    axes[0].set_title("pair-list entries per device", fontsize=8)
    style.finish(axes[0], legend=True, legend_kwargs={"loc": "best", "fontsize": 6.2})

    # Right: imbalance vs device count, busiest over mean (1.0 is perfect): the
    # work proxy next to the particle count the partition actually balances.
    for di, dist in enumerate(dists):
        sel = sorted((r for r in ok if r["distribution"] == dist), key=lambda r: r["ndev"])
        color = style.entity_color(dist, di)
        axes[1].plot([r["ndev"] for r in sel], [r["work_imbalance"] for r in sel],
                     marker=style.MARKERS[di % len(style.MARKERS)], color=color,
                     label=f"{dist}, pair-list entries")
        cnt = [r for r in sel if r.get("count_imbalance") is not None]
        if cnt:
            axes[1].plot([r["ndev"] for r in cnt], [r["count_imbalance"] for r in cnt],
                         marker=style.MARKERS[di % len(style.MARKERS)], linestyle="--",
                         markerfacecolor="white", color=color, label=f"{dist}, particles")
    axes[1].axhline(1.0, linestyle=":", linewidth=0.8, color="0.5")
    axes[1].set_xticks(sorted({r["ndev"] for r in ok}))
    axes[1].set_xlabel("devices")
    axes[1].set_ylabel("busiest device / mean")
    axes[1].set_title("imbalance", fontsize=8)
    style.finish(axes[1], legend=True, legend_kwargs={"loc": "best", "fontsize": 6.0})
else:
    for ax in axes:
        style.no_data(ax, detail=f"{len(recs)} row(s) in load_balance.json, none valid")

note = jsonio.config_caption(cfg, ["order", "leaf_size", "precision", "device"])
note += f"   {cfg.get('per_device_n_fixed')} particles/device"
if bad:
    note += "   not plotted: " + ", ".join(
        f"{r.get('distribution')} ndev={r.get('ndev')}" for r in bad)
fig.tight_layout()
style.footer(fig, note)
style.save(fig, FIG_DIR / "fig11_load_balance.pdf")

for r in sorted(recs, key=lambda r: (r.get("distribution", ""), r.get("ndev", 0))):
    print(f"{r.get('distribution', '?'):<9s} ndev={r.get('ndev')!s:<3s} valid={jsonio.plottable(r)} "
          f"work_imbalance={r.get('work_imbalance')} count_imbalance={r.get('count_imbalance')} "
          f"entries={r.get('per_device_work_total')} {r.get('invalid_reasons') or ''}")
"""

FIG11_CAPTION = """\
Per-device pair-list entries (the sum of the device's four pair lists: a proxy
for its work) for a uniform and a centrally concentrated (Plummer) distribution,
and the resulting imbalance against device count, next to the imbalance of the
particle counts the partition balances. The imbalance is the busiest device's
share divided by the mean, which is the quantity that sets the step time because
every other device waits on it. A uniform cube is balanced by construction under
any reasonable partition, so it is shown as the control; the clustered case is
the one in which balancing particle counts and balancing work come apart. Rows
that are not valid are not plotted and are named in the footer.\
"""

# --------------------------------------------------------------------------- #
# figure 16 -- gradient cost vs free-parameter count (section 7 headline)
# --------------------------------------------------------------------------- #

FIG16 = r"""
art = jsonio.read_result("density_reconstruction/gradient_cost_vs_nparams.json")
cfg, data = art["config"], art["data"]
recs = [r for r in data["records"] if jsonio.plottable(r)]
failed = [r for r in data["records"] if r.get("failed")]
ann = data.get("annotations") or {}


def human(seconds):
    for unit, size in (("yr", 31_557_600.0), ("d", 86_400.0), ("h", 3_600.0),
                       ("min", 60.0), ("s", 1.0)):
        if seconds >= size:
            return "%.1f %s" % (seconds / size, unit)
    return "%.2g s" % seconds


# LATENCY-BOUND ROWS ARE NOT PLOTTED AS RATIOS. Below the point where the FMM
# becomes compute bound, a wall-clock ratio between the forward and the gradient
# reports which graph XLA fused into fewer kernels -- it came out BELOW ONE in
# the leaf-64 sweep, which is arithmetically impossible for a reverse pass. Such
# rows still carry the cost-flat-in-P statement, so they stay in the left panel
# and are excluded only from the ratio panel.
compute_bound = [r for r in recs if not r.get("latency_bound")]
pos = sorted((r for r in recs if r["parameterization"] == "positions"),
             key=lambda r: r["num_free_parameters"])
par = sorted((r for r in recs if r["parameterization"] == "parametric"),
             key=lambda r: r["N"])

fig, axes = style.figure(width=style.TWO_COL, height=2.9, ncols=2)

# -- left: wall-clock against free-parameter count ------------------------- #
ax = axes[0]
if pos:
    P = [r["num_free_parameters"] for r in pos]
    ax.plot(P, [r["forward_seconds"] for r in pos], marker=style.MARKERS[0],
            color=style.ENTITY["forward"], label="forward only")
    ax.plot(P, [r["forward_backward_seconds"] for r in pos], marker=style.MARKERS[1],
            color=style.ENTITY["forward_backward"], label="forward + backward")
    # The parametric arm is the same operator with a far narrower pytree. It is
    # drawn as points, not a curve: it is one parameter count.
    if par:
        ax.scatter([r["num_free_parameters"] for r in par],
                   [r["forward_backward_seconds"] for r in par],
                   marker=style.MARKERS[3], s=18, zorder=5,
                   facecolor="none", edgecolor=style.INK,
                   label="parametric (P = %d), same N" % par[0]["num_free_parameters"])

    # Finite differences, EXTRAPOLATED as (P + 1) forward evaluations of the
    # largest measured N's forward. Never measured; the label says so. The grid
    # runs to 3e8 or to the largest annotated / measured P, whichever is larger.
    fd = ann.get("finite_difference_at") or {}
    ref = ann.get("reference_forward_seconds")
    ref_p = ann.get("reference_num_free_parameters") or max(P)
    if ref:
        top = max([3e8, max(P)] + [float(k) for k in fd])
        fd_P = np.logspace(1, np.log10(top), 40)
        ax.plot(fd_P, (fd_P + 1.0) * ref, linestyle=":", color=style.INK_MUTED,
                label="finite differences, extrapolated")
        # every annotated P on the FD line: filled within the measured P range,
        # open beyond it (there the FD cost is a LOWER bound -- the forward of a
        # larger problem is dearer than the reference's)
        pts = sorted((float(k), v) for k, v in fd.items())
        for p, v in pts:
            beyond = v.get("beyond_measured_P")
            ax.plot([p], [v["seconds"]], "o", markersize=3.0, color=style.INK_MUTED,
                    markerfacecolor="white" if beyond else style.INK_MUTED, zorder=4)
        # The headline: the largest annotated P that is NOT beyond the measured
        # range; if every annotation is beyond it, the smallest, marked ">=".
        inside = [(p, v) for p, v in pts if not v.get("beyond_measured_P")]
        head = inside[-1] if inside else (pts[0] if pts else None)
        if head:
            p, v = head
            k = int(np.floor(np.log10(p)))
            mant = p / 10**k
            ptxt = "$10^{%d}$" % k if abs(mant - 1) < 1e-9 else "$%.3g\\times10^{%d}$" % (mant, k)
            ge = "" if not v.get("beyond_measured_P") else r"$\geq$ "
            ax.annotate("%s parameters:\n%s%s by finite\ndifferences" % (ptxt, ge, human(v["seconds"])),
                        xy=(p, v["seconds"]), xytext=(0.30, 0.55), textcoords="axes fraction",
                        fontsize=6.0, color=style.INK,
                        arrowprops={"arrowstyle": "->", "color": style.INK_MUTED, "lw": 0.6})
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("free parameters $P$")
    ax.set_ylabel("wall-clock per evaluation [s]")
    style.finish(ax, legend=True, legend_kwargs={"loc": "upper left", "fontsize": 5.6})
else:
    style.no_data(ax, "no successful rows",
                  f"{len(data['records'])} row(s) in gradient_cost_vs_nparams.json")

# -- right: the reverse-pass multiple, and memory -------------------------- #
ax = axes[1]
cb = [r for r in compute_bound if r["parameterization"] == "positions"]
if cb:
    Ns = [r["N"] for r in cb]
    ax.plot(Ns, [r["backward_over_forward"] for r in cb], marker=style.MARKERS[0],
            color=style.ENTITY["forward_backward"], label="wall-clock")
    flops = [(r["N"], r.get("backward_over_forward_flops")) for r in cb
             if r.get("backward_over_forward_flops") is not None]
    if flops:
        ax.plot([f[0] for f in flops], [f[1] for f in flops], marker=style.MARKERS[2],
                linestyle="--", color=style.INK_MUTED, label="XLA flop count")
    ax.axhline(3.0, color=style.GRID, lw=0.8, zorder=0)
    ax.text(0.02, 3.0, " 3x", transform=ax.get_yaxis_transform(), va="bottom",
            fontsize=5.6, color=style.INK_MUTED)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("$N$")
    ax.set_ylabel("(forward + backward) / forward")
    memory = [(r["N"], r.get("forward_backward_temp_bytes"))
              for r in pos if r.get("forward_backward_temp_bytes")]
    if memory:
        twin = ax.twinx()
        twin.plot([m[0] for m in memory], [m[1] / 2**30 for m in memory],
                  marker=style.MARKERS[4], linestyle="-.", color=style.CATEGORICAL[0], lw=0.9)
        twin.set_yscale("log")
        twin.set_ylabel("gradient temp memory [GiB]", color=style.CATEGORICAL[0])
        twin.tick_params(axis="y", colors=style.CATEGORICAL[0])
    style.finish(ax, legend=True, legend_kwargs={"loc": "upper left", "fontsize": 5.6})
else:
    style.no_data(ax, "no compute-bound rows",
                  "latency-bound rows are excluded from the ratio")

ceiling = ""
if failed:
    ceiling = "   single-device ceiling: N=%d failed (%s)" % (
        failed[0]["N"], failed[0].get("error_type", "?"))
    print("ceiling:", failed[0]["N"], failed[0].get("error_type"))

fig.tight_layout()
style.footer(fig, "%s, %s, order %d, theta %.2f, leaf %d, M=%d, mode=%s%s" % (
    art["meta"].get("device_kind", "?"), cfg["precision"], cfg["order"], cfg["theta"],
    cfg["leaf_size"], cfg["M"], cfg.get("mode", "?"), ceiling))
style.save(fig, str(FIG_DIR / "fig16_gradient_cost_vs_nparams.pdf"))

for p, v in sorted((float(k), v) for k, v in (ann.get("finite_difference_at") or {}).items()):
    print(f"FD at P={p:.3g}: {human(v['seconds'])}"
          + ("  (beyond measured P: lower bound)" if v.get("beyond_measured_P") else ""))
for kind, s in (data.get("ratio_summary") or {}).items():
    print(kind, {k: v for k, v in s.items() if k != "points"})
"""

FIG16_CAPTION = r"""
Cost of a reverse-mode gradient against the number of free source positions.
**Left:** wall-clock for one forward evaluation and for one
forward-plus-backward, against free-parameter count $P$. Both are flat in $P$ --
the open diamonds are the parametric model evaluated through the *same* operator
at the same $N$, and they land on the high-dimensional points, so a change of $P$
by orders of magnitude changes the cost by about 1%. The dotted line is finite
differences, **extrapolated** as $(P+1)$ forward evaluations from this run's own
measured forward time at its largest $N$; it was not measured, and one-sided
rather than central differences are assumed so the baseline is not inflated.
Circles on it are the annotated parameter counts: filled within the measured $P$
range, open beyond it, where the extrapolation is a lower bound (a larger
problem's forward is dearer). The arrow names the largest annotated $P$ inside
the measured range. **Right:** the reverse-pass multiple against $N$, by
wall-clock and by XLA's flop count, with the gradient's peak temporary memory on
the second axis. Points at which the pipeline is launch-latency rather than
compute bound are excluded from the right panel -- there a wall-clock ratio
measures kernel fusion and not differentiation -- but retained on the left,
where the statement is about $P$. The single-device ceiling in the footer is
measured, by running until it failed.
"""

# --------------------------------------------------------------------------- #
# figure 17 -- reconstruction quality
# --------------------------------------------------------------------------- #

FIG17_HEAD = """\
art = jsonio.read_result("density_reconstruction/reconstruction_runs.json")
cfg, recs = art["config"], art["data"]["records"]
recs = [r for r in recs if jsonio.plottable(r)]

def pick(**want):
    for r in recs:
        if all(r.get(k) == v for k, v in want.items()):
            return r
    return None

ref = dict(initial_guess="perturbed_truth", noise_fraction=cfg["noise_fractions"][0],
           softening=cfg["softenings"][0], perturber="lmc_like", regularized=True)
high = pick(parameterization="positions", **ref)
low = pick(parameterization="parametric", **ref)
unreg = pick(parameterization="positions", **{**ref, "regularized": False})
"""

FIG17_BODY = """\
fig, axes = style.figure(width=style.TWO_COL, height=5.0, ncols=2, nrows=2)

# (a) enclosed mass: truth vs parametric vs high-dimensional -------------- #
ax = axes[0][0]
prof = high["profile_truth"]
ax.plot(prof["radius"], prof["enclosed_mass"], color=style.INK, lw=1.3, label="truth")
ax.plot(high["profile_initial"]["radius"], high["profile_initial"]["enclosed_mass"],
        color=style.GRID, lw=1.0, label="initial guess")
if low is not None:
    ax.plot(low["profile_reconstructed"]["radius"],
            low["profile_reconstructed"]["enclosed_mass"],
            marker=style.MARKERS[1], ms=2.4, color=style.CATEGORICAL[0],
            label="parametric (P=%d)" % low["num_free_parameters"])
ax.plot(high["profile_reconstructed"]["radius"],
        high["profile_reconstructed"]["enclosed_mass"],
        marker=style.MARKERS[0], ms=2.4, color=style.ENTITY["positions"],
        label="positions (P=%d)" % high["num_free_parameters"])
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("$r$"); ax.set_ylabel("enclosed mass $M(<r)$")
style.finish(ax, legend=True, legend_kwargs={"loc": "upper left", "fontsize": 5.6})

# (b) field residual before/after, and the noise floor -------------------- #
ax = axes[0][1]
labels, before, after, floors = [], [], [], []
for label, run in (("parametric", low), ("positions", high), ("unregularised", unreg)):
    if run is None:
        continue
    labels.append(label)
    before.append(run["field_residual_before"]["rel_l2"])
    after.append(run["field_residual_after"]["rel_l2"])
    floors.append(run["field_residual_after"].get("noise_floor_rel_l2"))
x = np.arange(len(labels))
ax.bar(x - 0.18, before, width=0.34, color=style.GRID, label="before")
ax.bar(x + 0.18, after, width=0.34, color=style.ENTITY["positions"], label="after")
for i, floor in enumerate(floors):
    if floor:
        ax.plot([i - 0.4, i + 0.4], [floor, floor], color=style.CATEGORICAL[2],
                lw=1.0, ls="--", label="noise floor" if i == 0 else None)
ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=5.8)
ax.set_ylabel("field residual, relative $L_2$")
style.finish(ax, legend=True, legend_kwargs={"loc": "upper right", "fontsize": 5.6})

# (c) shell density, truth vs reconstruction ------------------------------- #
ax = axes[1][0]
ax.plot(prof["radius"], prof["shell_density"], color=style.INK, lw=1.3, label="truth")
ax.plot(high["profile_reconstructed"]["radius"],
        high["profile_reconstructed"]["shell_density"],
        marker=style.MARKERS[0], ms=2.4, color=style.ENTITY["positions"],
        label="reconstruction")
if unreg is not None:
    ax.plot(unreg["profile_reconstructed"]["radius"],
            unreg["profile_reconstructed"]["shell_density"],
            marker=style.MARKERS[2], ms=2.4, ls="--", color=style.CATEGORICAL[2],
            label="unregularised")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("$r$"); ax.set_ylabel(r"shell density $\\rho(r)$")
style.finish(ax, legend=True, legend_kwargs={"loc": "lower left", "fontsize": 5.6})

# (d) the degeneracy, stated as numbers ----------------------------------- #
# Panel (d) is the unregularised run. What it must show is that the FIELD can be
# fitted while the DENSITY is not recovered -- so it plots both, per run, rather
# than a picture of particles that would invite the eye to judge by clumpiness.
ax = axes[1][1]
rows = [(l, r) for l, r in (("parametric", low), ("positions", high),
                            ("unregularised", unreg)) if r is not None]
fx = [r["field_residual_after"]["rel_l2"] for _, r in rows]
dx = [r["density_after"]["grid_rel_l2"] for _, r in rows]
for i, (label, _) in enumerate(rows):
    ax.scatter(fx[i], dx[i], marker=style.MARKERS[i], s=26,
               color=style.CATEGORICAL[i % len(style.CATEGORICAL)], label=label)
lim = [min(fx + dx) * 0.6, max(fx + dx) * 1.6]
ax.plot(lim, lim, color=style.GRID, lw=0.8, zorder=0)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("field residual (primary)")
ax.set_ylabel("density disagreement (secondary)")
style.finish(ax, legend=True, legend_kwargs={"loc": "upper left", "fontsize": 5.6})

fig.tight_layout()
style.footer(fig, "%s, N=%d, M=%d, %d iterations, softening %g, noise %g" % (
    art["meta"]["device_kind"], high["N"], high["M"], high["iterations"],
    high["softening"], high["noise_fraction"]))
style.save(fig, str(FIG_DIR / "fig17_reconstruction_quality.pdf"))
"""

FIG17 = guard_empty(
    FIG17_HEAD,
    "recs and high is not None",
    "fig17_reconstruction_quality.pdf",
    "no successful run, or no reference high-dimensional run, in reconstruction_runs.json",
    FIG17_BODY,
)

FIG17_CAPTION = r"""
Reconstruction quality. **(a)** Enclosed-mass profile: truth, the initial guess,
the parametric fit and the high-dimensional fit. **(b)** Field-space residual
before and after each fit, with the noise floor marked -- a residual at the
floor has extracted everything the data holds, and driving it lower is fitting
the noise realisation. **(c)** Shell density, including the deliberately
unregularised run. **(d)** The degeneracy stated quantitatively: field residual
against density disagreement, with the diagonal drawn. Points below the diagonal
have fitted the field better than they have recovered the density. This is the
section's central caveat and not an artefact -- recovering discrete source
positions from external field samples is strongly ill-posed and has continuous
degeneracies, so a small field residual is *not* evidence that the mass
distribution has been recovered. Per-particle position error is not shown: the
sources are equal-mass and therefore interchangeable, which makes it close to
meaningless.
"""


# --------------------------------------------------------------------------- #
# figure 18 -- convergence and the initial-guess sweep
# --------------------------------------------------------------------------- #

FIG18_HEAD = """\
art = jsonio.read_result("density_reconstruction/reconstruction_runs.json")
cfg, recs = art["config"], art["data"]["records"]
recs = [r for r in recs if jsonio.plottable(r)]
"""

FIG18_BODY = """\
fig, axes = style.figure(width=style.TWO_COL, height=2.9, ncols=2)

# -- left: loss against iteration, one curve per initial guess ------------- #
ax = axes[0]
guesses = [g for g in cfg["initial_guesses"]]
for i, guess in enumerate(guesses):
    sel = [r for r in recs if r["parameterization"] == "positions"
           and r["initial_guess"] == guess and r["regularized"]]
    if not sel:
        continue
    run = sel[0]
    trace = run["loss_trace"]
    ax.plot([t["iteration"] for t in trace], [t["loss"] for t in trace],
            color=style.CATEGORICAL[i % len(style.CATEGORICAL)],
            label=guess.replace("_", " "))
ax.set_yscale("log")
ax.set_xlabel("iteration"); ax.set_ylabel("loss (field residual + penalties)")
style.finish(ax, legend=True, legend_kwargs={"loc": "upper right", "fontsize": 5.6})

# -- right: the divergence -- field improves, density saturates ------------ #
# This is fig18's content. Plotted as the RATIO of each metric to its own
# starting value, so two quantities in different units share an axis honestly.
ax = axes[1]
for i, kind in enumerate(("parametric", "positions")):
    sel = sorted((r for r in recs if r["parameterization"] == kind and r["regularized"]),
                 key=lambda r: r["num_free_parameters"])
    if not sel:
        continue
    field_gain = [r["field_residual_after"]["rel_l2"] / r["field_residual_before"]["rel_l2"]
                  for r in sel]
    dens_gain = [r["density_after"]["grid_rel_l2"] / r["density_before"]["grid_rel_l2"]
                 for r in sel]
    ax.scatter(field_gain, dens_gain, marker=style.MARKERS[i], s=24,
               color=style.CATEGORICAL[i % len(style.CATEGORICAL)], label=kind)
ax.plot([1e-3, 2.0], [1e-3, 2.0], color=style.GRID, lw=0.8, zorder=0)
ax.axhline(1.0, color=style.GRID, lw=0.6, zorder=0)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("field residual, after / before")
ax.set_ylabel("density disagreement, after / before")
style.finish(ax, legend=True, legend_kwargs={"loc": "lower right", "fontsize": 5.6})

fig.tight_layout()
style.footer(fig, "%s, %d runs, N in %s, %d iterations" % (
    art["meta"]["device_kind"], len(recs), cfg["n"], cfg["iterations"]))
style.save(fig, str(FIG_DIR / "fig18_convergence_and_degeneracy.pdf"))
"""

FIG18 = guard_empty(
    FIG18_HEAD,
    "recs",
    "fig18_convergence_and_degeneracy.pdf",
    "no successful run in reconstruction_runs.json",
    FIG18_BODY,
)

FIG18_CAPTION = r"""
Convergence, and the sensitivity to where the fit starts. **Left:** loss against
iteration for the high-dimensional fit from each of the four initial guesses --
a small perturbation of truth, an isotropised truth, a structurally wrong smooth
analytic model, and a naive uniform sphere. The loss is non-convex in the
positions, so the spread between these curves is a result in its own right and
not a nuisance. **Right:** the divergence that states the degeneracy
quantitatively. Each point is one run, plotting how much the field residual
improved against how much the density disagreement improved, each relative to
its own starting value. Points to the right of the diagonal improved the field
by more than they improved the density; points near the horizontal line at one
did not recover the density at all despite fitting the field. The
high-dimensional arm has vastly more freedom to move mass around at fixed field
than the parametric arm, and this is where that shows.
"""


# --------------------------------------------------------------------------- #
# figure 19 -- topology switching (the honest methods figure)
# --------------------------------------------------------------------------- #

FIG19_HEAD = """\
art = jsonio.read_result("density_reconstruction/topology_switching.json")
cfg, recs = art["config"], art["data"]["records"]
recs = [r for r in recs if jsonio.plottable(r)]

def rate(r, name):
    return (r.get("switch_summary") or {}).get("intensive", {}).get("mean", {}).get(name)
"""

FIG19_BODY = """\
fig, axes = style.figure(width=style.TWO_COL, height=5.0, ncols=2, nrows=2)

# (a) THE METRIC PANEL: intensive rates resolve, the extensive one saturates. #
ax = axes[0][0]
base_lr = min(r["learning_rate"] for r in recs)
sel = sorted((r for r in recs if r["learning_rate"] == base_lr
              and r["rebuild_cadence"] == 1), key=lambda r: r["N"])
Ns = [r["N"] for r in sel]
for i, (name, label) in enumerate((
        ("near_set_churn", "near-field source set (intensive)"),
        ("near_pair_churn", "near leaf-pair set"),
        ("leaf_churn", "leaf membership"),
        ("slot_churn", "Morton slot"))):
    values = [rate(r, name) for r in sel]
    if all(v is None for v in values):
        continue
    ax.plot(Ns, [v if v is not None else np.nan for v in values],
            marker=style.MARKERS[i % len(style.MARKERS)],
            color=style.CATEGORICAL[i % len(style.CATEGORICAL)], label=label)
ax.plot(Ns, [(r["switch_summary"] or {}).get("extensive", {}).get("switch_rate")
             for r in sel], marker="x", ls=":", color=style.INK,
        label="extensive 'anything changed?'")
ax.set_xscale("log"); ax.set_ylim(-0.04, 1.10)
ax.set_xlabel("$N$"); ax.set_ylabel("churn per rebuild")
style.finish(ax, legend=True, legend_kwargs={"loc": "lower right", "fontsize": 5.2})

# (b) cadence: how stale may the interaction list be? --------------------- #
ax = axes[0][1]
for i, n in enumerate(sorted({r["N"] for r in recs})):
    sel = sorted((r for r in recs if r["N"] == n and r["learning_rate"] == base_lr),
                 key=lambda r: r["rebuild_cadence"])
    if len(sel) < 2:
        continue
    ks = [r["rebuild_cadence"] for r in sel]
    ax.plot(ks, [rate(r, "near_set_churn") for r in sel],
            marker=style.MARKERS[i % len(style.MARKERS)],
            color=style.CATEGORICAL[i % len(style.CATEGORICAL)],
            label="N=%d, interaction set" % n)
    base = sel[0]["final_loss"]
    ax.plot(ks, [r["final_loss"] / base for r in sel], marker="x", ls="--",
            color=style.CATEGORICAL[i % len(style.CATEGORICAL)],
            label="N=%d, final loss / loss(k=1)" % n)
    # The loss jump at a rebuild, in units of what one step achieves. Below one
    # means switching costs less than a step gains -- which is the claim.
    ratios = [(r.get("loss_continuity") or {}).get("jump_over_step_improvement")
              for r in sel]
    if any(v is not None for v in ratios):
        ax.plot(ks, [v if v is not None else np.nan for v in ratios], marker="+",
                ls=":", color=style.CATEGORICAL[i % len(style.CATEGORICAL)],
                label="N=%d, jump / step improvement" % n)
ax.set_xscale("log", base=2)
ax.set_xlabel("rebuild cadence $k$"); ax.set_ylabel("churn, and relative final loss")
style.finish(ax, legend=True, legend_kwargs={"loc": "center left", "fontsize": 5.2})
# The cost side of the cadence trade: a rebuild against the gradient step it
# precedes (eager path, dispatch included), from each N's smallest-cadence run.
cost = {}
for r in sorted(recs, key=lambda r: r["rebuild_cadence"]):
    pog = (r.get("rebuild_cost") or {}).get("prepare_over_gradient")
    if r["learning_rate"] == base_lr and pog is not None and r["N"] not in cost:
        cost[r["N"]] = pog
if cost:
    ax.text(0.98, 0.55, "rebuild / gradient step\\n"
            + "\\n".join("N=%d: %.2f" % (n, v) for n, v in sorted(cost.items())),
            transform=ax.transAxes, ha="right", va="bottom", fontsize=5.0,
            color=style.INK_MUTED)

# (c) loss continuity across a switch, against the progress a step makes --- #
ax = axes[1][0]
pts = [(r["N"], r["rebuild_cadence"], r["loss_continuity"]["median_relative_jump"],
        r["loss_continuity"]["max_relative_jump"])
       for r in recs if r.get("loss_continuity")
       and r["loss_continuity"].get("median_relative_jump") is not None]
if pts:
    for i, n in enumerate(sorted({p[0] for p in pts})):
        sub = sorted((p for p in pts if p[0] == n), key=lambda p: p[1])
        ax.plot([p[1] for p in sub], [p[2] for p in sub],
                marker=style.MARKERS[i % len(style.MARKERS)],
                color=style.CATEGORICAL[i % len(style.CATEGORICAL)],
                label="N=%d, median" % n)
        ax.plot([p[1] for p in sub], [p[3] for p in sub], marker="x", ls=":",
                color=style.CATEGORICAL[i % len(style.CATEGORICAL)],
                label="N=%d, max" % n)
ax.set_xscale("log", base=2); ax.set_yscale("log")
ax.set_xlabel("rebuild cadence $k$")
ax.set_ylabel("loss jump at a rebuild, relative")
style.finish(ax, legend=True, legend_kwargs={"loc": "upper left", "fontsize": 5.2})

# (d) the contract, and how far the gradient moves across a rebuild -------- #
# NOT a finite difference straddling the switch: that divides a topology-induced
# loss offset by 2*eps, diverges as eps -> 0, and read 5e3 in the first version
# of this figure. The artifact keeps its eps-scaling demonstration; what belongs
# on a plot is the gradient difference, which is bounded and comparable to the
# Yggdrax exactness result.
ax = axes[1][1]
fd = [r for r in recs if r.get("fd_agreement")]
if fd:
    x = np.arange(len(fd))
    ax.plot(x, [r["fd_agreement"]["pinned_median_rel"] for r in fd],
            marker=style.MARKERS[0], color=style.ENTITY["positions"],
            label="FD vs autodiff, pinned epoch")
    delta = [r["fd_agreement"].get("gradient_delta_rel_across_rebuild") for r in fd]
    if any(v is not None for v in delta):
        ax.plot(x, [v if v is not None else np.nan for v in delta],
                marker=style.MARKERS[2], ls="--", color=style.CATEGORICAL[2],
                label="gradient change across a rebuild")
    ax.set_xticks(x)
    ax.set_xticklabels(["%d/k%d" % (r["N"], r["rebuild_cadence"]) for r in fd],
                       rotation=60, fontsize=4.6)
ax.set_yscale("log")
ax.set_ylabel("relative difference")
style.finish(ax, legend=True, legend_kwargs={"loc": "upper left", "fontsize": 5.2})

fig.tight_layout()
style.footer(fig, "%s, leaf %d, order %d, theta %.2f, %d iterations, lr %g" % (
    art["meta"]["device_kind"], cfg["leaf_size"], cfg["order"], cfg["theta"],
    cfg["iterations"], base_lr))
style.save(fig, str(FIG_DIR / "fig19_topology_switching.pdf"))
"""

FIG19 = guard_empty(
    FIG19_HEAD,
    "recs",
    "fig19_topology_switching.pdf",
    "no successful run in topology_switching.json",
    FIG19_BODY,
)

FIG19_CAPTION = r"""
What a per-iteration tree rebuild does to a gradient descent -- the section's
second substantive result, and the first high-dimensional evidence that
per-iteration rebuilds do not obstruct convergence for an inference objective
through an FMM. **(a)** Why the rate is reported per particle. The extensive
"did the discrete structure change at all?" counter reads exactly one at every
$N$ and carries no information; the intensive rates resolve the structure. The
top curve to read is the near-field *source set* churn -- the fraction of the
sources reaching a given particle by direct summation that changed -- which is
the interaction-list question, and which the leaf-pair and Morton-slot rates
both overstate badly. **(b)** Cadence: the interaction list becomes almost
entirely stale as $k$ grows while the final loss does not move, so $k>1$ is
usable, and it is this measurement rather than any appeal to ordering stability
that says so. **(c)** The loss discontinuity at a rebuild boundary, measured at
*fixed positions* under the outgoing and incoming topologies so it isolates the
topology change from the optimiser's step. **(d)** Finite differences against
autodiff within one topology epoch, where they agree to $\sim10^{-9}$ -- the
fixed-topology contract of Sect.~2 measured rather than argued -- beside the
relative change in the *gradient itself* when the topology is rebuilt at the
same positions. The pinned arm pins the interaction-list selection as well as
the tree; pinning only the tree leaves a residual that reads as a gradient bug
and is not one. A finite difference whose two evaluations straddle a switch is
deliberately not plotted: it divides a topology-induced loss offset by the step
size, so it diverges as the step shrinks and reports the step rather than the
pipeline. Cited alongside, and not confirmed by, the Yggdrax rebuild
precedent, whose objective is geometric and whose operator is a tree ordering
rather than an FMM with an acceptance criterion -- so its rates and these
measure different things, and its curve is deliberately not plotted here.
"""


# --------------------------------------------------------------------------- #
# figure 20 -- multi-GPU reconstruction scaling
# --------------------------------------------------------------------------- #

FIG20 = r"""
art = jsonio.read_result("density_reconstruction/multigpu_scaling.json")
cfg, data = art["config"], art["data"]
recs = [r for r in data["records"] if jsonio.plottable(r)]
failed = [r for r in data["records"] if r.get("failed")]
ceiling = data.get("ceiling", [])

fig, axes = style.figure(width=style.TWO_COL, height=2.9, ncols=2)

# -- left: strong scaling at fixed parameter count ------------------------- #
# ndev = 1 is a one-device MESH point now, so the ideal line's baseline is on
# the same code path as every other point.
ax = axes[0]
if recs:
    sel = sorted(recs, key=lambda r: r["num_devices"])
    ndev = [r["num_devices"] for r in sel]
    wall = [r["timing"]["wall_seconds"] for r in sel]
    base = next((r for r in sel if r["num_devices"] == 1), sel[0])
    b_d, b_w = base["num_devices"], base["timing"]["wall_seconds"]
    ax.plot(ndev, wall, marker=style.MARKERS[0], color=style.ENTITY["gpu"],
            label="measured")
    ax.plot(ndev, [b_w * b_d / d for d in ndev], ls=":", color=style.INK_MUTED,
            label="ideal (from %d device%s)" % (b_d, "" if b_d == 1 else "s"))
    for r in failed:
        ax.axvline(r["num_devices"], color=style.CATEGORICAL[2], lw=0.6, ls="--")
        ax.text(r["num_devices"], 0.98, " %s" % r.get("failure_kind", "failed"),
                transform=ax.get_xaxis_transform(), rotation=90, va="top",
                fontsize=5.0, color=style.CATEGORICAL[2])
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks(ndev); ax.set_xticklabels([str(d) for d in ndev])
    ax.set_xlabel("devices"); ax.set_ylabel("fit wall-clock [s]")
    style.finish(ax, legend=True, legend_kwargs={"loc": "lower left", "fontsize": 5.6})
else:
    style.no_data(ax, "no successful scaling rows",
                  f"{len(data['records'])} row(s), none plottable")

# -- right: the ceiling, measured by running until it broke ---------------- #
# Only an allocator refusal ("out_of_memory") is a ceiling. A "verdict" failure
# is the operator refusing a placement whose lists overflowed: a capacity
# setting, NOT a ceiling, and drawn as such.
ax = axes[1]
if ceiling:
    ran, oom, other = {}, [], []
    for r in ceiling:
        if not r.get("failed"):
            ran.setdefault(r["num_devices"], []).append(r["num_free_parameters"])
        elif r.get("failure_kind") == "out_of_memory":
            oom.append(r)
        else:
            other.append(r)
    devices = sorted(ran)
    if devices:
        ax.plot(devices, [max(ran[d]) for d in devices], marker=style.MARKERS[1],
                color=style.ENTITY["gpu"], label="largest $P$ that ran")
    if oom:
        ax.scatter([r["num_devices"] for r in oom], [r["num_free_parameters"] for r in oom],
                   marker="x", s=26, color=style.CATEGORICAL[2], zorder=5,
                   label="out of memory (the ceiling)")
    if other:
        ax.scatter([r["num_devices"] for r in other], [r["num_free_parameters"] for r in other],
                   marker="^", s=22, facecolor="none", edgecolor=style.INK_MUTED, zorder=5,
                   label="failed, not a ceiling (%s)"
                   % ", ".join(sorted({r.get("failure_kind", "?") for r in other})))
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    alld = sorted({r["num_devices"] for r in ceiling})
    ax.set_xticks(alld); ax.set_xticklabels([str(d) for d in alld])
    ax.set_xlabel("devices"); ax.set_ylabel("free parameters $P$")
    style.finish(ax, legend=True, legend_kwargs={"loc": "upper left", "fontsize": 5.6})
else:
    style.no_data(ax, "no ceiling ladder in this artifact")

fig.tight_layout()
style.footer(fig, "%s, %s sharding, lane %s, N=%s, %d iterations, leaf %d" % (
    art["meta"].get("device_kind", "?"), cfg.get("sharding_mode", "?"), cfg.get("lane", "?"),
    cfg["n"][0] if isinstance(cfg["n"], list) else cfg["n"],
    cfg["iterations"], cfg["leaf_size"]))
style.save(fig, str(FIG_DIR / "fig20_multigpu_reconstruction_scaling.pdf"))

for r in data["records"]:
    print({k: r.get(k) for k in ("num_devices", "num_free_parameters", "failed",
                                 "failure_kind", "skipped")},
          (r.get("timing") or {}).get("wall_seconds"))
for r in ceiling:
    print("ceiling", r.get("num_devices"), r.get("num_free_parameters"),
          "ok" if not r.get("failed") else r.get("failure_kind"))
"""

FIG20_CAPTION = r"""
The reconstruction across multiple devices, for the **distributed force
evaluation** of Sect.~5 on the fused mesh lane -- sources partitioned across the
mesh, halos exchanged. **Left:** wall-clock for the same fit on an increasing
device count, at fixed parameter count, against ideal scaling. One device is a
one-device mesh, so the ideal line's baseline runs the same code path as every
other point. **Right:** the largest free-parameter count that ran, per device
count. The ceiling is measured by climbing a ladder until it broke, not inferred
from a memory model, and only an allocator refusal (`failure_kind =
"out_of_memory"`, crosses) is a ceiling. A `"verdict"` failure -- the operator
refusing a placement whose interaction lists overflowed, or that the reverses
cannot read -- is a capacity setting rather than a memory limit, and is drawn
open and labelled as not a ceiling.

The *other* multi-GPU mechanism, **parameter sharding** -- the optimisation's
parameter array distributed across the mesh while the force evaluation stays on
one device -- is not plotted here and does not behave this way: more devices buy
it neither capacity nor speed. The two are not interchangeable, no statement
about "multi-GPU" holds of both, and each run's artifact records which it used
(`sharding_mode`, in the footer).
"""


SPECS = [
    (
        "fig_01_force_error_vs_order",
        "Figure 01 -- force error vs expansion order",
        "Loads `bench/results/validation/force_error_vs_order.json`, produced by "
        "`bench/validation/force_error_vs_order.py`. No computation here.",
        FIG01,
        FIG01_CAPTION,
    ),
    (
        "fig_02_error_vs_theta",
        "Figure 02 -- force error vs opening angle",
        "Loads `bench/results/validation/error_vs_theta.json`, produced by "
        "`bench/validation/error_vs_theta.py`. No computation here.",
        FIG02,
        FIG02_CAPTION,
    ),
    (
        "fig_03_mac_comparison",
        "Figure 03 -- force error vs wall clock: dehnen_error vs geometric MAC",
        "Loads `bench/results/validation/mac_comparison.json`, produced by "
        "`bench/validation/mac_comparison.py`. No computation here.",
        FIG03,
        FIG03_CAPTION,
    ),
    (
        "fig_04_wallclock_vs_n",
        "Figure 04 -- wall-clock vs N",
        "Loads `bench/results/scaling/wallclock_vs_n.json`, produced by "
        "`bench/scaling/wallclock.py`. No computation here.",
        FIG04,
        FIG04_CAPTION,
    ),
    (
        "fig_04b_capacity",
        "Figure 04b -- memory per particle and the largest N per card",
        "Loads `bench/results/scaling/capacity*.json` (one file per N, or one "
        "multi-N file), produced by `bench/scaling/capacity.py`. No computation here.",
        FIG04B,
        FIG04B_CAPTION,
    ),
    (
        "fig_05_interaction_counts",
        "Figure 05 -- interaction counts vs N",
        "Loads `bench/results/scaling/interaction_counts.json`, produced by "
        "`bench/scaling/interaction_counts.py`. No computation here.",
        FIG05,
        FIG05_CAPTION,
    ),
    (
        "fig_06_stage_breakdown",
        "Figure 06 -- per-stage time breakdown vs N",
        "Loads `bench/results/scaling/stage_breakdown.json`, produced by "
        "`bench/scaling/stage_breakdown.py`. No computation here.",
        FIG06,
        FIG06_CAPTION,
    ),
    (
        "fig_07_gpu_vs_cpu",
        "Figure 07 -- single-GPU vs CPU speedup",
        "Loads `bench/results/scaling/gpu_vs_cpu.json`, produced by "
        "`bench/scaling/gpu_vs_cpu_speedup.py`. No computation here.",
        FIG07,
        FIG07_CAPTION,
    ),
    (
        "fig_12_autodiff_overhead",
        "Figure 12 -- gradient cost relative to the forward",
        "Loads and merges `bench/results/differentiability/autodiff_overhead*.json` "
        "(per-N files and the mesh point), produced by "
        "`bench/differentiability/autodiff_overhead.py`. No computation here.",
        FIG12,
        FIG12_CAPTION,
    ),
    (
        "fig_08_strong_scaling",
        "Figure 08 -- strong scaling",
        "Loads `bench/results/multigpu/strong_scaling*.json`, produced by "
        "`bench/multigpu/from_matrix.py` from a scaling-matrix run. No computation here.",
        FIG08,
        FIG08_CAPTION,
    ),
    (
        "fig_09_weak_scaling",
        "Figure 09 -- weak scaling",
        "Loads `bench/results/multigpu/weak_scaling*.json`, produced by "
        "`bench/multigpu/from_matrix.py` from a scaling-matrix run. No computation here.",
        FIG09,
        FIG09_CAPTION,
    ),
    (
        "fig_10_comm_overhead",
        "Figure 10 -- communication vs computation on the mesh lane",
        "Loads `bench/results/multigpu/comm_overhead.json`, produced by "
        "`bench/multigpu/comm_overhead.py`. No computation here.",
        FIG10,
        FIG10_CAPTION,
    ),
    (
        "fig_11_load_balance",
        "Figure 11 -- load balance on a clustered distribution",
        "Loads `bench/results/multigpu/load_balance.json`, produced by "
        "`bench/multigpu/load_balance.py`. No computation here.",
        FIG11,
        FIG11_CAPTION,
    ),
    (
        "fig_13_grad_correctness",
        "Figure 13 -- finite-difference vs autodiff gradients",
        "Loads `bench/results/differentiability/grad_correctness.json`, produced by "
        "`bench/differentiability/grad_correctness.py`. No computation here.",
        FIG13,
        FIG13_CAPTION,
    ),
    (
        "fig_16_gradient_cost_vs_nparams",
        "Figure 16 -- gradient cost vs free-parameter count",
        "Loads `bench/results/density_reconstruction/gradient_cost_vs_nparams.json`, "
        "produced by `bench/payoff_static/gradient_cost_vs_nparams.py`. No computation here.",
        FIG16,
        FIG16_CAPTION,
    ),
    (
        "fig_17_reconstruction_quality",
        "Figure 17 -- reconstruction quality",
        "Loads `bench/results/density_reconstruction/reconstruction_runs.json`, "
        "produced by `bench/payoff_static/reconstruction_runs.py`. No computation here.",
        FIG17,
        FIG17_CAPTION,
    ),
    (
        "fig_18_convergence_and_degeneracy",
        "Figure 18 -- convergence and degeneracy",
        "Loads `bench/results/density_reconstruction/reconstruction_runs.json`, "
        "produced by `bench/payoff_static/reconstruction_runs.py`. No computation here.",
        FIG18,
        FIG18_CAPTION,
    ),
    (
        "fig_19_topology_switching",
        "Figure 19 -- topology switching under a per-iteration rebuild",
        "Loads `bench/results/density_reconstruction/topology_switching.json`, "
        "produced by `bench/payoff_static/topology_switching.py`. No computation here.",
        FIG19,
        FIG19_CAPTION,
    ),
    (
        "fig_20_multigpu_reconstruction_scaling",
        "Figure 20 -- multi-GPU reconstruction scaling",
        "Loads `bench/results/density_reconstruction/multigpu_scaling.json`, "
        "produced by `bench/payoff_static/multigpu_scaling.py`. No computation here.",
        FIG20,
        FIG20_CAPTION,
    ),
]


def main() -> int:
    for stem, title, blurb, source, caption in SPECS:
        nb = notebook(title, blurb, source, caption)
        path = HERE / f"{stem}.ipynb"
        nbf.write(nb, str(path))
        print(f"wrote {path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
