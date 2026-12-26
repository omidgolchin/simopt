"""Dispersion of terminal recommended solutions across macroreplications.

SimOpt's other diagnostics summarise the objective value f(x-hat) of the
returned solution; this module summarises x-hat itself: how far apart
repeated runs' answers are. Felice, Shashaani, Eckman & Sanchez (WSC
2024) plot the range of returned first-stage solutions (Figures 5b/6b);
this turns that figure into statistics with bootstrap intervals.

Headlines need no reference optimum: mean pairwise distance and mean
distance to the centroid. Nothing is reported against ``xstar``: without
a known optimum it is the best solution found in the experiment group,
often one being summarised, so distances against it are optimistic and
move when solvers are added. Distances are raw problem units by
default for the same reason; normalization is only under a named fixed
scale (bound widths or explicit scales), recorded in the result.

The bootstrap resamples macroreplications only, skipping same-index
pairs, which removes the exact (1 - 1/M) shrinkage of pairwise
statistics. The centroid interval is uncorrected and undercovers at
small M; bootstrap intervals are approximate and none are reported
below M = 5 (Wilson share intervals, when ci_options is given, are).
Low dispersion can mean a solver never moved, so the result always
decomposes runs returning x0 from runs that moved.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from statistics import NormalDist
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PathCollection
from scipy.spatial.distance import pdist, squareform

from mrg32k3a.mrg32k3a import MRG32k3a
from simopt.experiment.api import AnalysisInput, PlotConfig
from simopt.experiment.experiment import Experiment
from simopt.logging import Logger, null_logger
from simopt.options import DEFAULT_CRN_OPTIONS, ConfidenceIntervalOptions, CrnOptions

from .bootstrap import compute_bootstrap_conf_int
from .common import styled_group_entries, validate_ci_options


@dataclass(frozen=True, eq=False)
class SolutionDispersionResult:
    """Result of a solution-dispersion analysis.

    Per-coordinate mean/min/max are in raw units;
    min/max formalise the Felice et al. range figure. Headline distances
    are scaled by ``scale``, whose provenance is ``scale_source``
    ("raw", "bound_width" or "custom"); no scale comes from the
    experiment group. Stuck/mover fields: ``n_returned_initial``,
    ``effective_distinct_solutions``, ``mover_pairwise_distance_mean``
    (NaN below two movers),
    ``stuck_mover_pairwise_share`` of the headline distance, movement
    distances from x0 (mean/median/90th percentile, in scaled units),
    and the modal (most frequently returned) solution with its share;
    modal ties resolve to the lexicographically smallest solution.
    ``identical_pair_fraction`` is reported for every problem.
    ``lb_*``/``ub_*`` are bootstrap bounds if computed, except the
    returned-x0 and near-x0 shares, whose bounds are Wilson intervals
    at the ``ci_options`` confidence level. Near-x0 fields are set
    only when ``near_initial_tolerance`` is given explicitly, in
    scaled units; there is no default tolerance.
    """

    n_macroreps: int
    dim: int
    solutions: np.ndarray
    normalized_objectives: np.ndarray
    coordinate_mean: np.ndarray
    coordinate_min: np.ndarray
    coordinate_max: np.ndarray
    centroid: np.ndarray
    centroid_distance_mean: float
    pairwise_distance_mean: float
    identical_pair_fraction: float
    n_returned_initial: int
    effective_distinct_solutions: float
    mover_pairwise_distance_mean: float
    stuck_mover_pairwise_share: float
    movement_distance_mean: float
    movement_distance_median: float
    movement_distance_q90: float
    modal_solution: np.ndarray
    modal_solution_share: float
    modal_is_initial: bool
    returned_initial_share: float
    near_initial_tolerance: float | None
    n_near_initial: int | None
    near_initial_share: float | None
    initial_solution: np.ndarray
    scale: np.ndarray
    scale_source: str
    lb_pairwise_distance_mean: float | None = None
    ub_pairwise_distance_mean: float | None = None
    lb_centroid_distance_mean: float | None = None
    ub_centroid_distance_mean: float | None = None
    lb_identical_pair_fraction: float | None = None
    ub_identical_pair_fraction: float | None = None
    lb_returned_initial_share: float | None = None
    ub_returned_initial_share: float | None = None
    lb_near_initial_share: float | None = None
    ub_near_initial_share: float | None = None

    def summary(self) -> str:
        """Return a short human-readable summary of the dispersion."""

        def with_ci(value: float, lb: float | None, ub: float | None) -> str:
            return f"{value:.4g}" if lb is None else f"{value:.4g} [{lb:.4g}, {ub:.4g}]"

        def share_ci(share_value: float, lb: float | None, ub: float | None) -> str:
            return f"{share_value:.1%}" if lb is None else f"{share_value:.1%} [{lb:.1%}, {ub:.1%}]"

        returned_share = share_ci(
            self.returned_initial_share,
            self.lb_returned_initial_share,
            self.ub_returned_initial_share,
        )
        share = (
            f"stuck-mover pairs contribute {self.stuck_mover_pairwise_share:.1%} "
            "of the headline pairwise distance"
            if self.pairwise_distance_mean > 0
            else "stuck-mover share undefined (headline distance is zero or NaN)"
        )
        lines = [
            f"Terminal solution dispersion over {self.n_macroreps} macroreplications "
            f"(scale: {self.scale_source.replace('_', ' ')})",
            "  mean pairwise distance: "
            + with_ci(
                self.pairwise_distance_mean,
                self.lb_pairwise_distance_mean,
                self.ub_pairwise_distance_mean,
            ),
            "  mean distance to centroid: "
            + with_ci(
                self.centroid_distance_mean,
                self.lb_centroid_distance_mean,
                self.ub_centroid_distance_mean,
            ),
            "  identical-pair fraction: "
            + with_ci(
                self.identical_pair_fraction,
                self.lb_identical_pair_fraction,
                self.ub_identical_pair_fraction,
            ),
            f"  returned x0: {self.n_returned_initial} of {self.n_macroreps} "
            f"macroreplications ({returned_share}); "
            f"effective distinct solutions: {self.effective_distinct_solutions:.4g}",
            f"  modal solution share: {self.modal_solution_share:.1%} "
            f"({'x0' if self.modal_is_initial else 'not x0'}); modal solution: "
            f"{[float(f'{v:.4g}') for v in self.modal_solution]}",
            f"  mean pairwise distance among movers: "
            f"{self.mover_pairwise_distance_mean:.4g}; {share}",
            f"  distance from x0: mean {self.movement_distance_mean:.4g}, "
            f"median {self.movement_distance_median:.4g}, "
            f"90th percentile {self.movement_distance_q90:.4g}",
            "  coordinate ranges: "
            f"{[float(f'{v:.4g}') for v in self.coordinate_min]} to "
            f"{[float(f'{v:.4g}') for v in self.coordinate_max]}",
        ]
        if self.near_initial_tolerance is not None and self.near_initial_share is not None:
            lines.insert(
                -1,
                f"  near x0 (within {self.near_initial_tolerance:.4g} scaled units, "
                f"scale: {self.scale_source.replace('_', ' ')}): "
                f"{self.n_near_initial} of {self.n_macroreps} macroreplications "
                "("
                + share_ci(
                    self.near_initial_share,
                    self.lb_near_initial_share,
                    self.ub_near_initial_share,
                )
                + ")",
            )
        return "\n".join(lines)


def _terminal_solutions(
    analysis_input: AnalysisInput,
) -> tuple[np.ndarray, np.ndarray]:
    terminal = analysis_input.mean_df.groupby("mrep").last()
    if len(terminal) == 0:
        raise ValueError("analysis input contains no macroreplications.")
    raw_solutions = [tuple(x) for x in terminal["solution"]]
    if len({len(x) for x in raw_solutions}) != 1:
        raise ValueError("terminal solutions must all have the same dimension.")
    solutions = np.array(raw_solutions, dtype=float)
    if not np.all(np.isfinite(solutions)):
        raise ValueError("terminal solutions contain non-finite coordinates.")
    objectives = terminal["normalized_objective"].to_numpy(dtype=float)
    if not np.all(np.isfinite(objectives)):
        raise ValueError("terminal normalized objectives contain non-finite values.")
    return solutions, objectives


def _resolve_scale(
    dim: int,
    scale: Sequence[float] | Literal["raw", "bound_width"],
    bounds: tuple[Sequence[float], Sequence[float]] | None,
) -> tuple[np.ndarray, str]:
    if isinstance(scale, str):
        if scale == "raw":
            return np.ones(dim), "raw"
        if scale != "bound_width":
            raise ValueError("scale must be 'raw', 'bound_width', or per-coordinate scales.")
        if bounds is None or len(bounds) != 2:
            raise ValueError(
                "scale='bound_width' requires bounds=(lower, upper); the "
                "analysis input does not carry problem bounds. The "
                "SolutionDispersion configuration fills them from the problem."
            )
        lower = np.asarray(bounds[0], dtype=float)
        upper = np.asarray(bounds[1], dtype=float)
        if lower.shape != (dim,) or upper.shape != (dim,):
            raise ValueError("bounds must have one entry per coordinate.")
        width = upper - lower
        if not np.all(np.isfinite(width)) or np.any(width <= 0):
            raise ValueError(
                "scale='bound_width' requires finite positive bound widths "
                "on every coordinate; use raw units or explicit scales."
            )
        return width, "bound_width"
    resolved = np.asarray(scale, dtype=float)
    if resolved.shape != (dim,):
        raise ValueError("scale must have one entry per coordinate.")
    if not np.all(np.isfinite(resolved)) or np.any(resolved <= 0):
        raise ValueError("scale entries must be positive and finite.")
    return resolved, "custom"


def _scaled_distances(solutions: np.ndarray, point: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return np.linalg.norm((solutions - point) / scale, axis=1)


def _pairwise_matrices(solutions: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pairwise-distance and exact-agreement matrices, zero diagonals.

    Computed once; bootstrap replicates are counts-weighted sums over
    them, O(M^2) each and independent of dimension.
    """
    scaled = solutions / scale
    # pdist subtracts first; Gram form loses tight-cluster precision.
    distances = squareform(pdist(scaled)) if len(scaled) > 1 else np.zeros((len(scaled),) * 2)
    np.fill_diagonal(distances, 0.0)
    identical = np.all(solutions[:, None, :] == solutions[None, :, :], axis=2).astype(float)
    np.fill_diagonal(identical, 0.0)
    return distances, identical


def _bootstrap_scalars(
    solutions: np.ndarray,
    scale: np.ndarray,
    pairwise_distances: np.ndarray,
    identical: np.ndarray,
    ci_options: ConfidenceIntervalOptions,
) -> dict[str, list[float]]:
    """Bootstrap headline summaries over macroreplications.

    Same-index pairs are excluded by construction, removing the exact
    (1 - 1/M) shrinkage of pairwise statistics in expectation.
    """
    n = len(solutions)
    replicates: dict[str, list[float]] = {
        "pairwise_distance_mean": [],
        "centroid_distance_mean": [],
        "identical_pair_fraction": [],
    }
    for i in range(ci_options.n_bootstraps):
        rng = MRG32k3a(s_ss_sss_index=[1, i, 0])
        indices = np.array(rng.choices(range(n), k=n))
        counts = np.bincount(indices, minlength=n).astype(float)
        # Distinct-original ordered pairs (NaN filter handles zero).
        denom = float(n * n - counts @ counts)
        replicates["pairwise_distance_mean"].append(
            float(counts @ pairwise_distances @ counts / denom) if denom > 0 else float("nan")
        )
        replicates["identical_pair_fraction"].append(
            float(counts @ identical @ counts / denom) if denom > 0 else float("nan")
        )
        centroid = counts @ solutions / n
        replicates["centroid_distance_mean"].append(
            float(counts @ _scaled_distances(solutions, centroid, scale) / n)
        )
    return replicates


def _wilson_interval(successes: int, n: int, confidence_level: float) -> tuple[float, float]:
    """Wilson score interval for a binomial share."""
    if n == 0:
        return (float("nan"), float("nan"))
    z = NormalDist().inv_cdf((1.0 + confidence_level) / 2.0)
    share = successes / n
    denom = 1.0 + z * z / n
    centre = (share + z * z / (2.0 * n)) / denom
    half = z * np.sqrt(share * (1.0 - share) / n + z * z / (4.0 * n * n)) / denom
    lower = 0.0 if successes == 0 else max(0.0, centre - half)
    upper = 1.0 if successes == n else min(1.0, centre + half)
    return (float(lower), float(upper))


def analyze(
    analysis_input: AnalysisInput,
    ci_options: ConfidenceIntervalOptions | None,
    crn_options: CrnOptions,
    /,
    *,
    scale: Sequence[float] | Literal["raw", "bound_width"] = "raw",
    bounds: tuple[Sequence[float], Sequence[float]] | None = None,
    near_initial_tolerance: float | None = None,
) -> SolutionDispersionResult:
    """Analyze dispersion of terminal recommended solutions.

    ``ci_options=None`` gives point estimates only; bootstrap intervals
    resample macroreplications, are approximate at small M, and are not
    reported below M = 5. ``crn_options`` is accepted for consistency and unused.
    ``scale`` is "raw" (default; unchanged by which other solvers are in
    the experiment), "bound_width" (fractions of the feasible range;
    requires ``bounds`` with finite positive widths, which many
    problems do not have), or explicit per-coordinate scales. No scale
    is derived from the best solution found in the group: that referent
    moves when solvers are added, and a near-stuck solver can receive
    an enormous number when its best-found solution sits next to x0.
    """
    del crn_options  # macroreplication-only bootstrap; see docstring
    if ci_options is not None:
        validate_ci_options(ci_options)
    if near_initial_tolerance is not None and (
        isinstance(near_initial_tolerance, bool)
        or not np.isfinite(near_initial_tolerance)
        or near_initial_tolerance < 0
    ):
        raise ValueError("near_initial_tolerance must be finite and nonnegative.")
    solutions, objectives = _terminal_solutions(analysis_input)
    n_macroreps, dim = solutions.shape
    initial_solution = np.asarray(analysis_input.x0, dtype=float)
    if initial_solution.shape != (dim,):
        raise ValueError("x0 must match the solution dimension.")
    if not np.all(np.isfinite(initial_solution)):
        raise ValueError("x0 contains non-finite coordinates.")
    resolved_scale, scale_source = _resolve_scale(dim, scale, bounds)

    # Counts-weighted estimates: permutation resamples tie exactly.
    ones = np.ones(n_macroreps)
    centroid = ones @ solutions / n_macroreps
    centroid_distances = _scaled_distances(solutions, centroid, resolved_scale)
    centroid_mean = float(ones @ centroid_distances / n_macroreps)
    pairwise_matrix, identical_matrix = _pairwise_matrices(solutions, resolved_scale)
    rows, cols = np.triu_indices(n_macroreps, k=1)
    pairwise_distances = pairwise_matrix[rows, cols]
    if n_macroreps == 1:
        pairwise_mean = float("nan")
        identical_fraction = float("nan")
    else:
        pairwise_denom = float(n_macroreps * n_macroreps - ones @ ones)
        pairwise_mean = float(ones @ pairwise_matrix @ ones / pairwise_denom)
        identical_fraction = float(ones @ identical_matrix @ ones / pairwise_denom)

    # Stuck/mover decomposition: exact return of x0 is the stuck event.
    returned_initial = np.all(solutions == initial_solution, axis=1)
    n_returned_initial = int(np.sum(returned_initial))
    unique_solutions, return_counts = np.unique(solutions, axis=0, return_counts=True)
    # np.unique sorts lexicographically; argmax takes the first maximum,
    # so modal ties resolve deterministically to the smallest solution.
    modal_index = int(np.argmax(return_counts))
    modal_solution = unique_solutions[modal_index]
    modal_share = float(return_counts[modal_index] / n_macroreps)
    return_shares = return_counts / n_macroreps
    effective_distinct = float(np.exp(-np.sum(return_shares * np.log(return_shares))))
    movement_distances = _scaled_distances(solutions, initial_solution, resolved_scale)
    n_near_initial = (
        int(np.sum(movement_distances <= near_initial_tolerance))
        if near_initial_tolerance is not None
        else None
    )
    movers = ~returned_initial
    if np.sum(movers) >= 2:
        mover_rows, mover_cols = np.triu_indices(int(np.sum(movers)), k=1)
        mover_pairwise_mean = float(
            np.mean(pairwise_matrix[np.ix_(movers, movers)][mover_rows, mover_cols])
        )
    else:
        mover_pairwise_mean = float("nan")
    if n_macroreps >= 2 and np.isfinite(pairwise_mean) and pairwise_mean > 0:
        # Stuck-stuck pairs are zero; the rest is mover-mover.
        stuck_mover_total = float(np.sum(pairwise_matrix[np.ix_(returned_initial, movers)]))
        pair_total = float(np.sum(pairwise_distances))
        stuck_mover_share = stuck_mover_total / pair_total if pair_total > 0 else 0.0
    else:
        stuck_mover_share = 0.0

    result = SolutionDispersionResult(
        n_macroreps=n_macroreps,
        dim=dim,
        solutions=solutions,
        normalized_objectives=objectives,
        coordinate_mean=centroid.copy(),
        coordinate_min=np.min(solutions, axis=0),
        coordinate_max=np.max(solutions, axis=0),
        centroid=centroid,
        centroid_distance_mean=centroid_mean,
        pairwise_distance_mean=pairwise_mean,
        identical_pair_fraction=identical_fraction,
        n_returned_initial=n_returned_initial,
        effective_distinct_solutions=effective_distinct,
        mover_pairwise_distance_mean=mover_pairwise_mean,
        stuck_mover_pairwise_share=stuck_mover_share,
        movement_distance_mean=float(np.mean(movement_distances)),
        movement_distance_median=float(np.median(movement_distances)),
        movement_distance_q90=float(np.quantile(movement_distances, 0.9)),
        modal_solution=modal_solution,
        modal_solution_share=modal_share,
        modal_is_initial=bool(np.all(modal_solution == initial_solution)),
        returned_initial_share=n_returned_initial / n_macroreps,
        near_initial_tolerance=(
            float(near_initial_tolerance) if near_initial_tolerance is not None else None
        ),
        n_near_initial=n_near_initial,
        near_initial_share=(n_near_initial / n_macroreps if n_near_initial is not None else None),
        initial_solution=initial_solution,
        scale=resolved_scale,
        scale_source=scale_source,
    )
    if ci_options is not None:
        lb, ub = _wilson_interval(n_returned_initial, n_macroreps, ci_options.confidence_level)
        wilson: dict[str, float] = {
            "lb_returned_initial_share": lb,
            "ub_returned_initial_share": ub,
        }
        if n_near_initial is not None:
            lb, ub = _wilson_interval(n_near_initial, n_macroreps, ci_options.confidence_level)
            wilson["lb_near_initial_share"] = lb
            wilson["ub_near_initial_share"] = ub
        result = replace(result, **wilson)
    if ci_options is None or n_macroreps < 5:
        return result
    replicates = _bootstrap_scalars(
        solutions,
        resolved_scale,
        pairwise_matrix,
        identical_matrix,
        ci_options,
    )
    estimates: dict[str, float] = {
        "pairwise_distance_mean": result.pairwise_distance_mean,
        "centroid_distance_mean": result.centroid_distance_mean,
        "identical_pair_fraction": result.identical_pair_fraction,
    }
    bounds: dict[str, float] = {}
    for name, values in replicates.items():
        if name not in estimates:
            continue
        finite = [value for value in values if np.isfinite(value)]
        if not finite:
            continue
        lb, ub = compute_bootstrap_conf_int(
            finite,
            ci_options.confidence_level,
            ci_options.bias_correction,
            estimates[name] if ci_options.bias_correction else None,
        )
        bounds[f"lb_{name}"] = float(lb)
        bounds[f"ub_{name}"] = float(ub)
    return replace(result, **bounds)


def _project(
    results: list[SolutionDispersionResult],
) -> tuple[list[np.ndarray], list[np.ndarray], str, str]:
    """Project solutions to two plotting dimensions."""
    if not results:
        raise ValueError("at least one result is required to plot.")
    dim = results[0].dim
    if any(result.dim != dim for result in results):
        raise ValueError("all results must share the same solution dimension.")
    if dim <= 2:
        projected = [
            np.column_stack([r.solutions[:, 0], np.zeros(r.n_macroreps)])
            if dim == 1
            else r.solutions
            for r in results
        ]
        points = [
            np.array([[r.initial_solution[0], 0.0], [r.centroid[0], 0.0]])
            if dim == 1
            else np.vstack([r.initial_solution, r.centroid])
            for r in results
        ]
        return projected, points, "x1", "" if dim == 1 else "x2"
    pooled = np.vstack([result.solutions / result.scale for result in results])
    centre = np.mean(pooled, axis=0)
    _, singular, vt = np.linalg.svd(pooled - centre, full_matrices=False)
    # Pad missing components (e.g. M = 1) so plotting degrades gracefully.
    components = np.zeros((2, dim))
    components[: min(2, vt.shape[0])] = vt[:2]
    variance = np.zeros(2)
    variance[: min(2, len(singular))] = singular[:2] ** 2
    total = float(np.sum(singular**2))
    explained = variance / total if total > 0 else variance
    projected = [(result.solutions / result.scale - centre) @ components.T for result in results]
    points = [
        (
            np.vstack(
                [
                    result.initial_solution,
                    result.centroid,
                ]
            )
            / result.scale
            - centre
        )
        @ components.T
        for result in results
    ]
    xlabel = f"PC1, scaled coordinates ({explained[0]:.0%} of variance)"
    ylabel = f"PC2, scaled coordinates ({explained[1]:.0%} of variance)"
    return projected, points, xlabel, ylabel


def _multiplicity_sizes(result: SolutionDispersionResult) -> np.ndarray:
    """Marker sizes by exact-return multiplicity.

    Stacked duplicates otherwise look like one run; a point returned
    by k macroreplications is drawn larger, in proportion to k.
    """
    _, inverse, counts = np.unique(
        result.solutions, axis=0, return_inverse=True, return_counts=True
    )
    return 36.0 * counts[inverse]


def plot(
    ax: plt.Axes,
    result: SolutionDispersionResult,
    color: str,
    marker: str,
    label: str | None = None,
    logger: Logger = null_logger,
) -> PathCollection:
    """Plot returned solutions in solution space, coloured by objective.

    Marker size shows exact-return multiplicity; x0 (labelled with its
    returned count) and the centroid are marked. Contract: one result
    per axes. No state is kept between calls, so a second overlay is
    not refused, but each call autoscales colours, adds a colour bar,
    and above two dimensions projects onto its own principal
    components, which can mislabel both results. Use ``plot_many`` to
    overlay solvers, where colours and projection are pooled.
    """
    logger.debug("data", shape=result.solutions.shape)
    projected, points, xlabel, ylabel = _project([result])

    collection = ax.scatter(
        projected[0][:, 0],
        projected[0][:, 1],
        c=result.normalized_objectives,
        marker=marker,
        s=_multiplicity_sizes(result),
        label=label,
    )
    ax.scatter(
        points[0][0, 0],
        points[0][0, 1],
        marker="x",
        color="black",
        s=90,
        label=f"x0 ({result.n_returned_initial}/{result.n_macroreps} returned)",
    )
    ax.scatter(
        points[0][1, 0],
        points[0][1, 1],
        marker=marker,
        facecolors="none",
        edgecolors=color,
        s=160,
        linewidths=1.5,
        label="centroid",
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.figure.colorbar(collection, ax=ax, label="Normalized objective")
    return collection


def plot_many(
    results: list[SolutionDispersionResult],
    experiments: list[Experiment],
    /,
    *,
    colors: list[str] | None = None,
    markers: list[str] | None = None,
    logger: Logger = null_logger,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot terminal recommended solutions for several solvers on one problem.

    Solvers share the problem's coordinates, so their returned solutions
    overlay meaningfully: marker shape identifies the solver, colour shows
    each solution's normalized objective.
    """
    if not results:
        raise ValueError("at least one result is required to plot.")
    if len(experiments) != len(results):
        raise ValueError("experiments must be the same length as results.")
    if colors is None:
        colors = [f"C{i}" for i in range(len(results))]
    if markers is None:
        markers = ["o", "v", "s", "*", "P", "X", "D", "V", ">", "<"]

    group = list(zip(experiments, results, strict=True))
    fig, ax = plt.subplots()
    styled_entries, used_labels = styled_group_entries(group, colors, markers)
    projected, points, xlabel, ylabel = _project(results)
    # One pooled colour scale under the single colorbar.
    pooled_objectives = np.concatenate([result.normalized_objectives for result in results])
    vmin = float(np.min(pooled_objectives))
    vmax = float(np.max(pooled_objectives))
    if vmin == vmax:
        vmin -= 0.5
        vmax += 0.5
    collection = None
    for index, (_, result, color, marker, label) in enumerate(styled_entries):
        logger.debug("data", shape=result.solutions.shape)
        collection = ax.scatter(
            projected[index][:, 0],
            projected[index][:, 1],
            c=result.normalized_objectives,
            marker=marker,
            s=_multiplicity_sizes(result),
            label=label,
            vmin=vmin,
            vmax=vmax,
        )
        ax.scatter(
            points[index][1, 0],
            points[index][1, 1],
            marker=marker,
            facecolors="none",
            edgecolors=color,
            s=160,
            linewidths=1.5,
            label="centroid" if index == 0 else None,
        )
    returned = ", ".join(f"{result.n_returned_initial}/{result.n_macroreps}" for result in results)
    ax.scatter(
        points[0][0, 0],
        points[0][0, 1],
        marker="x",
        color="black",
        s=90,
        label=f"x0 (returned {returned})",
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if collection is not None:
        fig.colorbar(collection, ax=ax, label="Normalized objective")
    if used_labels:
        ax.legend()
    return fig, ax


@dataclass(frozen=True)
class SolutionDispersion(PlotConfig):
    """Options for solution-dispersion analysis.

    ``ci_options`` defaults to None because the plot draws no intervals.
    ``scale`` is as in ``analyze``; bound widths are filled in from the
    problem.
    """

    ci_options: ConfidenceIntervalOptions | None = None
    crn_options: CrnOptions = DEFAULT_CRN_OPTIONS
    scale: tuple[float, ...] | Literal["raw", "bound_width"] = "raw"
    near_initial_tolerance: float | None = None

    def plot(
        self,
        analysis_inputs: list[AnalysisInput],
        experiments: list[Experiment],
    ) -> tuple[plt.Figure, plt.Axes]:
        """Analyze and plot solution-dispersion results."""
        if len(experiments) != len(analysis_inputs):
            raise ValueError("experiments must be the same length as analysis_inputs.")
        for experiment, analysis_input in zip(experiments, analysis_inputs, strict=True):
            variables = experiment.problem.optimization_problem.variables
            terminal = analysis_input.mean_df.groupby("mrep").last()
            solution_dims = {len(tuple(x)) for x in terminal["solution"]}
            if solution_dims != {len(variables)}:
                raise ValueError(
                    "problem dimension "
                    f"{len(variables)} does not match solution dimension "
                    f"{sorted(solution_dims)}."
                )
        bounds = None
        if experiments and self.scale == "bound_width":
            problem = experiments[0].problem
            bounds = (problem.lower_bounds, problem.upper_bounds)
        results = [
            analyze(
                a,
                self.ci_options,
                self.crn_options,
                scale=self.scale,
                bounds=bounds,
                near_initial_tolerance=self.near_initial_tolerance,
            )
            for a in analysis_inputs
        ]
        return plot_many(results, experiments)
