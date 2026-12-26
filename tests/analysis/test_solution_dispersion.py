import matplotlib.pyplot as plt
import numpy as np
import pytest

from simopt.analysis.solution_dispersion import SolutionDispersion, analyze, plot, plot_many
from simopt.experiment.experiment import from_names
from simopt.options import ConfidenceIntervalOptions, CrnOptions
from tests.utils import build_analysis_input

CI = ConfidenceIntervalOptions(n_bootstraps=200, confidence_level=0.9)


def make_input(solutions, x0=(0.0, 0.0), xstar=(9.0, 9.0), objectives=None):
    solutions = [tuple(float(v) for v in x) for x in solutions]
    objectives = [1.0] * len(solutions) if objectives is None else objectives
    return build_analysis_input(
        [[0, 10]] * len(solutions),
        [[x0, x] for x in solutions],
        [[[10.0, 10.0], [o, o]] for o in objectives],
        [],
        False,
        x0,
        xstar,
        [10.0, 10.0],
        [0.0, 0.0],
    )


def test_two_solutions_known_separation_and_scaling():
    data = make_input([(0, 0), (3, 4)])
    raw = analyze(data, None, CrnOptions(), scale="raw")
    assert raw.pairwise_distance_mean == pytest.approx(5.0)
    assert raw.centroid_distance_mean == pytest.approx(2.5)
    scaled = analyze(data, None, CrnOptions(), scale=(2.0, 2.0))
    assert scaled.pairwise_distance_mean == pytest.approx(2.5)
    assert scaled.scale_source == "custom"


def test_single_macrorep_degrades_to_nan():
    result = analyze(make_input([(3, 4)]), CI, CrnOptions(), scale="raw")
    assert np.isnan(result.pairwise_distance_mean)
    assert np.isnan(result.identical_pair_fraction)
    assert result.centroid_distance_mean == 0.0
    assert result.lb_pairwise_distance_mean is None


def test_invalid_inputs_raise():
    data = make_input([(0, 0), (1, 1)])
    with pytest.raises(ValueError, match="scale"):
        analyze(data, None, CrnOptions(), scale=(1.0,))
    with pytest.raises(ValueError, match="positive"):
        analyze(data, None, CrnOptions(), scale=(1.0, 0.0))
    with pytest.raises(ValueError, match="x0"):
        analyze(make_input([(0, 0), (1, 1)], x0=(0.0, 0.0, 0.0)), None, CrnOptions())
    with pytest.raises(ValueError, match="same dimension"):
        analyze(make_input([(0, 0), (1,)]), None, CrnOptions())
    with pytest.raises(ValueError, match="non-finite"):
        analyze(make_input([(0, 0), (np.inf, 1)]), None, CrnOptions())


def test_bootstrap_pairwise_mean_is_not_shrunk():
    # Same-index skipping removes the exact (1 - 1/M) bootstrap shrinkage.
    from simopt.analysis.solution_dispersion import _bootstrap_scalars, _pairwise_matrices

    solutions = np.array([(0.0, 0.0), (10.0, 0.0), (0.0, 10.0), (10.0, 10.0), (5.0, 5.0)])
    result = analyze(make_input([tuple(x) for x in solutions]), CI, CrnOptions(), scale="raw")
    distances, identical = _pairwise_matrices(solutions, np.ones(2))
    reps = _bootstrap_scalars(
        solutions, np.ones(2), distances, identical, ConfidenceIntervalOptions(n_bootstraps=2000)
    )
    # NaN replicates (every draw the same macroreplication) are dropped,
    # as analyze does.
    replicate_mean = float(np.nanmean(reps["pairwise_distance_mean"]))
    assert replicate_mean == pytest.approx(result.pairwise_distance_mean, rel=0.01)
    naive = result.pairwise_distance_mean * (1 - 1 / 5)
    assert abs(replicate_mean - result.pairwise_distance_mean) < abs(replicate_mean - naive) / 5


def test_plot_higher_dimension_and_1d():
    rng = np.random.default_rng(3)
    solutions = [tuple(x) for x in rng.normal(size=(12, 5))]
    data = build_analysis_input(
        [[0, 10]] * 12,
        [[(0.0,) * 5, x] for x in solutions],
        [[[10.0], [1.0]]] * 12,
        [],
        False,
        (0.0,) * 5,
        (9.0,) * 5,
        [10.0],
        [0.0],
    )
    result = analyze(data, None, CrnOptions(), scale="raw")
    fig, ax = plt.subplots()
    plot(ax, result, "C0", "o")
    assert "PC1" in ax.get_xlabel()
    plt.close(fig)

    data_1d = build_analysis_input(
        [[0, 10]] * 3,
        [[(0.0,), (float(i),)] for i in range(3)],
        [[[10.0], [1.0]]] * 3,
        [],
        False,
        (0.0,),
        (9.0,),
        [10.0],
        [0.0],
    )
    result_1d = analyze(data_1d, None, CrnOptions(), scale="raw")
    fig, ax = plt.subplots()
    plot(ax, result_1d, "C0", "o")
    plt.close(fig)


def test_plot_many_uses_pooled_colour_scale():
    low = analyze(make_input([(0, 0), (1, 1)], objectives=[0.01, 1.0]), None, CrnOptions())
    high = analyze(make_input([(0, 0), (1, 1)], objectives=[1.0, 1.01]), None, CrnOptions())
    experiment = from_names("RNDSRCH", "SSCONT-1", problem_fixed_factors={"budget": 10})
    fig, ax = plot_many([low, high], [experiment, experiment])
    pooled = np.concatenate([low.normalized_objectives, high.normalized_objectives])
    expected = (float(pooled.min()), float(pooled.max()))
    clims = [c.get_clim() for c in ax.collections if c.get_array() is not None]
    assert clims[0] == clims[1] == expected
    plt.close(fig)


def test_no_intervals_below_five_macroreps():
    points = [(0, 0), (3, 4), (6, 0), (0, 8), (3, 3)]
    for m in (2, 3, 4):
        result = analyze(make_input(points[:m]), CI, CrnOptions(), scale="raw")
        assert result.pairwise_distance_mean > 0  # point estimates still reported
        assert result.lb_pairwise_distance_mean is None
        assert result.ub_pairwise_distance_mean is None
        assert result.lb_centroid_distance_mean is None
        assert result.lb_identical_pair_fraction is None
    result = analyze(make_input(points), CI, CrnOptions(), scale="raw")
    assert result.lb_pairwise_distance_mean is not None
    assert result.lb_centroid_distance_mean is not None
    assert result.lb_identical_pair_fraction is not None


def test_real_experiment_fixture(experiment_pair):
    # CNTNEWS-1/ADAM fixture, values pinned.
    _experiment, analysis_input = experiment_pair
    result = analyze(analysis_input, None, CrnOptions(), scale="raw")
    assert result.n_macroreps == 10
    assert result.dim == 1
    np.testing.assert_allclose(result.coordinate_min, [0.1434989459659648])
    np.testing.assert_allclose(result.coordinate_max, [0.22900671490707622])
    np.testing.assert_allclose(result.centroid, [0.18375652431383394])
    assert result.pairwise_distance_mean == pytest.approx(0.03849630108071103)
    assert result.centroid_distance_mean == pytest.approx(0.028082039393357672)
    assert result.identical_pair_fraction == 0.0


def test_pairwise_distances_tight_cluster_far_from_origin():
    # Gram-matrix distances lose precision here; direct differences keep it.
    from simopt.analysis.solution_dispersion import _pairwise_matrices

    offset = 1e8
    solutions = np.array(
        [
            [offset, offset],
            [offset + 0.001, offset],
            [offset, offset + 0.002],
            [offset + 0.003, offset + 0.004],
        ]
    )
    distances, _identical = _pairwise_matrices(solutions, np.ones(2))
    expected = np.array([[np.linalg.norm(a - b) for b in solutions] for a in solutions])
    np.testing.assert_allclose(distances, expected, rtol=1e-9, atol=1e-12)
    result = analyze(
        make_input([tuple(x) for x in solutions], x0=(0.0, 0.0), xstar=(1.0, 1.0)),
        None,
        CrnOptions(),
        scale="raw",
    )
    rows, cols = np.triu_indices(4, k=1)
    assert result.pairwise_distance_mean == pytest.approx(
        float(np.mean(expected[rows, cols])), rel=1e-9
    )


def test_point_estimates_tie_permutation_resamples_exactly():
    # Permutation resamples must tie point estimates exactly.
    from simopt.analysis.solution_dispersion import _pairwise_matrices, _scaled_distances

    rng = np.random.default_rng(20261219)
    for _ in range(10):
        solutions = rng.normal(size=(5, 2)) * rng.uniform(0.1, 100.0)
        result = analyze(
            make_input([tuple(x) for x in solutions]),
            ConfidenceIntervalOptions(n_bootstraps=100, confidence_level=0.95),
            CrnOptions(),
            scale="raw",
        )
        ones = np.ones(5)
        pairwise, identical = _pairwise_matrices(solutions, np.ones(2))
        denom = float(25 - ones @ ones)
        assert result.pairwise_distance_mean == float(ones @ pairwise @ ones / denom)
        assert result.identical_pair_fraction == float(ones @ identical @ ones / denom)
        centroid = ones @ solutions / 5
        assert result.centroid_distance_mean == float(
            ones @ _scaled_distances(solutions, centroid, np.ones(2)) / 5
        )
        assert result.lb_pairwise_distance_mean is not None
        assert result.ub_pairwise_distance_mean is not None
        assert result.lb_pairwise_distance_mean <= result.ub_pairwise_distance_mean


def test_raw_default_is_solver_set_invariant():
    # Same solutions, different group xstar: identical numbers.
    solutions = [(0.0, 0.0), (3.0, 4.0), (6.0, 0.0), (0.0, 8.0), (3.0, 3.0)]
    alone = analyze(make_input(solutions, xstar=(3.0, 3.0)), CI, CrnOptions())
    pooled = analyze(make_input(solutions, xstar=(-50.0, 200.0)), CI, CrnOptions())
    assert alone.scale_source == pooled.scale_source == "raw"
    assert alone.pairwise_distance_mean == pooled.pairwise_distance_mean
    assert alone.centroid_distance_mean == pooled.centroid_distance_mean
    assert alone.lb_pairwise_distance_mean == pooled.lb_pairwise_distance_mean
    assert alone.ub_pairwise_distance_mean == pooled.ub_pairwise_distance_mean


def test_bound_width_scale_and_errors():
    data = make_input([(0.0, 0.0), (5.0, 10.0)])
    result = analyze(
        data, None, CrnOptions(), scale="bound_width", bounds=((0.0, 0.0), (10.0, 20.0))
    )
    assert result.scale_source == "bound_width"
    np.testing.assert_allclose(result.scale, [10.0, 20.0])
    assert result.pairwise_distance_mean == pytest.approx(np.hypot(0.5, 0.5))
    assert "bound width" in result.summary()
    # No bounds supplied: clear error, no silent fallback.
    with pytest.raises(ValueError, match="requires bounds"):
        analyze(data, None, CrnOptions(), scale="bound_width")
    # Infinite or degenerate widths: clear error naming the remedy.
    for bad in ((np.inf, 20.0), (10.0, 0.0)):
        with pytest.raises(ValueError, match="finite positive"):
            analyze(data, None, CrnOptions(), scale="bound_width", bounds=((0.0, 0.0), bad))
    with pytest.raises(ValueError, match="requires bounds"):
        analyze(data, None, CrnOptions(), scale="bound_width", bounds=((0.0, 0.0),))  # ty: ignore[invalid-argument-type]
    # The old proxy rulers are gone, not silently reinterpreted.
    with pytest.raises(ValueError, match="scale must be"):
        analyze(data, None, CrnOptions(), scale="x0_xstar")  # ty: ignore[invalid-argument-type]


def test_all_stuck_decomposition():
    result = analyze(make_input([(0.0, 0.0)] * 6), CI, CrnOptions())
    assert result.n_returned_initial == 6
    assert result.effective_distinct_solutions == pytest.approx(1.0)
    assert result.pairwise_distance_mean == 0.0
    assert np.isnan(result.mover_pairwise_distance_mean)
    assert result.stuck_mover_pairwise_share == 0.0
    assert result.movement_distance_mean == 0.0
    text = result.summary()
    assert "returned x0: 6 of 6" in text
    assert "identical-pair fraction: 1" in text


def test_partial_stuck_decomposition_identity():
    # 2 stuck at x0, movers at (3,4) and (6,8): stuck-mover distances
    # 5,5,10,10; mover-mover 5; headline mean over 6 pairs = 35/6.
    solutions = [(0.0, 0.0), (0.0, 0.0), (3.0, 4.0), (6.0, 8.0)]
    result = analyze(make_input(solutions), None, CrnOptions())
    assert result.n_returned_initial == 2
    assert result.mover_pairwise_distance_mean == pytest.approx(5.0)
    assert result.pairwise_distance_mean == pytest.approx(35 / 6)
    assert result.stuck_mover_pairwise_share == pytest.approx(30 / 35)
    # Decomposition identity: headline = stuck-mover + mover-mover
    # contributions over all unordered pairs.
    reconstructed = (
        result.stuck_mover_pairwise_share * result.pairwise_distance_mean
        + result.mover_pairwise_distance_mean / 6
    )
    assert reconstructed == pytest.approx(result.pairwise_distance_mean)
    assert result.effective_distinct_solutions == pytest.approx(
        np.exp(-(0.5 * np.log(0.5) + 0.25 * np.log(0.25) + 0.25 * np.log(0.25)))
    )


def test_one_mover_and_single_macrorep_stuck_fields():
    result = analyze(make_input([(0.0, 0.0), (0.0, 0.0), (3.0, 4.0)]), None, CrnOptions())
    assert result.n_returned_initial == 2
    assert np.isnan(result.mover_pairwise_distance_mean)
    assert result.stuck_mover_pairwise_share == pytest.approx(1.0)
    single = analyze(make_input([(0.0, 0.0)]), CI, CrnOptions())
    assert single.n_returned_initial == 1
    assert single.effective_distinct_solutions == pytest.approx(1.0)
    assert np.isnan(single.mover_pairwise_distance_mean)
    assert "returned x0: 1 of 1" in single.summary()


def test_continuous_identical_pair_and_effective_distinct():
    solutions = [(1.5, 2.5)] * 3 + [(4.5, 2.5)] * 3
    result = analyze(make_input(solutions), CI, CrnOptions())
    assert result.identical_pair_fraction == pytest.approx(0.4)
    assert result.lb_identical_pair_fraction is not None
    assert "identical-pair fraction" in result.summary()
    assert result.n_returned_initial == 0


def test_plot_marker_sizes_by_multiplicity():
    result = analyze(make_input([(0.0, 0.0)] * 3 + [(3.0, 4.0)]), None, CrnOptions())
    fig, ax = plt.subplots()
    collection = plot(ax, result, "C0", "o", label="solver")
    sizes = collection.get_sizes()
    assert sizes[0] == sizes[1] == sizes[2] == 3 * sizes[3]
    assert len(fig.axes) == 2  # main axes + colorbar axes
    labels = [str(c.get_label()) for c in ax.collections]
    assert {"x0 (3/4 returned)", "centroid"} <= set(labels)
    plt.close(fig)


def test_config_plot_fills_bound_widths():
    experiment = from_names("RNDSRCH", "EXAMPLE-2", problem_fixed_factors={"budget": 10})
    data = build_analysis_input(
        [[0, 10]] * 3,
        [[(0.0,) * 4, (float(i),) * 4] for i in range(3)],
        [[[10.0], [1.0]]] * 3,
        [],
        False,
        (0.0,) * 4,
        (1.0, 2.0, 3.0, 4.0),
        [10.0],
        [0.0],
    )
    fig, _ax = SolutionDispersion(scale="bound_width").plot([data], [experiment])
    plt.close(fig)


def test_movement_quantiles_and_modal_solution():
    # Movements 0, 5, 10, 5: median 5, q90 8.5; modal tie between
    # (0,0) and (3,4) resolves to lexicographically smallest, x0.
    result = analyze(make_input([(0, 0), (3, 4), (6, 8), (3, 4)]), None, CrnOptions())
    assert result.movement_distance_median == pytest.approx(5.0)
    assert result.movement_distance_q90 == pytest.approx(8.5)
    # (3,4) appears twice, so it is the unique mode here.
    assert result.modal_solution_share == pytest.approx(0.5)
    assert not result.modal_is_initial
    np.testing.assert_allclose(result.modal_solution, [3.0, 4.0])
    tied = analyze(make_input([(3, 4), (3, 4), (0, 0), (0, 0)]), None, CrnOptions())
    assert tied.modal_solution_share == pytest.approx(0.5)
    assert tied.modal_is_initial  # tie -> lexicographically smallest
    # Scaled ruler applies to movement quantiles too.
    scaled = analyze(
        make_input([(0, 0), (3, 4), (6, 8), (3, 4)]), None, CrnOptions(), scale=(2.0, 2.0)
    )
    assert scaled.movement_distance_median == pytest.approx(2.5)
    assert "median 5" in result.summary()
    assert "modal solution share: 50.0% (not x0)" in result.summary()


def test_wilson_interval_returned_initial_share():
    from simopt.analysis.solution_dispersion import _wilson_interval

    # Hand case: 3/30 at 95% Wilson is about [0.034, 0.256].
    lb, ub = _wilson_interval(3, 30, 0.95)
    assert lb == pytest.approx(0.0346, abs=1e-3)
    assert ub == pytest.approx(0.2562, abs=1e-3)
    assert _wilson_interval(0, 30, 0.95)[0] == 0.0
    assert _wilson_interval(30, 30, 0.95)[1] == 1.0
    # Small M still gets Wilson bounds (unlike bootstrap bounds).
    result = analyze(make_input([(0, 0), (0, 0), (3, 4)]), CI, CrnOptions())
    assert result.returned_initial_share == pytest.approx(2 / 3)
    assert result.lb_returned_initial_share is not None
    assert result.ub_returned_initial_share is not None
    assert result.lb_returned_initial_share < 2 / 3 < result.ub_returned_initial_share
    assert result.lb_pairwise_distance_mean is None  # bootstrap still suppressed
    no_ci = analyze(make_input([(0, 0), (3, 4)]), None, CrnOptions())
    assert no_ci.lb_returned_initial_share is None


def test_near_initial_tolerance_explicit_only():
    solutions = [(0, 0), (0.3, 0.4), (3, 4), (6, 8)]  # movements 0, 0.5, 5, 10
    default = analyze(make_input(solutions), CI, CrnOptions())
    assert default.near_initial_tolerance is None
    assert default.n_near_initial is None
    assert "near x0" not in default.summary()
    near = analyze(make_input(solutions), CI, CrnOptions(), near_initial_tolerance=1.0)
    assert near.n_near_initial == 2
    assert near.near_initial_share == pytest.approx(0.5)
    assert near.lb_near_initial_share is not None
    text = near.summary()
    assert "near x0 (within 1 scaled units, scale: raw): 2 of 4" in text
    # Tolerance is in scaled units: scale 2 halves movements, so the
    # same radius now also catches movement 5/2=2.5? No: 2.5 > 1.
    scaled = analyze(
        make_input(solutions), None, CrnOptions(), scale=(2.0, 2.0), near_initial_tolerance=1.0
    )
    assert scaled.n_near_initial == 2
    assert "scale: custom" in scaled.summary()
    zero = analyze(make_input(solutions), None, CrnOptions(), near_initial_tolerance=0.0)
    assert zero.n_near_initial == 1  # exact x0 only
    for bad in (-1.0, np.inf, np.nan, True):
        with pytest.raises(ValueError, match="near_initial_tolerance"):
            analyze(make_input(solutions), None, CrnOptions(), near_initial_tolerance=bad)


def test_stuck_fields_all_stuck_and_single():
    result = analyze(make_input([(0.0, 0.0)] * 6), CI, CrnOptions(), near_initial_tolerance=0.5)
    assert result.movement_distance_median == 0.0
    assert result.movement_distance_q90 == 0.0
    assert result.modal_solution_share == 1.0
    assert result.modal_is_initial
    assert result.n_near_initial == 6
    assert result.ub_returned_initial_share == 1.0
    single = analyze(make_input([(3.0, 4.0)]), CI, CrnOptions())
    assert single.movement_distance_median == pytest.approx(5.0)
    assert single.modal_solution_share == 1.0
    assert not single.modal_is_initial
