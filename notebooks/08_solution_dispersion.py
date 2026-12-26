# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 08 · How Much Do Returned Solutions Vary?
#
# SimOpt's diagnostics describe the **score** $f(\hat{x})$, not the returned
# **answer** $\hat{x}$ itself. Two runs can return very different policies
# with nearly the same cost, which matters if you must implement one.
# Felice, Shashaani, Eckman & Sanchez (WSC 2024) plot the range of returned
# solutions; `solution_dispersion` turns that figure into statistics with
# bootstrap intervals, plus a stuck/mover decomposition: low dispersion
# can mean a solver never moved, not that it is consistent.

# %%
import matplotlib.pyplot as plt

from simopt.analysis.solution_dispersion import SolutionDispersion, analyze
from simopt.analysis.terminal_progress import TerminalProgress
from simopt.experiment import Experiment
from simopt.experiment.api import SimulationConfig, run
from simopt.models.sscont import SSContMinCost
from simopt.options import ConfidenceIntervalOptions, CrnOptions
from simopt_solvers import ASTRODF, NelderMead

# %% [markdown]
# ## Two solvers on an (s, S) inventory problem
# Decision vector $(s, S - s)$; ten macroreplications at budget 500.
# Bootstrap intervals are approximate at small counts, none below five;
# Wilson share intervals appear when ci_options is given.

# %%
simulation_config = SimulationConfig(n_mreps=10, n_preps=20, n_preps_x0_xstar=30)
ci_options = ConfidenceIntervalOptions(n_bootstraps=100)
problem = SSContMinCost(fixed_factors={"budget": 500})
experiments = [Experiment(solver=s, problem=problem) for s in (ASTRODF(), NelderMead())]
results = run(experiments, simulation_config)

# %% [markdown]
# ## Score view, then answer view
# Cost first, then dispersion in raw units by default, so a solver's
# numbers do not change when another solver joins. Normalization only
# under a named fixed scale, stated in the summary.

# %%
TerminalProgress(plot_type="box").plot(results, experiments)
plt.show()
for result, experiment in zip(results, experiments, strict=True):
    print(experiment.solver.name)
    print(analyze(result, ci_options, CrnOptions()).summary(), "\n")

# %% [markdown]
# Scatter: policies coloured by objective, size by exact-return
# multiplicity; black `x` is $x_0$ with count, open marker the centroid.

# %%
SolutionDispersion().plot(results, experiments)
plt.show()

# %% [markdown]
# ## Reading the numbers
# - Large pairwise distance, tight objective distribution: the budget
#   does not pin down the answer. One run's policy is a choice among
#   near-equal alternatives.
# - Read dispersion with the returned-$x_0$ share: mostly-$x_0$ means
#   stuck; mover-only distance says how much movers disagree, median
#   movement catches near-stuck solvers that technically moved, and
#   the modal share shows repeated return of one answer.
# - No distance against $x^*$: without a known optimum it is the best
#   solution found in the group, so distances against it are optimistic
#   and move when solvers are added.
# - Intervals resample macroreplications only; approximate at small
#   counts, centroid interval in particular.
