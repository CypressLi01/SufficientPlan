# SufficientPlan
## How Much Planning Is Enough?
**Reducing Search and Computation in World-Model Planning**

[Paper](https://arxiv.org/abs/2610.08350) · [Project page](https://cypressli01.github.io/SufficientPlan/) · [Measured results](results/adaptive_comparison.json)

Changbai Li, Sirui Li, Yichen Yang, Tongfei Chen, Zichao Feng, Shuwei Shao, Huobin Tan.

How much search is actually needed to complete a task? SufficientPlan studies redundant planning computation using paired closed-loop outcomes and reuse of invariant observation/goal encodings.

## Code
This repository contains the original experiment implementations, cleaned by removing comments and docstrings without changing their executable syntax trees.

- `sufficientplan/calibration.py`: original paired posterior and budget-selection routines.
- `experiments/core.py`: the same original module for analysis scripts.
- `experiments/cem_solvers.py`: original CEM variants, including `CachedContextActorCEMSolver` and `PairedCachedContextCEMContractSolver` for SCR and numerical checks.
- `experiments/uncached_cem_solver.py`: original uncached C-JEPA comparison.
- `experiments/adaptive_cem_core.py`, `adaptive_cem_solver.py`, `broad_cem_solver.py`: original adaptive search and backbone solver adapters.
- `experiments/eval_order_safe.py`, `eval_adaptive_capture.py`: original evaluator wrappers.
- `experiments/analyze_rollouts.py`, `summarize_*.py`, `analyze_q1_sensitivity.py`: original analysis entrypoints.

Server login, file-transfer, GPU scheduling and temporary recovery scripts are excluded. Model implementations, weights and datasets remain external dependencies. No substitute SCR implementation is included.

## Install and run
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
python -m sufficientplan examples/paired_calibration.json --cap 600
python -m unittest discover -s experiments -p test_core.py -v
```
The example outcome file is **synthetic** (all successes), for checking installation only. Replace it with your calibration outcomes: a JSON object mapping budget values to equally sized arrays of 0/1 outcomes. Each array must follow the same episode/goal/seed order; include the Full reference. Never pass held-out test outcomes to budget selection.

## PSBC
`select` visits ascending candidate budgets and inspects paired outcomes at configured sample sizes. It returns the selected budget, posterior support, stopping reason and actual reference/candidate evaluation counts. The Full reference is shared and counted once. The implementation also supports `empirical`, `fixed_posterior`, and `ordered_fixed` baselines.

The posterior threshold describes evidence under the specified model/prior. It is not a procedure-wide frequentist false-certification guarantee. Freeze the selected budget before independent held-out evaluation. Calibration cost must be accounted for separately when reporting total deployment savings.

## Planner integration
The original planner modules require PyTorch and the corresponding `stable_worldmodel` environment used by the backbone. Add `experiments/` to `PYTHONPATH` to use their original module imports. The cached Actor-CEM solver requires the original model's `prepare_planning_context` and candidate-cost interfaces; it is not a standalone model implementation. The numerical contract class checks the cached path against the original planner.

```bash
PYTHONPATH=experiments python -m unittest discover -s experiments -p test_adaptive_cem_core.py -v
python experiments/analyze_rollouts.py --help
python experiments/summarize_broad_adaptive.py --help
```

## Evaluation assets
`results/adaptive_comparison.json` contains measured aggregates from 500 matched episodes per method and model–task pair. The six pairs span INTACT, LeWM and Fast-LeWM, and Push-T, Cube, Reacher and TwoRoom. Adaptive is our custom elite-cost-stall baseline (three to thirty iterations), not a reproduction of a published adaptive planner. Timings are warmed, synchronized planner-only time with SCR disabled. Compare times within pairs because hardware differs. PSBC uses previously selected frozen configurations; these experiments do not rerun calibration. Two LeWM settings trade success for lower cost; see all configurations rather than assuming universal non-inferiority.

## GitHub Pages
Create a repository named `SufficientPlan`, upload this directory, and select **Settings → Pages → Source: GitHub Actions**. The included workflow publishes `docs/` on pushes to `main`; no build service or API keys are required. The project page discovers its repository link from its GitHub Pages URL.

## Citation
```bibtex
@article{DBLP:journals/corr/abs-2610-08350,
  author  = {Changbai Li and Sirui Li and Yichen Yang and
             Tongfei Chen and Zichao Feng and Shuwei Shao and
             Huobin Tan},
  title   = {How Much Planning Is Enough? Reducing Search and
             Computation in World-Model Planning},
  journal = {CoRR},
  volume  = {abs/2610.08350},
  year    = {2026},
  url     = {https://arxiv.org/abs/2610.08350}
}
```

## License
The original code in this release is offered under the MIT License. External models, datasets and checkpoints retain their respective licenses and are not redistributed here.
