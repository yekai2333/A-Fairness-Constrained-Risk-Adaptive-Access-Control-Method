# Fairness-Aware Risk-Adaptive Access Control Experiments

This directory contains the reproducible experiment code for the safety- and fairness-constrained risk-adaptive access control method.

Datasets are not included because CASAS Smart Home, UNSW-NB15, and LANL files are large. Place the datasets under `data/` according to `data/README.md`.

## Directory layout

```text
code/
├── src/                         # Core model, preprocessing, metrics, fairness modules
├── experiments/revision/         # Experiment entry scripts
│   ├── data_setup/               # Dataset mapping / preprocessing scripts
│   ├── diagnostics/              # Parameter and diagnostic experiments
│   ├── evaluation/               # Main, baseline, fairness, ablation experiments
│   └── figures/                  # Figure-generation scripts
├── config.yaml                   # Experiment configuration
├── run_all_experiments.py         # Unified experiment launcher
├── requirements.txt              # Python dependencies
├── data/                         # Put datasets here; ignored by Git
├── results/                      # Generated CSV/JSON reports; ignored by Git
└── figures/                      # Generated PNG/PDF figures; ignored by Git
```

## Environment

Python 3.8+ is recommended.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset placement

See `data/README.md` for the expected dataset paths.

The code expects these root paths by default:

- CASAS Smart Home: `data/CASAS Smart Home/labeled/`
- UNSW-NB15: `data/UNSW_NB15_CSV/`
- LANL: `data/LANL/`

If your data is stored elsewhere, edit `config.yaml`.

## Run experiments

Check commands without executing:

```bash
python run_all_experiments.py --profile risk-baseline-main --dry-run
python run_all_experiments.py --profile fairness-main --dry-run
python run_all_experiments.py --profile fairness-baselines --dry-run
```

Run the main experiment:

```bash
python run_all_experiments.py --profile nonlinear-main
```

Run risk-identification baseline comparison:

```bash
python run_all_experiments.py --profile risk-baseline-main
```

Run fairness baseline comparison:

```bash
python run_all_experiments.py --profile fairness-baselines
```

Run ablation experiment:

```bash
python run_all_experiments.py --only ablation
```

Generate figures after results are available:

```bash
python experiments/revision/figures/generate_experiment_figures.py
python experiments/revision/figures/generate_fairness_parameter_validation.py
python experiments/revision/figures/generate_performance_security_fairness_tradeoff.py
```

## Notes

- `data/`, `results/`, and `figures/` are ignored by Git to avoid uploading datasets and generated artifacts.
- The LANL experiment uses a sampled authentication file by default: `data/LANL/auth_sample_2gb.txt`.
- Multi-seed stability experiments are available but can be time-consuming.
