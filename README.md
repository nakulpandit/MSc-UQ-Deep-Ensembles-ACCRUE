# MSc UQ: Deep Ensembles and ACCRUE

Comparing two approaches to uncertainty quantification in neural-network regression

1. Deep Ensembles
2. ACCRUE
3. Direct comparison using identical data, splits, seeds, and metrics

## Repository structure

- `deep_ensembles.ipynb` — implementation and evaluation of Deep Ensembles
- `accrue.ipynb` — implementation and evaluation of ACCRUE
- `comparison.ipynb` — controlled comparison of both methods
- `real_data_comparison.ipynb` — paired real-data benchmark on the UCI
  Combined Cycle Power Plant dataset
- `requirements.txt` — Python dependencies

## Research objective

The objective is to compare the predictive accuracy, uncertainty quality,
calibration, and out-of-distribution behaviour of Deep Ensembles and ACCRUE
under a reproducible experimental setup.

## Initial experimental plan

Both methods will use:

- the same synthetic regression dataset;
- the same train, validation, and test splits;
- fixed random seeds;
- comparable neural-network architectures;
- identical evaluation points and plots.

Initial metrics will include:

- RMSE;
- Gaussian negative log-likelihood;
- empirical interval coverage;
- mean prediction-interval width;
- calibration behaviour;
- uncertainty under distribution shift.

## Real-data phase

`real_data_comparison.ipynb` extends the controlled comparison to a real
engineering regression dataset used in the original Deep Ensembles paper. It
contains:

- a conventional paired 80/10/10 random split;
- a temperature-based shift experiment with held-out ID, near-OOD, and
  far-OOD test regions;
- Deep Ensembles and ACCRUE trained with identical splits and train-only
  normalisation;
- RMSE, Gaussian NLL, CRPS, calibration MAE, 68%/95% coverage, interval width,
  uncertainty-error rank correlation, and computational-cost measurements;
- paired differences and paired bootstrap 95% confidence intervals;
- saved predictions, tables, configuration, and diagnostic figures under
  `results/real_data/power_plant/`.

The notebook starts in `RUN_MODE = "check"`, which performs a reduced pipeline
test. After that run succeeds, change it to `RUN_MODE = "full"` for the final
20-seed, five-member experiment.

## Installation

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```
