# Reproducibility code

Minimal code to reproduce the two experiments reported in the paper.

## Setup

```bash
pip install -r requirements.txt
```

Tested with Python 3.10.

## Experiments

### 1. Toy SCM with distribution shift (`main_toy_drift.py`)

A synthetic experiment on the SCM `A -> Y -> B` where the `A -> Y`
mechanism is intervened upon at test time while the `Y -> B`
mechanism is preserved. Compares a baseline MLP against an MLP whose
loss penalises the spurious `(A, B)` interaction term.

```bash
python main_toy_drift.py
```

No external data is required; everything is generated in-script.
Outputs MSE on the in-distribution test set and on the intervened
distribution, averaged over 10 repetitions.

### 2. Rogue-wave classification (`main_waves.py`)

Trains a maskNN with the spurious-interaction penalty on the FOWD/CDIP
rogue-wave dataset, evaluates the cross-subset (causal-invariance)
score across the data slices defined in
`utils_roguewaves/constants.py`, and reports the score on the held-out
validation stations.

```bash
python main_waves.py --data_path /path/to/fowd-agg-parquet/
```

Useful flags:

- `--feature_group E18` — feature grouping (DAG) from
  `feature_groups.py`. Only `E18` is shipped.
- `--alpha 0.2` — weight of the spurious-interaction penalty.
- `--subset_execution` — run on a 10% sample for a fast sanity check.
- `--seed 0` — random seed.

The data is expected as one `*-agg.parquet` file per station, following
the FOWD aggregate schema. Validation station prefixes are listed in
`utils_roguewaves/constants.py::VALIDATION_STATIONS`.

## Files

```
main_toy_drift.py        # toy-SCM experiment entry point
main_waves.py            # rogue-wave experiment entry point
predictive_net.py        # MLP + interaction-penalty MSE loss (toy experiment)
maskNN.py                # maskNN classifier + interaction penalty (waves)
feature_groups.py        # feature-group / DAG specifications
utils.py                 # ignorance skill score and helpers
utils_roguewaves/
    constants.py         # data subsets, training constants, station list
    data_functions.py    # FOWD parquet loaders and preprocessing
```
