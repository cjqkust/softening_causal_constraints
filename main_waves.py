"""Rogue-wave classification with the spurious-interaction-penalised maskNN.

Trains a maskNN on the full training set, then trains one model per
data subset to estimate the cross-subset (causal-invariance) score, and
finally evaluates on the held-out validation stations.
"""

import argparse
import glob
import os
import pickle
import random
import time

import numpy as np
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split

import utils_roguewaves.constants as uc
import utils_roguewaves.data_functions as udf
from feature_groups import FEATURE_GROUPS
from maskNN import maskNNTrainer
from utils import score, print_metrics


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data_path",
        type=str,
        default="data/",
        help="Path to folder containing the *-agg.parquet files.",
    )
    p.add_argument(
        "--feature_group",
        type=str,
        default="E18",
        choices=list(FEATURE_GROUPS.keys()),
        help="Which feature grouping (DAG) from feature_groups.py to use.",
    )
    p.add_argument(
        "--alpha",
        type=float,
        default=0.2,
        help="Weight of the spurious-interaction penalty in the loss.",
    )
    p.add_argument(
        "--subset_execution",
        action="store_true",
        help="Run on a 10%% sample of the data (faster, for sanity checks).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for numpy and Python's random module.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    start = time.time()

    np.random.seed(args.seed)
    random.seed(args.seed)

    feature_group = args.feature_group
    model_feature_groups = FEATURE_GROUPS[feature_group]
    model_features = list({f for grp in model_feature_groups for f in grp})
    feature_group_idx = [
        [model_features.index(feat) for feat in grp] for grp in model_feature_groups
    ]
    print(feature_group_idx)

    metrics_dict = {}

    # 1. Load data ----------------------------------------------------------
    infiles = []
    validation_infiles = []
    for f in sorted(glob.glob(os.path.join(args.data_path, "*-agg.parquet"))):
        if any(os.path.basename(f).startswith(s) for s in uc.VALIDATION_STATIONS):
            validation_infiles.append(f)
        else:
            infiles.append(f)

    df_all = udf.read_files(infiles)
    df_all = udf.convert_log_features(df_all)
    df_all = udf.drop_invalid(df_all, model_features)
    df_all = udf.apply_constraints(df_all, uc.BASE_CONSTRAINTS)
    df_all["day_of_year"] = df_all.aggregate_100_start_time.dt.dayofyear

    if args.subset_execution:
        df_all = df_all.sample(int(df_all.shape[0] * 0.1))

    # 2. Prepare data -------------------------------------------------------
    df_train, df_val = udf.train_test_split(df_all, train_ratio=uc.TRAIN_SIZE)
    x_train, y_train = udf.get_model_inputs(df_train, model_features)
    x_val, y_val = udf.get_model_inputs(df_val, model_features)

    preprocess = RobustScaler(quantile_range=(1e-2, 100 - 1e-2))
    preprocess.fit(x_train)
    x_train = preprocess.transform(x_train)
    x_val = preprocess.transform(x_val)

    print(
        "\n".join(
            [
                f"train samples: {len(y_train)}",
                f"train base rate: {np.count_nonzero(y_train) / len(y_train)}",
                f"val samples: {len(y_val)}",
                f"val base rate: {np.count_nonzero(y_val) / len(y_val)}",
            ]
        )
    )

    sub_xy = udf.generate_subsets(df_train, model_features)
    for subset, (sub_x, sub_y) in sub_xy.items():
        sub_x_pre = preprocess.transform(sub_x)
        sub_xy[subset] = (
            np.array(sub_x_pre, dtype="float32"),
            np.array(sub_y, dtype="float32"),
        )

    for subset, (sub_x, sub_y) in sub_xy.items():
        print(f"{subset}: {len(sub_y) / 1e6:.2f}M")

    # 3. Train main model on full training set ------------------------------
    base_rate = float(y_train.sum()) / len(y_train)
    model_layers = list(uc.MLP_LAYERS)

    params = {
        "layers": model_layers,
        "epochs": uc.EPOCHS,
        "learning_rate": uc.LEARNING_RATE,
        "batch_size": 1024,
        "base_rate": base_rate,
        "merge_dim": model_layers[-1],
        "output_size": 1,
    }

    model = maskNNTrainer(
        x_train,
        y_train.to_numpy().reshape(-1, 1),
        x_val,
        y_val.to_numpy().reshape(-1, 1),
        feature_group_idx,
        params=params,
        alpha=args.alpha,
    )
    model.train()

    metrics_dict["score_nn_train"] = score(model.predict(x_train), y_train)
    metrics_dict["score_nn_val"] = score(model.predict(x_val), y_val)

    for key, value in metrics_dict.items():
        print(key, value)

    # 4. Cross-subset (causal-invariance) score -----------------------------
    params["epochs"] = 100
    score_CI_nn = 0
    for subset, (sub_x, sub_y) in sub_xy.items():
        sub_test_X = []
        sub_test_Y = []
        for sub, (x, y) in sub_xy.items():
            if sub != subset:
                sub_test_X.append(x)
                sub_test_Y.append(y)
        sub_test_X = np.concatenate(sub_test_X, axis=0)
        sub_test_Y = np.concatenate(sub_test_Y)

        sub_X_train, sub_X_val, sub_Y_train, sub_Y_val = train_test_split(
            sub_x, sub_y, test_size=0.2, random_state=42
        )

        print(f"4-2 subset: {subset}")
        mg = maskNNTrainer(
            sub_X_train,
            sub_Y_train.reshape(-1, 1),
            sub_X_val,
            sub_Y_val.reshape(-1, 1),
            feature_group_idx,
            params=params,
            alpha=args.alpha,
        )
        mg.train()
        pred_subset = mg.predict(sub_test_X)
        score_CI_nn += score(pred_subset, sub_test_Y)

    metrics_dict["score_CI_nn"] = score_CI_nn / len(sub_xy)

    # 5. Held-out validation stations ---------------------------------------
    HINDCAST_FEATURES = [
        f.replace("sea_state_dynamic_", "ecmwf_hindcast_").replace(
            "direction_", "ecmwf_hindcast_"
        )
        for f in model_features
    ]

    df_test = udf.read_files(validation_infiles)
    df_test = udf.convert_log_features(df_test)
    df_test = udf.drop_invalid(df_test, model_features + HINDCAST_FEATURES)
    df_test["day_of_year"] = df_test.aggregate_100_start_time.dt.dayofyear

    x_test, y_test = udf.get_model_inputs(df_test, model_features)
    y_test = y_test.values
    x_test = preprocess.transform(x_test.values)

    metrics_dict["score_nn_test"] = score(model.predict(x_test), y_test)

    print(feature_group)
    print_metrics(metrics_dict)

    out_path = f"metrics_dict_{feature_group}.pickle"
    with open(out_path, "wb") as handle:
        pickle.dump(metrics_dict, handle, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"elapsed: {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
