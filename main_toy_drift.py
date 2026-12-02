"""Toy experiment: train a baseline NN and a NN with the spurious-interaction
penalty on a simple SCM with a domain shift, and compare MSE on the
in-distribution test set vs. the intervened distribution.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

from predictive_net import predictiveNetTrainer


N_REP = 10


def run():
    n_samples = 500

    # Observational distribution: A -> Y -> B (B is a descendant of Y).
    A = np.random.normal(0, 1, n_samples)
    Y = 3 * A + np.random.normal(0, 1, n_samples)
    B = Y * 2 + np.random.normal(0, 4, n_samples)

    # Intervention distribution: causal mechanism A -> Y is changed (beta flips
    # sign), the spurious mechanism Y -> B is preserved.
    n_int = n_samples // 5
    A_i = np.random.normal(0, 1, n_int)
    beta = -2
    Y_i = beta * A_i + np.random.normal(0, 1, n_int)
    B_i = Y_i * 2 + np.random.normal(0, 4, n_int)

    data = pd.DataFrame({"A": A, "B": B, "Y": Y})
    data_i = pd.DataFrame({"A": A_i, "B": B_i, "Y": Y_i})

    X = data[["A", "B"]]
    y = data["Y"]
    X_i = data_i[["A", "B"]]
    y_i = data_i["Y"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Baseline NN.
    baseNN = predictiveNetTrainer(X_train.to_numpy(), y_train.to_numpy())
    baseNN.train()
    y_pred_baseNN = baseNN.predict(X_test.to_numpy())
    y_pred_baseNN_i = baseNN.predict(X_i.to_numpy())

    # Penalised NN: penalises the (A, B) interaction term.
    params = {"loss": "MSE_spurious_int", "penalized_interactions": [(0, 1)]}
    newNN = predictiveNetTrainer(X_train.to_numpy(), y_train.to_numpy(), params)
    newNN.train()
    y_pred_newNN = newNN.predict(X_test.to_numpy())
    y_pred_newNN_i = newNN.predict(X_i.to_numpy())

    return (
        mean_squared_error(y_test, y_pred_baseNN),
        mean_squared_error(y_i, y_pred_baseNN_i),
        mean_squared_error(y_test, y_pred_newNN),
        mean_squared_error(y_i, y_pred_newNN_i),
    )


def main():
    mse_baseNN_l = []
    mse_baseNN_i_l = []
    mse_newNN_l = []
    mse_newNN_i_l = []
    for _ in range(N_REP):
        mse_baseNN, mse_baseNN_i, mse_newNN, mse_newNN_i = run()
        mse_baseNN_l.append(mse_baseNN)
        mse_baseNN_i_l.append(mse_baseNN_i)
        mse_newNN_l.append(mse_newNN)
        mse_newNN_i_l.append(mse_newNN_i)

    print("--------- TEST ACC ---------")
    print(
        f"Base NN Model MSE: {np.mean(mse_baseNN_l):.3f} (sd: {np.std(mse_baseNN_l):.3f})"
    )
    print(
        f"New NN Model MSE:  {np.mean(mse_newNN_l):.3f} (sd: {np.std(mse_newNN_l):.3f})"
    )

    print("--------- INTERVENTION ACC ---------")
    print(
        f"Base NN Intervention MSE: {np.mean(mse_baseNN_i_l):.3f} (sd: {np.std(mse_baseNN_i_l):.3f})"
    )
    print(
        f"New NN Intervention MSE:  {np.mean(mse_newNN_i_l):.3f} (sd: {np.std(mse_newNN_i_l):.3f})"
    )


if __name__ == "__main__":
    main()
