import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from itertools import combinations


def get_cross_list_pairs(data):
    """Return all (i, j) pairs of feature indices that belong to *different*
    feature groups and never appear together in the same group.
    """
    pairs = set()

    intra_list_pairs = set()
    for sublist in data:
        for u, v in combinations(sublist, 2):
            intra_list_pairs.add(tuple(sorted((u, v))))

    for i, j in combinations(range(len(data)), 2):
        for item_a in data[i]:
            for item_b in data[j]:
                if item_a == item_b:
                    continue
                pair = tuple(sorted((item_a, item_b)))
                if pair not in intra_list_pairs:
                    pairs.add(pair)

    return list(pairs)


def compute_interaction_loss_term(model, X_true, means_dict, F_xi, i, j):
    X_ij = X_true.clone()
    X_ij[:, i] = means_dict[str(i)]
    F_xij = torch.sigmoid(model(X_ij))

    X_inotj = X_true.clone()
    X_inotj[:, j] = means_dict[str(j)]
    F_xinotj = torch.sigmoid(model(X_inotj))

    # Bias-correction term to cancel sigmoid's non-zero mean.
    X_inotij = X_true.clone()

    # 通过把特征替换为均值来模拟干预
    X_inotij[:, i] = means_dict[str(i)]
    X_inotij[:, j] = means_dict[str(j)]

    F_xinotij = torch.sigmoid(model(X_inotij))

    H2j = torch.sum((F_xi - F_xij - F_xinotj + F_xinotij) ** 2) / (
        torch.sum(F_xi ** 2) + 1e-6
    )
    return H2j


def loss_fn(pred, y_true, X_true, model, means_dict, penalized_interactions, alpha=0.2):
    y_true = y_true.view(-1, 1)
    int_loss = 0
    if len(penalized_interactions) > 0:
        X_i = X_true.clone()
        F_xi = torch.sigmoid(model(X_i))

        H2j = 0
        for i, j in penalized_interactions:
            H2j += compute_interaction_loss_term(model, X_true, means_dict, F_xi, i, j)
        int_loss = H2j / len(penalized_interactions)

    classification_loss = F.binary_cross_entropy_with_logits(
        pred, y_true, reduction="mean"
    )
    return classification_loss + alpha * int_loss


class predictiveNet(nn.Module):
    def __init__(self, p):
        super(predictiveNet, self).__init__()
        torch.set_default_dtype(torch.float32)

        self.layers = nn.ModuleList()
        in_size = p["input_dim"]
        for out_size in p["layers"]:
            self.layers.append(nn.Linear(in_size, out_size))
            in_size = out_size

        self.layers.append(nn.Linear(out_size, p["merge_dim"]))
        self.merge_layer = nn.Linear(p["merge_dim"], p["output_size"])

    def forward(self, x):
        for layer in self.layers:
            x = torch.relu(layer(x))
        x = self.merge_layer(x)
        return x


class maskNNTrainer:
    def __init__(self, train_X, train_y, val_X, val_Y, dag_edges, alpha=0.2, params=None):
        """`dag_edges` is a list of feature-index groups that share a common
        cause; the spurious-interaction penalty is applied to pairs that span
        different groups.
        用特征替换和交互掩码来约束神经网络的因果行为
        以特征干预构造交互项，并用交互loss软约束神经网络
        """
        params_default = {
            "layers": [32, 16, 8],
            "reg_l2": 0,
            "val_split": 0.2,
            "batch_size": 64,
            "epochs": 200,
            "learning_rate": 1e-3,
            "regression": False,
        }
        if params is not None:
            for key, value in params.items():
                params_default[key] = value
        params = params_default

        self.batch_size = params["batch_size"]
        self.num_epochs = params["epochs"]
        self.early_stopping_value = 10
        params["input_dim"] = train_X.shape[1]

        self.device = "cpu"
        self.early_stopping = True
        self.print_every = 300

        self.loss_alpha = alpha
        self.dag_edges = dag_edges
        self.penalized_interactions = get_cross_list_pairs(dag_edges)
        feature_means = train_X.mean(axis=0)
        self.means_dict = {
            str(i): feature_means[i].item() for i in range(train_X.shape[1])
        }

        self.train_losses = []
        self.val_losses = []

        self.batched_train_X = (
            torch.from_numpy(self.array_to_batch(train_X, self.batch_size))
            .to(torch.float32)
            .to(self.device)
        )
        self.batched_train_y = (
            torch.from_numpy(self.array_to_batch(train_y, self.batch_size))
            .to(torch.float32)
            .to(self.device)
        )
        self.batched_val_X = (
            torch.from_numpy(self.array_to_batch(val_X, self.batch_size))
            .to(torch.float32)
            .to(self.device)
        )
        self.batched_val_y = (
            torch.from_numpy(self.array_to_batch(val_Y, self.batch_size))
            .to(torch.float32)
            .to(self.device)
        )

        self.model = predictiveNet(p=params)
        self.optimizer = torch.optim.Adam(
            [
                {
                    "params": self.model.parameters(),
                    "weight_decay": params["reg_l2"],
                },
            ],
            lr=params["learning_rate"],
        )

        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            factor=0.5,
            patience=5,
            eps=1e-8,
            cooldown=0,
            min_lr=0,
        )

        self.criterion = loss_fn
        if params["regression"]:
            self.criterion = torch.nn.MSELoss()

    @staticmethod
    def array_to_batch(data, batch_size):
        num_batches = np.floor(len(data) / batch_size)
        if len(data) % batch_size == 0:
            batches = np.array_split(data, num_batches)
        else:
            batches = np.array_split(data[: -(len(data) % batch_size)], num_batches)
        return np.array(batches)

    def train(self):
        self.model.train()
        self.best_val_loss = float("inf")
        loss_counter = 0
        for epoch in range(1, self.num_epochs + 1):
            losses = []
            for X_batch, y_batch in zip(self.batched_train_X, self.batched_train_y):
                self.optimizer.zero_grad()
                pred = self.model(X_batch)

                loss = self.criterion(
                    pred,
                    y_batch,
                    X_batch,
                    self.model,
                    self.means_dict,
                    self.penalized_interactions,
                    self.loss_alpha,
                )
                loss.backward()
                losses.append(loss.item())
                self.optimizer.step()

            self.scheduler.step(np.mean(losses))
            self.train_losses.append(np.mean(losses))

            losses = []
            with torch.no_grad():
                for X_batch, y_batch in zip(self.batched_val_X, self.batched_val_y):
                    y_pred = self.model(X_batch)

                    loss = self.criterion(
                        y_pred,
                        y_batch,
                        X_batch,
                        self.model,
                        self.means_dict,
                        self.penalized_interactions,
                        self.loss_alpha,
                    )
                    losses.append(loss.item())

            self.val_losses.append(np.mean(losses))

            val_loss = self.val_losses[-1]
            if val_loss < self.best_val_loss:
                torch.save(self.model.state_dict(), "best_model.pth")
                self.best_val_loss = val_loss

            if self.early_stopping and epoch > 1:
                if self.val_losses[-1] > self.best_val_loss:
                    loss_counter += 1
                    if loss_counter == self.early_stopping_value:
                        break
                else:
                    loss_counter = 0

            if epoch % self.print_every == 0:
                print(
                    f"Epoch {epoch}, Train Loss: {self.train_losses[-1]}, Val Loss: {self.val_losses[-1]}"
                )

        self.model.load_state_dict(torch.load("best_model.pth"))

    def predict(self, test_X):
        self.model.eval()
        test_X = torch.from_numpy(test_X).to(torch.float32).to(self.device)
        y_test = self.model(test_X)
        return y_test.detach().numpy()
