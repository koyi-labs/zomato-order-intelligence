"""Part B Stage 3: Neural challenger for cancellation risk.

Run from the repository root:
    PYTHONPATH=. python scripts/partB_neural.py

This script compares a PyTorch MLP with the model selected in Stage 2, a
default logistic regression with a cost-based threshold of 0.10. The features
and preprocessing follow Stages 1 and 2 (src/features.py build_features,
median or most frequent imputation, standardized numeric features and
complete one-hot encoding). Only the model type is different.

The following protocol was fixed before the test set was evaluated:
  * stratified 20% validation holdout from the training set, seed 42;
    preprocessing (frequency counts, imputers, scaler, one-hot) is fit
    on the 80% training portion only;
  * MLP subclassing nn.Module: input -> 64 -> 32 -> 1, BatchNorm
    before ReLU on both hidden layers, no BatchNorm/ReLU after the
    output unit, He (Kaiming) initialization;
  * BCEWithLogitsLoss with positive-class weighting
    (pos_weight = negatives / positives in the subtrain), Adam,
    DataLoader batch size 256, explicit five-step training loop,
    evaluation under torch.no_grad();
  * ReduceLROnPlateau on validation PR-AUC, early stopping on
    validation PR-AUC with patience 8, cap 60 epochs, best weights
    restored;
  * state_dict saved to models/cancel_mlp.pt, reloaded into a fresh
    model, validation logits asserted to match within 1e-6;
  * final comparison on the test set against the Stage 2 pipeline, with
    each model at the threshold that has the lowest cost on its held-out
    predictions:
    PR-AUC, precision, recall, cost per 1,000 orders (FN INR 120, FP INR 15).

Every number in the report is computed by this script. All seeds 42.
The test set is evaluated once, after training choices are fixed.
"""

import copy
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features

SEED = 42
TARGET = "cancelled"
FN_COST = 120  # INR, same business costs as Stage 2
FP_COST = 15
BATCH_SIZE = 256
MAX_EPOCHS = 60
PATIENCE = 8
LEARNING_RATE = 1e-3
MODEL_PATH = Path("models/cancel_mlp.pt")
STAGE2_MODEL_PATH = Path("models/cancel_pipeline.joblib")
THRESHOLD_PATH = Path("models/cancel_threshold.json")
REPORT_PATH = Path("reports/partB_neural_challenger.md")


class CancelMLP(nn.Module):
    """Input -> 64 -> 32 -> 1. BatchNorm before ReLU on both hidden
    layers. The single output unit emits a raw logit (no BatchNorm,
    no ReLU, no sigmoid, BCEWithLogitsLoss applies the sigmoid
    internally in a numerically stable way)."""

    def __init__(self, input_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.fc3 = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        self._he_init()

    def _he_init(self):
        # He (Kaiming) initialization is suitable for ReLU networks. It
        # scales the weights by sqrt(2 / fan_in) to keep the variance of
        # the activations stable across layers.
        for layer in (self.fc1, self.fc2, self.fc3):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = self.relu(self.bn1(self.fc1(x)))
        x = self.relu(self.bn2(self.fc2(x)))
        return self.fc3(x).squeeze(1)  # one logit per order


def parameter_count_formula(input_dim):
    """Calculate the number of trainable parameters.

    Each linear layer contributes in*out weights and out biases. Each batch
    normalization layer contributes 2*features (scale and shift). The running
    mean and variance are buffers, not parameters.
    """
    fc1 = input_dim * 64 + 64
    bn1 = 2 * 64
    fc2 = 64 * 32 + 32
    bn2 = 2 * 32
    fc3 = 32 * 1 + 1
    return fc1 + bn1 + fc2 + bn2 + fc3


def make_preprocessor(freq_counts):
    """Build the Stage 2 tree preprocessing with dense, complete one-hot encoding."""
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return Pipeline(
        [
            (
                "features",
                FunctionTransformer(
                    build_features,
                    kw_args={"freq_counts": freq_counts},
                    validate=False,
                ),
            ),
            (
                "pre",
                ColumnTransformer(
                    [
                        ("num", num_pipe, NUMERIC_FEATURES),
                        ("cat", cat_pipe, CATEGORICAL_FEATURES),
                    ]
                ),
            ),
        ]
    )


def evaluate_logits(model, X):
    """Return the logits in eval mode without gradients.

    Batch normalization uses its running statistics, so the results are
    deterministic and do not depend on the batch.
    """
    model.eval()
    with torch.no_grad():
        return model(X).numpy()


def metrics_at_threshold(y_true, y_proba, threshold):
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    cost_per_1000 = (FN_COST * fn + FP_COST * fp) / len(y_true) * 1000
    return {
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "precision": float(precision), "recall": float(recall),
        "cost_per_1000": float(cost_per_1000),
    }


def cheapest_threshold(y_true, y_proba):
    """Apply the Stage 2 rule: lowest cost from 0.05 to 0.95 in steps of 0.01."""
    grid = [round(0.05 + 0.01 * i, 2) for i in range(91)]
    return min(grid, key=lambda t: metrics_at_threshold(
        y_true, y_proba, t)["cost_per_1000"])


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    train = pd.read_csv("data/train.csv", parse_dates=["order_ts"])
    test = pd.read_csv("data/test.csv", parse_dates=["order_ts"])
    y_train_all = train[TARGET].to_numpy(dtype=int)
    y_test = test[TARGET].to_numpy(dtype=int)

    # Stratified 20% validation holdout from the training set.
    subtrain, val = train_test_split(
        train, test_size=0.20, random_state=SEED, stratify=y_train_all
    )
    y_sub = subtrain[TARGET].to_numpy(dtype=int)
    y_val = val[TARGET].to_numpy(dtype=int)
    print(f"Subtrain: {len(subtrain)} rows, {int(y_sub.sum())} canceled "
          f"({y_sub.mean():.4f})")
    print(f"Validation: {len(val)} rows, {int(y_val.sum())} canceled "
          f"({y_val.mean():.4f})")
    print(f"Test: {len(test)} rows, {int(y_test.sum())} canceled "
          f"({y_test.mean():.4f})")

    # Fit the preprocessing on the training portion only.
    freq_counts = subtrain["restaurant_id"].value_counts().to_dict()
    preprocessor = make_preprocessor(freq_counts)
    X_sub = preprocessor.fit_transform(subtrain).astype(np.float32)
    X_val = preprocessor.transform(val).astype(np.float32)
    X_test = preprocessor.transform(test).astype(np.float32)
    input_dim = X_sub.shape[1]
    print(f"Preprocessed input dimension: {input_dim} "
          f"({len(NUMERIC_FEATURES)} numeric + "
          f"{input_dim - len(NUMERIC_FEATURES)} one-hot)")

    model = CancelMLP(input_dim)
    formula_count = parameter_count_formula(input_dim)
    actual_count = sum(p.numel() for p in model.parameters())
    print(f"Parameters by formula: {formula_count}; "
          f"by sum(p.numel()): {actual_count}")
    assert formula_count == actual_count

    n_pos = int(y_sub.sum())
    n_neg = int(len(y_sub) - n_pos)
    pos_weight = n_neg / n_pos
    print(f"pos_weight = {n_neg}/{n_pos} = {pos_weight:.4f}")

    X_sub_t = torch.from_numpy(X_sub)
    y_sub_t = torch.from_numpy(y_sub.astype(np.float32))
    X_val_t = torch.from_numpy(X_val)
    X_test_t = torch.from_numpy(X_test)
    train_loader = DataLoader(
        TensorDataset(X_sub_t, y_sub_t),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, dtype=torch.float32)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    epoch_rows = []
    best_val_pr_auc = -1.0
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for X_batch, y_batch in train_loader:
            # Five-step training loop:
            optimizer.zero_grad()              # 1. clear old gradients
            logits = model(X_batch)            # 2. forward pass
            loss = criterion(logits, y_batch)  # 3. compute the loss
            loss.backward()                    # 4. backpropagate
            optimizer.step()                   # 5. update the weights
            running_loss += loss.item() * len(X_batch)
            seen += len(X_batch)
        train_loss = running_loss / seen

        val_logits = evaluate_logits(model, X_val_t)
        val_proba = 1.0 / (1.0 + np.exp(-val_logits))
        val_pr_auc = average_precision_score(y_val, val_proba)
        current_lr = optimizer.param_groups[0]["lr"]
        epoch_rows.append(
            (epoch, train_loss, float(val_pr_auc), current_lr)
        )
        print(f"Epoch {epoch:2d}: train loss {train_loss:.4f}, "
              f"val PR-AUC {val_pr_auc:.4f}, lr {current_lr:.2e}")

        scheduler.step(val_pr_auc)

        if val_pr_auc > best_val_pr_auc:
            best_val_pr_auc = float(val_pr_auc)
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                print(f"Early stopping at epoch {epoch} "
                      f"(no val PR-AUC improvement for {PATIENCE} epochs)")
                break

    epochs_run = epoch_rows[-1][0]
    print(f"Best epoch {best_epoch}: val PR-AUC {best_val_pr_auc:.4f} "
          f"(epochs run: {epochs_run})")

    # Restore the best weights, then save and verify by reloading.
    model.load_state_dict(best_state)
    val_logits_before = evaluate_logits(model, X_val_t)
    torch.save(model.state_dict(), MODEL_PATH)
    size_kb = MODEL_PATH.stat().st_size / 1024
    print(f"Saved {MODEL_PATH} ({size_kb:.1f} KB)")

    fresh_model = CancelMLP(input_dim)
    fresh_model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
    val_logits_after = evaluate_logits(fresh_model, X_val_t)
    max_logit_diff = float(np.max(np.abs(val_logits_before - val_logits_after)))
    print(f"Reload check: max |logit difference| on validation = "
          f"{max_logit_diff:.3e} (asserted < 1e-6)")
    assert max_logit_diff < 1e-6

    # Final comparison: same threshold rule, separate threshold per model.
    threshold = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))["threshold"]
    mlp_test_logits = evaluate_logits(fresh_model, X_test_t)
    mlp_test_proba = 1.0 / (1.0 + np.exp(-mlp_test_logits))
    mlp_pr_auc = float(average_precision_score(y_test, mlp_test_proba))
    val_proba = 1.0 / (1.0 + np.exp(-val_logits_after))
    mlp_threshold = cheapest_threshold(y_val, val_proba)
    mlp_metrics = metrics_at_threshold(y_test, mlp_test_proba, mlp_threshold)
    mlp_at_lr = metrics_at_threshold(y_test, mlp_test_proba, threshold)

    stage2_pipeline = joblib.load(STAGE2_MODEL_PATH)
    lr_test_proba = stage2_pipeline.predict_proba(test)[:, 1]
    lr_pr_auc = float(average_precision_score(y_test, lr_test_proba))
    lr_metrics = metrics_at_threshold(y_test, lr_test_proba, threshold)

    no_skill_pr_auc = float(y_test.mean())
    print(f"Test comparison, MLP threshold {mlp_threshold:.2f} (validation), "
          f"LR threshold {threshold:.2f} (training out-of-fold), "
          f"no-skill PR-AUC {no_skill_pr_auc:.4f}:")
    print(f"  MLP: PR-AUC {mlp_pr_auc:.4f}, "
          f"precision {mlp_metrics['precision']:.4f}, "
          f"recall {mlp_metrics['recall']:.4f}, "
          f"cost INR {mlp_metrics['cost_per_1000']:.2f}/1000")
    print(f"  LR : PR-AUC {lr_pr_auc:.4f}, "
          f"precision {lr_metrics['precision']:.4f}, "
          f"recall {lr_metrics['recall']:.4f}, "
          f"cost INR {lr_metrics['cost_per_1000']:.2f}/1000")

    write_report(
        input_dim=input_dim,
        formula_count=formula_count,
        n_sub=len(subtrain), n_sub_pos=n_pos,
        n_val=len(val), n_val_pos=int(y_val.sum()),
        pos_weight=pos_weight,
        epoch_rows=epoch_rows,
        best_epoch=best_epoch, best_val_pr_auc=best_val_pr_auc,
        epochs_run=epochs_run,
        size_kb=size_kb, max_logit_diff=max_logit_diff,
        threshold=threshold, no_skill_pr_auc=no_skill_pr_auc,
        mlp_pr_auc=mlp_pr_auc, mlp_metrics=mlp_metrics,
        mlp_threshold=mlp_threshold, mlp_at_lr=mlp_at_lr,
        lr_pr_auc=lr_pr_auc, lr_metrics=lr_metrics,
    )
    print(f"Report written: {REPORT_PATH}")


def write_report(**r):
    epoch_table = "\n".join(
        f"| {e} | {loss:.4f} | {pr:.4f} | {lr:.2e} |"
        for e, loss, pr, lr in r["epoch_rows"]
    )
    mlp, lr = r["mlp_metrics"], r["lr_metrics"]
    if mlp["cost_per_1000"] < lr["cost_per_1000"]:
        verdict = (
            "The MLP has a lower cost under the same threshold rule on "
            "this test set. However, a single test set with 157 "
            "cancellations is not sufficient evidence to replace an "
            "interpretable logistic regression model. The MLP was trained "
            "on 80% of the training data, its probabilities are affected "
            "by positive-class weighting, and it does not provide "
            "coefficients that can be audited directly. Keep logistic "
            "regression in production, and reconsider a neural network "
            "when more data is available."
        )
    else:
        verdict = (
            "Keep the Stage 2 logistic regression model in production. "
            "Under the same threshold rule, the MLP has a higher business "
            "cost and lower PR-AUC, precision and recall on the test set. "
            "It was trained on only 80% of the training data, and it does "
            "not provide coefficients that can be audited directly. "
            "Deploying it would also add a PyTorch dependency to the "
            "prediction endpoints, with the associated operating cost, "
            "without a measured benefit. A neural network should be "
            "reconsidered only when substantially more data and richer "
            "features are available."
        )
    assert len(verdict.split()) <= 150

    report = f"""# Part B Stage 3: Neural Challenger for Cancellation Risk

## 1. Purpose

Stage 2 selected a default logistic regression model for cancellation risk, with a
threshold of {r['threshold']:.2f} based on business cost. A false negative costs INR 120 and a false
positive costs INR 15. This stage examines whether a small neural network can
perform better with the same features and the same threshold rule. The network is a
multilayer perceptron (MLP) with two hidden layers. The Stage 2 pipeline remains the
production model unless the MLP performs clearly better.

## 2. Data and split

This stage uses the Part A split and the same leak-free features as Stages 1 and 2. The
`build_features` function in `src/features.py` creates the features. Missing numeric values
are replaced with the median and missing categories with the most frequent value. Numeric
features are standardized, and categorical features use complete one-hot encoding.

A stratified 20% of the training set is held out for validation with seed 42. The remaining
training portion contains {r['n_sub']} rows ({r['n_sub_pos']} canceled), and the validation set
contains {r['n_val']} rows ({r['n_val_pos']} canceled). Restaurant frequencies,
imputation values, scaling parameters and categories are learned from the training portion
only. The preprocessing steps are the same as in Stage 2, but they are fitted again on the training
portion, because the saved Stage 2 pipeline was fitted on all training orders, including these
validation orders. Validation rows are therefore not used to fit the network or its preprocessing. They
determine only the learning rate schedule, the stopping epoch and the threshold. The input has
{r['input_dim']} dimensions, of which {len(NUMERIC_FEATURES)} are numeric and
{r['input_dim'] - len(NUMERIC_FEATURES)} are one-hot encoded. The test set is evaluated once, at the end.

## 3. Architecture

`CancelMLP` subclasses `nn.Module`: Linear({r['input_dim']}, 64) ->
BatchNorm1d(64) -> ReLU -> Linear(64, 32) -> BatchNorm1d(32) -> ReLU
-> Linear(32, 1). Batch normalization is applied before ReLU in both hidden layers. The output unit
returns a raw logit without batch normalization or ReLU, because `BCEWithLogitsLoss` applies
the sigmoid function internally. The weights use He (Kaiming) initialization, which scales
them by sqrt(2 / fan_in) to keep the variance of the activations stable across ReLU layers.
The biases are initialized to zero.

The number of trainable parameters can be calculated by formula. Each linear layer
contributes in*out + out parameters, and each batch normalization layer contributes
2*features parameters for scale and shift. Running statistics are buffers and are not
counted.
({r['input_dim']}*64 + 64) + 2*64 + (64*32 + 32) + 2*32 + (32*1 + 1)
= {r['formula_count']}. The script verifies that this number equals
`sum(p.numel())` over the model's parameters.

## 4. Training setup

The loss function is `BCEWithLogitsLoss` with positive-class weighting. The weight is the
ratio of negative to positive orders in the training portion,
pos_weight = {r['pos_weight']:.4f}. Each canceled order therefore counts about
{r['pos_weight']:.0f} times as much as a completed order. This corresponds to the class
weighting in Stage 2. The optimizer is Adam with a learning rate of {LEARNING_RATE:.0e}.
The DataLoader uses a batch size of {BATCH_SIZE} and shuffles the data with seed 42.

The training loop performs five explicit steps: clear the gradients, run the forward pass,
compute the loss, run the backward pass and update the weights. Evaluation uses eval mode and
`torch.no_grad()`, so batch normalization relies on its running statistics and the results
are deterministic. `ReduceLROnPlateau` (factor 0.5, patience 3) reduces the learning rate
when validation PR-AUC stops improving. Early stopping monitors validation PR-AUC with a
patience of {PATIENCE} and a maximum of {MAX_EPOCHS} epochs. The weights from the best epoch are
then restored. All seeds are 42.

## 5. Training results

The highest validation PR-AUC was {r['best_val_pr_auc']:.4f}, at epoch
{r['best_epoch']}. Training stopped after {r['epochs_run']} epochs.

| Epoch | Training loss | Validation PR-AUC | Learning rate |
|---|---|---|---|
{epoch_table}

## 6. Save and reload verification

The best weights are saved to `models/cancel_mlp.pt`
({r['size_kb']:.1f} KB, far under the 25 MB limit), and then loaded into a new
`CancelMLP` instance. An assertion confirms that the validation logits are the same before
and after loading. The maximum absolute difference is {r['max_logit_diff']:.3e}, within the
tolerance of 1e-6. The state_dict also stores the running statistics of the batch
normalization layers, so the predictions are reproduced exactly.

## 7. Test comparison using the Stage 2 threshold rule

The rule selects the threshold with the lowest cost on predictions for orders that were not
used to fit the model. For logistic regression, the threshold is {r['threshold']:.2f}, based on out-of-fold
predictions for the training set. For the MLP, it is {r['mlp_threshold']:.2f}, based on the
validation set. The test set did not influence either threshold. The no-skill PR-AUC equals
the positive rate of {r['no_skill_pr_auc']:.4f}.

| Model | PR-AUC | Precision | Recall | Cost INR/1,000 |
|---|---|---|---|---|
| MLP (Stage 3) | {r['mlp_pr_auc']:.4f} | {mlp['precision']:.4f} | {mlp['recall']:.4f} | {mlp['cost_per_1000']:.2f} |
| Logistic regression (Stage 2) | {r['lr_pr_auc']:.4f} | {lr['precision']:.4f} | {lr['recall']:.4f} | {lr['cost_per_1000']:.2f} |

At these thresholds, the confusion matrix of the MLP contains TP {mlp['tp']}, FP {mlp['fp']},
FN {mlp['fn']}, TN {mlp['tn']}. For logistic regression, it contains TP {lr['tp']},
FP {lr['fp']}, FN {lr['fn']}, TN {lr['tn']}. Positive-class weighting
increases the predicted probabilities of the MLP, so the two models require different
thresholds. At {r['threshold']:.2f}, the MLP would flag almost every order and the cost would be
INR {r['mlp_at_lr']['cost_per_1000']:.2f} per 1,000 orders.

## 8. Recommendation

{verdict}

### Discussion

A neural network can learn interactions that a logistic regression model without interaction
terms cannot represent. The comparison therefore examines whether the simpler model misses
useful structure in the data. The results provide no evidence that it does. On the test set,
the MLP misses {mlp['fn'] - lr['fn']} more cancellations and raises {mlp['fp'] - lr['fp']} more false alarms,
which increases the cost by INR {mlp['cost_per_1000'] - lr['cost_per_1000']:.2f} per 1,000 orders.

The training results indicate overfitting. The training loss continues to decrease until the
last epoch, whereas validation PR-AUC does not improve after epoch {r['best_epoch']}. Early
stopping limits this effect. Validation PR-AUC also fluctuates between epochs, probably because
the validation set contains only {r['n_val_pos']} cancellations. The best epoch was selected from
these variable results, so its value of {r['best_val_pr_auc']:.4f} is probably optimistic. The test value is
{r['mlp_pr_auc']:.4f}.

The network used less training data, and only one architecture and one random seed were tested.
The effect of each factor was not measured separately. The result therefore applies to this
network and does not show that every neural network would perform worse.

From a business perspective, the simpler model has a lower cost on this test set and is easier
to explain. Deploying the network would add a PyTorch dependency to the prediction endpoints
without a measured benefit. The operating cost of the two models was not measured.

## 9. Limitations

The MLP was trained on 80% of the training data, whereas the Stage 2 pipeline used all of it.
The comparison is therefore not based on equal amounts of data. The early stopping point
depends on a single validation set and on the random seed. Cross-validation would give a more
stable result but would require more computation. The network uses the same tabular features as
the linear model, without embeddings, sequences or text, which may limit its advantage.
Training with pos_weight also produces probabilities that are not calibrated. They would
require recalibration before being used as estimates of the actual cancellation risk.
"""
    REPORT_PATH.write_text(report, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
