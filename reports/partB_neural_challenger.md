# Part B Stage 3: Neural Challenger for Cancellation Risk

## 1. Purpose

Stage 2 selected a default logistic regression model for cancellation risk, with a
threshold of 0.10 based on business cost. A false negative costs INR 120 and a false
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
training portion contains 7654 rows (501 canceled), and the validation set
contains 1914 rows (125 canceled). Restaurant frequencies,
imputation values, scaling parameters and categories are learned from the training portion
only. The preprocessing steps are the same as in Stage 2, but they are fitted again on the training
portion, because the saved Stage 2 pipeline was fitted on all training orders, including these
validation orders. Validation rows are therefore not used to fit the network or its preprocessing. They
determine only the learning rate schedule, the stopping epoch and the threshold. The input has
36 dimensions, of which 15 are numeric and
21 are one-hot encoded. The test set is evaluated once, at the end.

## 3. Architecture

`CancelMLP` subclasses `nn.Module`: Linear(36, 64) ->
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
(36*64 + 64) + 2*64 + (64*32 + 32) + 2*32 + (32*1 + 1)
= 4673. The script verifies that this number equals
`sum(p.numel())` over the model's parameters.

## 4. Training setup

The loss function is `BCEWithLogitsLoss` with positive-class weighting. The weight is the
ratio of negative to positive orders in the training portion,
pos_weight = 14.2774. Each canceled order therefore counts about
14 times as much as a completed order. This corresponds to the class
weighting in Stage 2. The optimizer is Adam with a learning rate of 1e-03.
The DataLoader uses a batch size of 256 and shuffles the data with seed 42.

The training loop performs five explicit steps: clear the gradients, run the forward pass,
compute the loss, run the backward pass and update the weights. Evaluation uses eval mode and
`torch.no_grad()`, so batch normalization relies on its running statistics and the results
are deterministic. `ReduceLROnPlateau` (factor 0.5, patience 3) reduces the learning rate
when validation PR-AUC stops improving. Early stopping monitors validation PR-AUC with a
patience of 8 and a maximum of 60 epochs. The weights from the best epoch are
then restored. All seeds are 42.

## 5. Training results

The highest validation PR-AUC was 0.3071, at epoch
13. Training stopped after 21 epochs.

| Epoch | Training loss | Validation PR-AUC | Learning rate |
|---|---|---|---|
| 1 | 1.2973 | 0.1953 | 1.00e-03 |
| 2 | 1.1452 | 0.2497 | 1.00e-03 |
| 3 | 1.0891 | 0.2720 | 1.00e-03 |
| 4 | 1.0535 | 0.2889 | 1.00e-03 |
| 5 | 1.0195 | 0.2893 | 1.00e-03 |
| 6 | 0.9984 | 0.3000 | 1.00e-03 |
| 7 | 0.9819 | 0.2946 | 1.00e-03 |
| 8 | 0.9568 | 0.2985 | 1.00e-03 |
| 9 | 0.9368 | 0.3009 | 1.00e-03 |
| 10 | 0.9274 | 0.3000 | 1.00e-03 |
| 11 | 0.9189 | 0.2983 | 1.00e-03 |
| 12 | 0.8999 | 0.2984 | 1.00e-03 |
| 13 | 0.8846 | 0.3071 | 1.00e-03 |
| 14 | 0.8731 | 0.2884 | 1.00e-03 |
| 15 | 0.8618 | 0.2982 | 1.00e-03 |
| 16 | 0.8524 | 0.2923 | 1.00e-03 |
| 17 | 0.8318 | 0.2948 | 1.00e-03 |
| 18 | 0.8123 | 0.2878 | 5.00e-04 |
| 19 | 0.8117 | 0.2852 | 5.00e-04 |
| 20 | 0.7995 | 0.2861 | 5.00e-04 |
| 21 | 0.7961 | 0.2786 | 5.00e-04 |

## 6. Save and reload verification

The best weights are saved to `models/cancel_mlp.pt`
(24.6 KB, far under the 25 MB limit), and then loaded into a new
`CancelMLP` instance. An assertion confirms that the validation logits are the same before
and after loading. The maximum absolute difference is 0.000e+00, within the
tolerance of 1e-6. The state_dict also stores the running statistics of the batch
normalization layers, so the predictions are reproduced exactly.

## 7. Test comparison using the Stage 2 threshold rule

The rule selects the threshold with the lowest cost on predictions for orders that were not
used to fit the model. For logistic regression, the threshold is 0.10, based on out-of-fold
predictions for the training set. For the MLP, it is 0.58, based on the
validation set. The test set did not influence either threshold. The no-skill PR-AUC equals
the positive rate of 0.0656.

| Model | PR-AUC | Precision | Recall | Cost INR/1,000 |
|---|---|---|---|---|
| MLP (Stage 3) | 0.2677 | 0.1955 | 0.5541 | 5756.69 |
| Logistic regression (Stage 2) | 0.3387 | 0.2176 | 0.5987 | 5280.10 |

At these thresholds, the confusion matrix of the MLP contains TP 87, FP 358,
FN 70, TN 1877. For logistic regression, it contains TP 94,
FP 338, FN 63, TN 1897. Positive-class weighting
increases the predicted probabilities of the MLP, so the two models require different
thresholds. At 0.10, the MLP would flag almost every order and the cost would be
INR 12466.56 per 1,000 orders.

## 8. Recommendation

Keep the Stage 2 logistic regression model in production. Under the same threshold rule, the MLP has a higher business cost and lower PR-AUC, precision and recall on the test set. It was trained on only 80% of the training data, and it does not provide coefficients that can be audited directly. Deploying it would also add a PyTorch dependency to the prediction endpoints, with the associated operating cost, without a measured benefit. A neural network should be reconsidered only when substantially more data and richer features are available.

### Discussion

A neural network can learn interactions that a logistic regression model without interaction
terms cannot represent. The comparison therefore examines whether the simpler model misses
useful structure in the data. The results provide no evidence that it does. On the test set,
the MLP misses 7 more cancellations and raises 20 more false alarms,
which increases the cost by INR 476.59 per 1,000 orders.

The training results indicate overfitting. The training loss continues to decrease until the
last epoch, whereas validation PR-AUC does not improve after epoch 13. Early
stopping limits this effect. Validation PR-AUC also fluctuates between epochs, probably because
the validation set contains only 125 cancellations. The best epoch was selected from
these variable results, so its value of 0.3071 is probably optimistic. The test value is
0.2677.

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
