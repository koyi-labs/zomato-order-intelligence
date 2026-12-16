# Part B Stage 3: Neural Challenger for Cancellation Risk

## 1. Purpose

Stage 2 chose a default logistic regression for cancellation risk and a
business-cost threshold of 0.10 (false negative INR 120,
false positive INR 15). This stage asks whether a small neural network, an MLP with two hidden layers, can beat it on the same features and
the same threshold rule. It is a challenger, not a replacement: the
Stage 2 pipeline stays the production model unless the evidence here is
clearly better.

## 2. Data and split

Same Part A split and the same leak-free feature design as Stages 1-2
(`src/features.py` `build_features`, median/most-frequent imputation,
StandardScaler on numerics, full one-hot on categoricals, dense
matrix). A stratified 20% validation holdout is carved from the
training set (seed 42): subtrain 7654 rows
(501 cancelled), validation 1914 rows
(125 cancelled). All preprocessing (restaurant frequency
counts, imputers, scaler, one-hot categories) is fit on the subtrain
only, so validation rows are unseen during training and
early stopping. The preprocessed input dimension is 36
(15 numeric + 21
one-hot). The test set is touched once, at the end.

## 3. Architecture

`CancelMLP` subclasses `nn.Module`: Linear(36, 64) ->
BatchNorm1d(64) -> ReLU -> Linear(64, 32) -> BatchNorm1d(32) -> ReLU
-> Linear(32, 1). BatchNorm sits before ReLU on both hidden layers.
The single output unit emits a raw logit with no BatchNorm and no
ReLU after it, because `BCEWithLogitsLoss` applies the sigmoid
internally. Weights use He (Kaiming) initialisation, which scales by
sqrt(2 / fan_in) to keep activation variance stable through ReLU
layers. Biases start at zero.

Trainable parameters by formula: each Linear contributes
in*out + out, each BatchNorm 2*features (scale and shift; running
statistics are buffers, not parameters):
(36*64 + 64) + 2*64 + (64*32 + 32) + 2*32 + (32*1 + 1)
= 4673. The script asserts this equals
`sum(p.numel())` over the model's parameters.

## 4. Training setup

Loss is `BCEWithLogitsLoss` with positive-class weighting
pos_weight = negatives/positives = 14.2774 in the
subtrain, so each cancelled order counts about
14x a completed one. This is the neural equivalent of
Stage 2's class weighting. Optimiser Adam, learning rate
1e-03. DataLoader batch size 256, shuffled with
a seed-42 generator. The training loop is the explicit five steps:
zero gradients, forward pass, loss, backward pass, optimiser step.
Evaluation runs in eval mode under `torch.no_grad()`, so BatchNorm
uses its running statistics and results are deterministic.
`ReduceLROnPlateau` (factor 0.5, patience 3) lowers the learning rate
when validation PR-AUC stalls. Early stopping watches validation
PR-AUC with patience 8 and a cap of 60 epochs. The
best epoch's weights are restored. All seeds are 42.

## 5. Training results

Best epoch 13 with validation PR-AUC
0.3071. Training ran 21 epochs.

| Epoch | Train loss | Val PR-AUC | LR |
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
(24.6 KB, far under the 25 MB limit), reloaded into a
fresh `CancelMLP`, and validation logits before and after are asserted
to match: max absolute difference 0.000e+00, under the
1e-6 tolerance. Because BatchNorm running statistics live in the
state_dict, eval-mode predictions reproduce exactly after reload.

## 7. Test comparison under the Stage 2 threshold rule

The rule picks the cheapest threshold on predictions the model was not
trained on. For logistic regression that is 0.10, from training
out-of-fold predictions. For the MLP it is 0.58, from its
validation set. The test set played no part in either choice. No-skill
PR-AUC (the positive rate) is 0.0656.

| Model | PR-AUC | Precision | Recall | Cost INR/1,000 |
|---|---|---|---|---|
| MLP (Stage 3) | 0.2677 | 0.1955 | 0.5541 | 5756.69 |
| Logistic regression (Stage 2) | 0.3387 | 0.2176 | 0.5987 | 5280.10 |

Confusion counts at the threshold, MLP: TP 87, FP 358,
FN 70, TN 1877. Logistic regression: TP 94,
FP 338, FN 63, TN 1897. The MLP's
positive-class weighting shifts its probabilities upward, so the two
thresholds are not interchangeable: at 0.10 the MLP would flag almost
every order and cost INR 12466.56.

## 8. Recommendation

Keep the Stage 2 logistic regression. The MLP does not beat it on business cost under the same threshold rule. It was trained on only 80% of the training data, its probabilities are shifted by the positive-class weighting, and it offers no coefficients to audit. Serving it would add PyTorch to the prediction endpoints, a running cost with no measured benefit in return. Revisit a neural model only with materially more data and richer features.

### Discussion

A network can learn interactions that logistic regression cannot, so it was a
fair test of whether the linear model was missing something. The result gives no
sign of that. On the test set the MLP misses 7 more cancellations and raises
20 more false flags, which costs INR 476.59 more per 1,000 orders.

The training table shows overfitting. Training loss keeps falling to
the last epoch, while validation PR-AUC stops improving after epoch 13. Early
stopping limits this. Validation PR-AUC also moves up and down between epochs,
probably because the validation set holds only 125 cancellations.
The best epoch was picked from that noisy series, so its 0.3071 is probably
optimistic. The test value is 0.2677.

The network had less training data, shifted probabilities and one random seed. Its
deficit was not divided between these causes, so the result shows that this network
is worse here, not that every network would be.

For the business, the simpler model has the lower cost on this test set and is easier
to explain. The network would add PyTorch to the prediction endpoints without a
measured benefit. The running cost of the two models was not measured.

## 9. Limitations

The MLP trained on 80% of the training data while the Stage 2 pipeline
used all of it, so the challenger starts with a data handicap. A
single validation holdout makes the early-stopping point seed-sensitive.
Cross-validated neural training would be steadier but slower. The
features are the same tabular set the linear model already uses, with no
embeddings, sequences, or text, so there is little extra structure
for a network to exploit. Probabilities from a pos_weight-trained
network are not calibrated. Using them for anything beyond ranking and
the fixed-threshold comparison would need recalibration first.
