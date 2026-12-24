# Model wrappers

A wrapper hides the differences between model libraries so that trainers, optimizers and ensembles treat every model the same way.

## Supported families

Each has a regression and a classification variant. The scikit-learn models other than histogram gradient boosting are weaker alone than boosting on most tables; they are there to bring different errors to an ensemble.

| Family | Early stopping judged on | Default patience | Notes |
|---|---|---|---|
| XGBoost | The trainer's validation split | 100 rounds | |
| LightGBM | The trainer's validation split | 100 rounds | |
| CatBoost | The trainer's validation split | 100 rounds | |
| Histogram gradient boosting (scikit-learn) | The trainer's validation split | 100 rounds | The validation rows only choose the round count; the model is then fitted on the training rows alone, for that many rounds. Without validation rows it falls back to an internal holdout. Importance is computed by permutation, only when asked. |
| TabNet (neural network, PyTorch) | The trainer's validation split | 20 epochs | Learning rate is nested inside its optimizer settings. The regressor standardizes the target with statistics of the training rows and reports predictions and loss history in the original scale. |
| Random forest and extra trees (scikit-learn) | The trainer's validation split | 100 trees | A round is a tree. Trees grow in stages of 25 (up to `max_rounds`, by default 1000), so the round count is a multiple of 25; the model keeps the trees of the best stage. Importance is the trees' impurity importance. |
| Multi-layer perceptron (scikit-learn) | The trainer's validation split | 20 epochs | Inputs are standardized inside the model. A round is an epoch, up to `max_rounds`, by default 500; the model kept is the one of the best epoch. The learning rate is the initial one. The Bayesian space sets the width and number of hidden layers, the grid the layer sizes directly. Importance is computed by permutation, only when asked. |
| Ridge and logistic regression (scikit-learn) | Nothing to stop | None | Inputs are standardized inside the model. Trained in one go: the round count is 1 after early stopping, and the learning rate is ignored. Importance is the mean absolute coefficient. |
| Nearest neighbours (scikit-learn) | Nothing to stop | None | Inputs are standardized inside the model. Trained in one go, like the linear models. No seed. More neighbours than training rows become as many as the rows. The fitted model keeps its training rows, and so do saved models holding it. Importance is computed by permutation, only when asked. |

## Contract

| Capability | Guarantee |
|---|---|
| Objective | Declares regression or classification. |
| Starting parameters | A sensible baseline; optimizers begin there. |
| Search spaces | A stepwise grid and a probabilistic space. |
| Set early stopping metric | Returns a new parameter set that makes early stopping watch a given metric (`with_eval_metric`). The training loss is unchanged. |
| Train with early stopping | Stops when the watched validation metric stops improving. The round cap is the wrapper's `max_rounds` when given, otherwise max(2000, 200 / learning rate) rounds, using the library's default rate when the parameters set none (XGBoost 0.3, LightGBM and HGB 0.1, CatBoost 0.03): 6667 rounds at the usual final rate of 0.03. TabNet is capped at `max_rounds` or 2000 epochs, forests at `max_rounds` or 1000 trees, the perceptron at `max_rounds` or 500 epochs. |
| Train for N rounds | Trains on everything given, with no holdout. |
| Best round count | Always a count of rounds to train (at least one); after a fixed-length training it is exactly N. |
| Set learning rate | Returns a new parameter set, placed where the library expects it. |
| Predict | A flat array of values or labels. |
| Predict probability | Classification only: the positive-class probability for two classes, a full matrix for more. |
| Loss history | Only after a training that had a validation set. |
| Feature importance | Share of the total over all features, showing the 50 largest. |
| Category columns | Pandas category columns from the pipeline are split on natively by XGBoost, LightGBM, CatBoost (given their names at fit, values as text) and histogram gradient boosting; TabNet refuses them with an error naming them. Scikit-learn searches (the default grid) can't pass them to CatBoost. The other scikit-learn wrappers refuse them too, integer categories included. |

## Early stopping metric

The trainer's metric is watched wherever the library has an equivalent. An evaluation metric set by the user in the parameters wins. Without either, the library's default for the training loss applies.

| Family | Differences from the trainer's metric |
|---|---|
| XGBoost | MSE and R² are watched as RMSE (same stopping round). No QWK or F1: the default is kept. |
| LightGBM | Multiclass AUC is watched as AUC-mu, R² as RMSE. No QWK, F1 or RMSLE: the default is kept. |
| CatBoost | MSE is watched as RMSE and RMSLE as MSLE (same stopping round). Multiclass AUC is watched as AUC-mu, multiclass F1 as macro TotalF1. |
| Histogram gradient boosting | None. A `scoring` of `loss` keeps the training loss; other `scoring` values are rejected. |
| TabNet | Multiclass AUC is watched as log loss. The regressor watches MAE or MSE when asked, otherwise RMSE (its target is standardized, so log-scale metrics can't be watched). No QWK or F1: the default is kept (AUC, or log loss for multiclass). |

Accuracy, QWK and F1 judge predicted labels, so their curves move in steps and early stopping on them is noisier than on a probability-based metric.

The random seed defaults to 0 and a seed in the parameters overrides it, which allows seed averaging. The round count and the early stopping settings are always set by the wrapper. Library multithreading is left on, except where an image build overrides it ([Provisioning](../operations/provisioning.md)).

## Target transform

A regression wrapper can be wrapped in a target transform, by default log(1 + y). Training and validation targets are transformed before they reach the inner model, and predictions are inverted, so the trainer's metric, ensembles, the saved model and the inference API all work on the original scale. The inner model's loss, early stopping (including the metric the trainer asks it to watch), loss history and feature importance work on the transformed scale: with the default, an RMSE there is the RMSLE of the original target. Target-aware pipeline steps still see the original target. The transform is saved with the model, so custom functions must be element-wise and importable where the model is loaded (no lambdas). Nothing is transformed unless the model is wrapped, and classification models are refused. See [ADR 0009](../adr/0009-target-transform-as-a-model-wrapper.md).

## Adding a family

Implement the contract for both objectives and follow the naming convention in [Testing](../operations/testing.md#adding-a-model), which makes the tests pick the new wrapper up automatically. A new library must also be added to the versions recorded in the [manifest](artifacts-and-storage.md).
