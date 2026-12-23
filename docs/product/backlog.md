# Open backlog and decisions

State as of 2026-12-23. Nothing here is implemented. The repository holds no committed roadmap, so no item is scheduled: these are gaps found by reading the code and ideas left open by the audits (`audit.md` in the repository root, and the earlier `audit-1a11b7f.md`).

## Known gaps in current behaviour

| Item | Impact |
|---|---|
| A saved ensemble contains the training data: its members keep their trainers, which hold the data and folds (confirmed by pickling one). | The model artifact is large and leaks the dataset to anyone who has it, including through a published image. A single saved model is not affected by this. |
| The API can only return numbers. | A classifier trained on text labels cannot be served. A single classifier returns labels, not probabilities, even when it was tuned on AUC. |
| The Optuna parameter-importance helper builds its chart and discards it. | Nothing is displayed. |
| Ensemble members tuned by an optimizer are tuned on the same folds that produce their out-of-fold predictions; there is no nested cross-validation. | The cross-fitted ensemble score is optimistic for tuned members. |
| Ensembles need every row validated exactly once. | A time-series split, which never validates the earliest rows, cannot be used in an ensemble. |
| With the pinned scikit-learn version, shuffled stratified group K-fold weakens stratification; group K-fold (grouped regression) doesn't shuffle. | Grouped classification folds can have quite different class shares; the trainer seed doesn't change grouped regression folds. |
| No log-scale metric (such as RMSLE) among the trainer metrics. | A target transform trains on the log scale, but trainers and optimizers can only score on the original scale, so a log-scale competition metric can't be reported directly. |
| The default grid optimizer keeps the round count fixed within a step, and the default training script uses it. | Its capacity steps (such as tree depth) stay biased; the custom grid stops early for every combination. |
| Early-stopping patience is a fixed round count (100 by default), whatever the learning rate. | At very low learning rates even 100 rounds may cover little progress; the round cap does scale with the rate. |
| Classification decisions are implicit: labels come from a 0.5 threshold, the positive class is the second sorted label, labels are not encoded (XGBoost needs 0 to K-1), and QWK is computed on argmax classes. | Imbalanced or ordinal targets get choices nobody made; non-numeric labels fail with XGBoost. |
| The logger prints box-drawing characters. | On Windows with redirected output (cp1252) a warning raises `UnicodeEncodeError` unless `PYTHONIOENCODING=utf-8` is set. |
| LightGBM regularization is searched on a log scale for regression and a linear scale for classification. | Possibly unintended difference in tuning behaviour. |
| The API has no authentication, rate limit or request body size limit. | It must sit behind a proxy if exposed. |
| The root README advertises a SonarQube quality gate and a hosted live preview. | Neither is configured in this repository, so their state could not be verified. |

## Undecided ideas

| Idea | Question to settle |
|---|---|
| Native model formats instead of pickles | Worth the per-library handling to remove code execution on load? |
| One artifact bundle with a single save and load | Replace the separate files and manifest? |
| Proper package name and project file instead of the `src` import root | Breaks existing forks and previously saved artifacts. |
| Native categorical support in the models | Replaces ordinal encoding for the libraries that can do better. |
| Multiclass ensembles | Needed for multiclass and ordinal (QWK) competitions. |
| Ensemble members with their own pipelines | Would let predictions start from raw rows and mix model styles. |
| Tuning returns a result object (parameters, rounds, score, history) | Clearer than a bare parameter set; changes the optimizer contract. |
| Plot helpers return figures instead of showing them | Better for notebooks and tests. |
| Scale the final round count up when refitting on all data | A common heuristic; currently the plain fold average is used. |

## Adding to this page

When an item is implemented, remove it here, update the architecture doc and, if a real choice was made, add an [ADR](../adr/0000-template.md).
