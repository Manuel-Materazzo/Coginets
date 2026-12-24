# Testing

Install the dev set first ([Provisioning](provisioning.md)). The full suite takes about 7 minutes, so prefer a narrow scope while working.

```sh
python -m pytest tests/                                   # everything
python -m pytest tests/models/                            # one area
python -m pytest tests/models/test_xgb_regressor.py       # one file
python -m pytest tests/models/test_xgb_regressor.py -k test_fit_and_predict
```

## How the suite is organized

- Tests are `unittest` classes, run with pytest, mirroring the layout of `src/`.
- Shared base classes hold the common checks; concrete files mostly configure them.
- Trainer, optimizer and ensemble matrices are **generated at import time** by discovering the model modules. They build each wrapper with a patience of one round, few permutation repeats and a small round cap for the forests and perceptrons.
- "Behaviour" files hold targeted tests of rules and past bugs.
- Small CSVs in `resources/` and seeded synthetic data keep runs fast; they do not measure model quality.
- Artifacts are redirected to a temporary folder, so tests never touch `target/`.
- One text test is skipped when the NLTK stop-word corpus is not downloaded.

## Adding a model

1. Put the wrapper in `src/models/`, in a module ending in `_regressor` or `_classifier`, with a class ending in `RegressorWrapper` or `ClassifierWrapper`. Trainer and optimizer tests are then generated for it; ensemble tests are generated for regressors.
2. Shared base modules must not define classes with those endings, and the wrapper modules must define no other class: the tests build every class they find there.
3. Add a test file in `tests/models/` based on the shared wrapper base and enable its contract tests.
