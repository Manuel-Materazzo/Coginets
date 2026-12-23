"""
Runs: the out of fold and test predictions of one experiment, saved to disk, so that experiments run on different
days or machines can be compared and blended, and turned into a submission file.

A run folder holds oof.csv (row index, prediction, fold), test.csv (row index, prediction) when there are test rows,
and run.json (score, metric, params, creation time and library versions).
"""
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from pandas import DataFrame, Series

from src.ensembles.combiners import Combiner, cross_fitted_score
from src.enums.objective import Objective
from src.models.fitted_models import FoldAveragedModel
from src.trainers.trainer import Trainer
from src.utils.manifest import current_versions
from src.utils.metrics import Metric, to_metric_output
from src.utils.paths import get_target_dir


@dataclass
class Run:
    """
    One experiment's predictions. For binary classification the predictions are positive class probabilities.
    """
    name: str
    oof: Series
    folds: Series
    test: Series | None
    score: float
    metric: str
    params: dict


@dataclass
class RunSet:
    """
    Several runs on the same rows and folds, one column per run.
    """
    oof: DataFrame
    test: DataFrame | None
    folds: Series
    scores: Series


def _runs_dir(runs_dir: Path | None) -> Path:
    return Path(runs_dir) if runs_dir is not None else get_target_dir() / 'runs'


def save_run(run: Run, runs_dir: Path | None = None) -> Path:
    """
    Writes the run to its own folder, replacing an earlier run of the same name.
    :param runs_dir: get_target_dir() / 'runs' if None.
    :return: the run folder.
    """
    folder = _runs_dir(runs_dir) / run.name
    folder.mkdir(parents=True, exist_ok=True)
    DataFrame({'prediction': run.oof, 'fold': run.folds}).rename_axis('index').to_csv(folder / 'oof.csv')
    if run.test is not None:
        DataFrame({'prediction': run.test}).rename_axis('index').to_csv(folder / 'test.csv')
    elif (folder / 'test.csv').exists():
        (folder / 'test.csv').unlink()
    info = {'name': run.name, 'score': run.score, 'metric': run.metric, 'params': run.params,
            'created_at': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'versions': current_versions()}
    (folder / 'run.json').write_text(json.dumps(info, indent=4, default=repr))
    return folder


def _fold_partition(folds: Series) -> set[frozenset]:
    return {frozenset(rows) for rows in folds.groupby(folds).groups.values()}


def load_runs(names: list[str], runs_dir: Path | None = None) -> RunSet:
    """
    Loads saved runs, aligned on the row order of the first one.
    :raises ValueError: if the runs don't cover the same rows, use different folds, or only some have test rows (or
        on different rows).
    """
    if len(names) == 0:
        raise ValueError("No runs to load")
    folder = _runs_dir(runs_dir)
    oofs, tests, scores = {}, {}, {}
    folds = None
    for name in names:
        oof = pd.read_csv(folder / name / 'oof.csv', index_col=0)
        oof.index.name = None
        if folds is None:
            folds = oof['fold']
        elif set(oof.index) != set(folds.index) or len(oof) != len(folds):
            raise ValueError(f"Run {name} doesn't cover the same rows as run {names[0]}")
        oof = oof.loc[folds.index]
        if _fold_partition(oof['fold']) != _fold_partition(folds):
            raise ValueError(f"Run {name} doesn't use the same folds as run {names[0]}")
        oofs[name] = oof['prediction']
        if (folder / name / 'test.csv').exists():
            test = pd.read_csv(folder / name / 'test.csv', index_col=0)
            test.index.name = None
            tests[name] = test['prediction']
        scores[name] = json.loads((folder / name / 'run.json').read_text())['score']

    test_frame = None
    if tests:
        if len(tests) != len(names):
            raise ValueError(f"Only some runs have test predictions: {', '.join(tests)}")
        first = next(iter(tests.values()))
        if any(not test.index.equals(first.index) for test in tests.values()):
            raise ValueError("The runs' test predictions are not on the same rows")
        test_frame = DataFrame(tests)
    return RunSet(oof=DataFrame(oofs), test=test_frame, folds=folds, scores=Series(scores))


def run_experiment(name: str, trainer: Trainer, X: DataFrame, y: Series, X_test: DataFrame | None = None,
                   params: dict | None = None, strategy: str = 'folds',
                   runs_dir: Path | None = None) -> tuple[FoldAveragedModel, Run]:
    """
    Validates the trainer, builds its final model, predicts the test rows and saves the run.
    :param X_test: raw test rows, or None.
    :param strategy: how the final model is built (see Trainer.final_model).
    :return: the final model and the saved run. Its predictions are regression values or, for binary
        classification, positive class probabilities.
    :raises NotImplementedError: for multiclass targets.
    """
    is_classification = trainer.model_wrapper.get_objective() == Objective.CLASSIFICATION
    if is_classification and len(np.unique(y)) > 2:
        raise NotImplementedError("Runs support regression and binary classification, not multiclass")

    score, _, comparisons = trainer.validate_model(X, y, log_level=0, params=params, output_prediction_comparison=True,
                                                   keep_models=True)
    order = y.index[y.index.isin(comparisons.index)]
    column = 'probabilities' if is_classification else 'predictions'
    oof = comparisons[column].loc[order].astype(float)
    folds = comparisons['fold'].loc[order]

    model = trainer.final_model(X, y, params=params, strategy=strategy)
    test = Series(model.predict_values(X_test), index=X_test.index) if X_test is not None else None

    run = Run(name=name, oof=oof, folds=folds, test=test, score=score, metric=trainer.metric.value,
              params=dict(params or {}))
    save_run(run, runs_dir)
    return model, run


def make_submission(predictions: np.ndarray | Series, ids: Series, target_column: str,
                    path: str | Path = 'submission.csv') -> DataFrame:
    """
    Writes a submission file: the ids and the predictions, in the given row order, without the row index.
    :param ids: named after the id column the competition expects.
    """
    submission = DataFrame({ids.name or 'id': np.asarray(ids), target_column: np.asarray(predictions)})
    submission.to_csv(path, index=False)
    return submission


def blend_runs(run_set: RunSet, y: Series, combiner: Combiner, metric: Metric, objective: Objective,
               classes: np.ndarray | None = None) -> tuple[np.ndarray | None, float]:
    """
    Fits the combiner on the runs' out of fold predictions, and scores the blend by cross-fitting over their folds.
    :param y: the target, at least on the runs' rows.
    :param classes: sorted class labels, np.unique(y) if None (classification only).
    :return: the blended test predictions in the metric's output (values, labels or probabilities), or None if the
        runs have no test rows; and the cross-fitted score.
    """
    target = y.loc[run_set.oof.index]
    if objective == Objective.CLASSIFICATION and classes is None:
        classes = np.unique(target)
    folds = [run_set.oof.index[run_set.folds == fold] for fold in sorted(run_set.folds.unique())]
    score = cross_fitted_score(combiner, run_set.oof, target, folds, metric, objective, classes)
    combiner.fit(run_set.oof, target, metric, objective, classes)
    if run_set.test is None:
        return None, score
    return to_metric_output(combiner.combine(run_set.test), metric, objective, classes), score
