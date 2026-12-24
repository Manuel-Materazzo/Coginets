"""
Adversarial validation: how well a classifier tells the training rows from the test rows, which features it uses,
and which training rows look most like the test set.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas import DataFrame, Series

from src.enums.accuracy_metric import AccuracyMetric
from src.models.lgbm_classifier import LGBMClassifierWrapper
from src.models.model_wrapper import ModelWrapper
from src.pipelines.dt_pipeline import DTPipeline
from src.pipelines.generic_dt_pipeline import GenericDTPipeline
from src.trainers.accurate_cross_trainer import AccurateCrossTrainer
from src.utils.logger import log


@dataclass
class AdversarialResult:
    # cross-validated AUC of telling test rows from training rows: 0.5 means they look alike
    auc: float
    # 'feature' (pipeline output names) and 'importance' (percent, averaged over the fold models), largest first
    feature_importance: DataFrame
    # each training row's out of fold probability of being a test row, indexed like X
    test_likeness: Series


def adversarial_validation(X: DataFrame, X_test: DataFrame, pipeline: DTPipeline | None = None,
                           model: ModelWrapper | None = None, n_splits: int = 5, seed: int = 0) -> AdversarialResult:
    """
    Labels the training rows 0 and the test rows 1, and cross-validates a classifier on the columns of X. Drop row
    ids and the target first: ids separate the sets on their own.
    :param pipeline: built on the combined rows if None (GenericDTPipeline, ordinal categories).
    :param model: a classifier wrapper, LightGBM if None.
    :param seed: of the folds.
    :return: the AUC, the features that separate the sets, and how test-like each training row looks. The most
        test-like rows make a validation split that resembles the test set.
    :raises ValueError: if X_test lacks columns of X.
    """
    missing = [column for column in X.columns if column not in X_test.columns]
    if missing:
        raise ValueError(f"The test rows lack columns of the training rows: {', '.join(map(str, missing))}")

    # a fresh index, so that labels shared by the two sets stay distinct rows
    combined = pd.concat([X, X_test[X.columns]], ignore_index=True)
    is_test = Series(np.repeat([0, 1], [len(X), len(X_test)]), name='is_test')
    pipeline = pipeline if pipeline is not None else GenericDTPipeline(combined)
    model = model if model is not None else LGBMClassifierWrapper()

    trainer = AccurateCrossTrainer(pipeline, model, metric=AccuracyMetric.AUC, n_splits=n_splits, seed=seed)
    auc, _, comparison = trainer.validate_model(combined, is_test, log_level=0, output_prediction_comparison=True,
                                                keep_models=True)

    probabilities = comparison['probabilities'].sort_index()
    test_likeness = Series(probabilities.loc[:len(X) - 1].to_numpy(), index=X.index, name='test_likeness')

    importances = []
    for fold in trainer.fold_models:
        features = list(fold.transform(combined.head(1)).columns)
        for fold_model in fold.models:
            importances.append(fold_model.get_feature_importance(features).set_index('feats')['importance'])
    # features outside a fold's top list count as 0 there
    importance = (pd.concat(importances, axis=1).fillna(0).sum(axis=1) / len(importances)).sort_values(ascending=False)
    feature_importance = DataFrame({'feature': importance.index, 'importance': importance.to_numpy()})

    log.result("Adversarial validation AUC", f"{auc:.3f}")
    return AdversarialResult(auc=float(auc), feature_importance=feature_importance, test_likeness=test_likeness)
