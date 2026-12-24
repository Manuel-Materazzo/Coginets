"""
Final models that predict from raw rows: each fold model keeps the pipeline fitted on its own training rows, so the
transformation always matches what its models were trained on.
"""
import hashlib
import pickle

import numpy as np
from pandas import DataFrame

from src.ensembles.combiners import Combiner
from src.enums.objective import Objective
from src.models.model_inference_wrapper import ModelInferenceWrapper
from src.models.model_wrapper import ModelWrapper
from src.pipelines.dt_pipeline import DTPipeline
from src.utils.metrics import Metric, to_metric_output


class FoldModel(ModelInferenceWrapper):
    """
    One fitted pipeline and the models trained behind it (several when seeds are averaged).
    predict returns regression values, or class probabilities (positive class for binary targets).
    """

    takes_raw_rows = True

    def __init__(self, pipeline: DTPipeline, models: list[ModelWrapper], input_columns: list[str],
                 objective: Objective):
        """
        :param pipeline: fitted on the training rows of the models.
        :param models: fitted wrappers, averaged.
        :param input_columns: the raw columns the pipeline was fitted on.
        """
        self.pipeline = pipeline
        self.models = models
        self.input_columns = list(input_columns)
        self.objective = objective

    def transform(self, X: DataFrame) -> DataFrame:
        """
        Transforms raw rows with the fitted pipeline.
        :raises ValueError: if columns the pipeline was fitted on are missing, e.g. because X was already transformed.
        """
        missing = [column for column in self.input_columns if column not in X.columns]
        if missing:
            shown = ', '.join(map(str, missing[:5])) + (', ...' if len(missing) > 5 else '')
            raise ValueError(f"This model takes raw rows, as given to the trainer, but {len(missing)} of their columns "
                             f"are missing ({shown}). Don't transform the rows with the pipeline before predicting.")
        return self.pipeline.transform(X)

    def output(self, processed: DataFrame) -> np.ndarray:
        """
        Averages the models' outputs on already transformed rows: values for regression, probabilities for
        classification.
        """
        if self.objective == Objective.CLASSIFICATION:
            return np.mean([np.asarray(model.predict_proba(processed)) for model in self.models], axis=0)
        return np.mean([np.asarray(model.predict(processed)) for model in self.models], axis=0)

    def predict_values(self, X: DataFrame) -> np.ndarray:
        return self.output(self.transform(X))

    def predict(self, X: DataFrame) -> np.ndarray:
        return self.predict_values(X)


class FoldAveragedModel(ModelInferenceWrapper):
    """
    Averages fold models on raw rows: values for regression, probabilities for classification. predict follows the
    metric, as validation does: probabilities for metrics that judge them, otherwise labels (binary threshold 0.5,
    multiclass most probable class). A full refit is a FoldAveragedModel with one fold.
    """

    takes_raw_rows = True

    def __init__(self, folds: list[FoldModel], objective: Objective, metric: Metric, classes: np.ndarray | None):
        """
        :param classes: sorted class labels of the training target (classification only).
        """
        if len(folds) == 0:
            raise ValueError("A fold averaged model needs at least one fold model")
        self.folds = folds
        self.objective = objective
        self.metric = metric
        self.classes = classes

    def predict_values(self, X: DataFrame) -> np.ndarray:
        """
        Regression values, or class probabilities (positive class for binary targets), averaged over the folds.
        """
        return np.mean([fold.predict_values(X) for fold in self.folds], axis=0)

    def predict(self, X: DataFrame) -> np.ndarray:
        return to_metric_output(self.predict_values(X), self.metric, self.objective, self.classes)

    def predict_proba(self, X: DataFrame) -> np.ndarray:
        if self.objective != Objective.CLASSIFICATION:
            raise NotImplementedError("predict_proba is only available for classification")
        return self.predict_values(X)


class EnsembleModel(ModelInferenceWrapper):
    """
    The members' final models and a fitted combiner, for inference only: it holds no trainers and no training rows
    (nearest-neighbour members excepted: they keep their fold's rows).
    Members may have pipelines of their own. Fold pipelines that pickle to the same bytes (fitted on the same rows the
    same way) transform each request once.
    """

    takes_raw_rows = True

    def __init__(self, members: list[FoldAveragedModel], names: list[str], combiner: Combiner, metric: Metric,
                 objective: Objective, classes: np.ndarray | None):
        """
        :param names: one per member: the prediction columns the combiner was fitted on.
        :param combiner: fitted.
        :param classes: sorted class labels of the training target (classification only).
        """
        if len(members) != len(names):
            raise ValueError("An ensemble model needs one name per member")
        self.members = members
        self.names = list(names)
        self.combiner = combiner
        self.metric = metric
        self.objective = objective
        self.classes = classes
        self._digests = [[hashlib.sha256(pickle.dumps(fold.pipeline)).hexdigest() for fold in member.folds]
                         for member in members]

    def predict_values(self, X: DataFrame) -> np.ndarray:
        """
        The combined regression values, or positive class probabilities.
        """
        transformed: dict[str, DataFrame] = {}
        columns = {}
        for name, member, digests in zip(self.names, self.members, self._digests):
            outputs = []
            for fold, digest in zip(member.folds, digests):
                if digest not in transformed:
                    transformed[digest] = fold.transform(X)
                outputs.append(fold.output(transformed[digest]))
            columns[name] = np.mean(outputs, axis=0)
        return self.combiner.combine(DataFrame(columns, index=X.index))

    def predict(self, X: DataFrame) -> np.ndarray:
        """
        :return: values for regression; for binary classification labels, or probabilities if the metric judges
            probabilities (AUC, log loss).
        """
        return to_metric_output(self.predict_values(X), self.metric, self.objective, self.classes)

    def predict_proba(self, X: DataFrame) -> np.ndarray:
        """
        The positive class probability (binary classification only).
        """
        if self.objective != Objective.CLASSIFICATION:
            raise NotImplementedError("predict_proba is only available for classification")
        return self.predict_values(X)
