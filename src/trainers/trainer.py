import copy
import math
import pickle

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pandas import DataFrame, Series
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import KFold, StratifiedGroupKFold, StratifiedKFold

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.models.fitted_models import FoldAveragedModel, FoldModel
from src.models.model_inference_wrapper import ModelInferenceWrapper
from src.models.model_wrapper import ModelWrapper
from src.pipelines.dt_pipeline import DTPipeline
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from src.utils.data_utils import data_fingerprint
from src.utils.logger import log
from src.utils.split_utils import ShuffledGroupKFold
from src.utils.metrics import Metric, metric_fits_objective, needs_probabilities, score, to_metric_output
from src.utils.paths import get_target_dir


def save_model(model: ModelInferenceWrapper):
    target_dir = get_target_dir()
    target_dir.mkdir(parents=True, exist_ok=True)

    with open(target_dir / 'model.pkl', 'wb') as file:
        pickle.dump(model, file)


def load_model() -> ModelInferenceWrapper:
    with open(get_target_dir() / 'model.pkl', 'rb') as file:
        return pickle.load(file)


class Trainer(ABC):

    def __init__(self, pipeline: DTPipeline, model_wrapper: ModelWrapper, metric: Metric | None = None,
                 grouping_columns: list[str] | str | None = None, n_splits: int = 5, cv: Any = None, seed: int = 0,
                 seeds: list[int] | None = None, n_repeats: int = 1,
                 extra_train: tuple[DataFrame, Series] | None = None):
        """
        :param metric: defaults to MAE for regression and AUC for classification.
        :param grouping_columns: rows sharing the same values in these columns are never split between
            training and validation. The columns are still passed to the pipeline.
        :param n_splits: number of folds. Ignored when cv is given.
        :param cv: splitter to use instead of the default folds: any object with split(X, y, groups), such as
            an sklearn splitter. The groups are those of the grouping columns (None without them), and are only
            honored if the splitter honors them.
        :param seed: seed of the default shuffled splits. Ignored when cv is given.
        :param seeds: model seeds: every fold (and a refit) trains one model per seed and averages them. None trains one
            model with the parameters' own seed.
        :param n_repeats: repeats of the default folds, repeat r shuffled with seed + r. The out of fold predictions are
            averaged per row, the score and round count over all folds of all repeats.
        :param extra_train: rows (X, y) added to the training part of every fold and to a refit, never validated, and
            ignored by grouping and stratification, e.g. an original dataset next to a synthetic competition one.
            Their columns must be those of X.
        :raises ValueError: if n_repeats is below 1, or above 1 with cv.
        """
        objective = model_wrapper.get_objective()
        if metric is None:
            metric = AccuracyMetric.MAE if objective == Objective.REGRESSION else AccuracyMetric.AUC
        if not metric_fits_objective(metric, objective):
            raise ValueError(f"Metric {metric.value} is not compatible with {objective.value} objective")

        self.pipeline: DTPipeline = pipeline
        self.metric: Metric = metric
        self.model_wrapper = model_wrapper
        if isinstance(grouping_columns, str):
            grouping_columns = [grouping_columns]
        self.grouping_columns = grouping_columns or None
        if cv is not None and (isinstance(cv, str) or not callable(getattr(cv, 'split', None))):
            raise TypeError(f"cv must have a split(X, y, groups) method, got {type(cv).__name__}")
        self.cv = cv
        if n_repeats < 1:
            raise ValueError(f"n_repeats must be at least 1, got {n_repeats}")
        if n_repeats > 1 and cv is not None:
            raise ValueError("n_repeats repeats the default folds: it can't be used with cv")
        self.n_repeats = n_repeats
        self.extra_train = extra_train
        self.seed = seed
        if seeds is not None and len(seeds) == 0:
            raise ValueError("seeds must hold at least one seed, or be None")
        self.seeds = list(seeds) if seeds is not None else None
        # one fitted copy of the wrapper per seed, from the last _train_and_score with several seeds
        self._seed_models: list[ModelWrapper] = []
        self.n_splits = n_splits if cv is None else self._count_folds(cv)
        self.evals: list = []
        # fold models of the last validation run with keep_models, and the (data, params) they were kept for
        self.fold_models: list[FoldModel] = []
        self._kept_key: tuple | None = None
        self._kept_rounds: int | None = None
        # mean best round count of the last validation, and the score of each of its folds
        self.last_rounds: int | None = None
        self.last_fold_scores: list[float] = []

    @staticmethod
    def _count_folds(cv: Any) -> int | None:
        """
        Number of folds of a splitter, or None when it can't tell without the data.
        """
        try:
            return cv.get_n_splits()
        except (AttributeError, TypeError, ValueError):
            return None

    def get_pipeline(self) -> DTPipeline:
        """
        Returns the pipeline that gets used for training.
        :return:
        """
        return self.pipeline

    def get_model_name(self) -> str:
        return type(self.model_wrapper).__name__

    def get_groups(self, X: DataFrame) -> np.ndarray | None:
        """
        Builds one group id per row out of the grouping columns (one per distinct combination of values).
        :param X:
        :return: 1-D array of group ids, or None when there are no grouping columns.
        """
        if self.grouping_columns is None:
            return None

        grouped = X.groupby(list(self.grouping_columns), dropna=False, observed=True)
        return grouped.ngroup().to_numpy()

    def get_kfold_type(self, seed: int | None = None) -> Any:
        """
        Gets the splitter used for validation: cv when given, otherwise a kfold chosen by objective and grouping.
        :param seed: shuffling seed of the default kfold, the trainer's seed if None.
        :return:
        """
        if self.cv is not None:
            return self.cv

        seed = self.seed if seed is None else seed
        if self.model_wrapper.get_objective() == Objective.REGRESSION:
            if self.grouping_columns is not None:
                return ShuffledGroupKFold(n_splits=self.n_splits, random_state=seed)
            else:
                return KFold(n_splits=self.n_splits, random_state=seed, shuffle=True)
        elif self.model_wrapper.get_objective() == Objective.CLASSIFICATION:
            if self.grouping_columns is not None:
                return StratifiedGroupKFold(n_splits=self.n_splits, random_state=seed, shuffle=True)
            else:
                return StratifiedKFold(n_splits=self.n_splits, random_state=seed, shuffle=True)
        else:
            raise ValueError(f"Unsupported objective: {self.model_wrapper.get_objective()}")

    def show_feature_importance(self, X: DataFrame):
        """
        Plots the importance of the features of the last trained model, as a percentage of all features.
        After a cross validation, that is the model and pipeline of the last fold.
        :param X:
        """
        # Apply the same transformations as the training process
        processed_X = self.pipeline.transform(X)

        # Get columns and importance list
        features = list(processed_X.columns)
        importance_df = self.model_wrapper.get_feature_importance(features)

        log.table(importance_df)
        # plot it!
        plt.figure(figsize=(12, 8))
        sns.barplot(data=importance_df, x='importance', y='feats')
        plt.xlabel('Importance %')
        plt.ylabel('Feature Type__Name')
        plt.show()

    def show_loss(self):
        """
        Plots the evaluation metric of the model over the iterations, one line per early-stopped training.
        """
        if len(self.evals) == 0:
            raise ValueError("No model has been fitted with an evaluation set")

        plt.figure(figsize=(12, 6))
        plt.xlabel('Iterations')
        plt.title('Loss Over Iterations')

        # add a line to the plot for each training done
        for i, eval_round in enumerate(self.evals):
            validation_name = next(iter(eval_round))
            metric_name, values = next(iter(eval_round[validation_name].items()))
            plt.ylabel(metric_name)
            plt.plot(range(len(values)), values, label='Split-{}'.format(i))

        plt.legend()
        plt.show()

    def train_model(self, train_X: DataFrame, train_y: Series, val_X: DataFrame = None, val_y: Series = None,
                    iterations=1000, params=None) -> tuple[ModelWrapper, DataFrame | None]:
        """
        Trains a Wrapped Model on the provided training data.
        When validation data is provided, the model is trained with early stopping.
        :param params:
        :param train_X:
        :param train_y:
        :param val_X:
        :param val_y:
        :param iterations:
        :return: Tuple of (trained model wrapper, processed validation data or None).
        """
        params = self.model_wrapper.with_eval_metric(params, self.metric)
        processed_train_X = self.pipeline.fit_transform(train_X, train_y)
        processed_val_X = None

        # if we have validation sets, train with early stopping rounds
        if val_y is not None:
            processed_val_X = self.pipeline.transform(val_X)
            self.model_wrapper.train_until_optimal(processed_train_X, processed_val_X, train_y, val_y, params)
            self.evals.append(self.model_wrapper.get_loss())
        # else train with all the data
        else:
            self.model_wrapper.fit(processed_train_X, train_y, iterations, params)

        return self.model_wrapper, processed_val_X

    def _train_and_score(self, train_X: DataFrame, val_X: DataFrame, train_y: Series, val_y: Series,
                         iterations: int | None = None, params: dict | None = None,
                         output_prediction_comparison: bool = False) -> tuple[int, float, DataFrame | None]:
        """
        Trains on one train/validation split and scores it. Without iterations, early stopping is used.
        With several seeds, one model is trained per seed: the fold is scored on their average (probabilities averaged
        before becoming labels), and its round count is their mean.
        :return: Tuple of (rounds to train, accuracy, prediction comparison or None).
            For binary classification the comparison also has a 'probabilities' column (positive class),
            whatever the metric.
        """
        is_classification = self.model_wrapper.get_objective() == Objective.CLASSIFICATION
        if self.seeds is None:
            processed_val_X = self._train_one(train_X, val_X, train_y, val_y, iterations, params)
            predictions = self.get_predictions(processed_val_X)
            probabilities = None
            if output_prediction_comparison and is_classification:
                probabilities = predictions if needs_probabilities(self.metric) \
                    else self.model_wrapper.predict_proba(processed_val_X)
            best_iteration = self.model_wrapper.get_best_iteration()
        else:
            outputs, rounds, models = [], [], []
            for seed in self.seeds:
                seeded = self.model_wrapper.with_seed(params, seed)
                processed_val_X = self._train_one(train_X, val_X, train_y, val_y, iterations, seeded)
                outputs.append(np.asarray(self.model_wrapper.predict_proba(processed_val_X)) if is_classification
                               else np.asarray(self.model_wrapper.predict(processed_val_X)))
                rounds.append(self.model_wrapper.get_best_iteration())
                if len(self.seeds) > 1:
                    models.append(copy.deepcopy(self.model_wrapper))
            self._seed_models = models
            mean = np.mean(outputs, axis=0)
            probabilities = mean if is_classification else None
            predictions = to_metric_output(mean, self.metric, self.model_wrapper.get_objective(),
                                           np.unique(train_y) if is_classification else None)
            best_iteration = int(np.mean(rounds))

        accuracy = self.calculate_accuracy(predictions, val_y)

        prediction_comparison = None
        if output_prediction_comparison:
            prediction_comparison = pd.DataFrame({'real_values': val_y, 'predictions': list(predictions)})
            if probabilities is not None and np.ndim(probabilities) == 1:
                prediction_comparison['probabilities'] = probabilities

        return best_iteration, accuracy, prediction_comparison

    def _with_extra_rows(self, X: DataFrame, y: Series) -> tuple[DataFrame, Series]:
        """
        Appends the extra training rows, with the columns of X in its order.
        :raises ValueError: if the extra rows' columns are not those of X.
        """
        if self.extra_train is None:
            return X, y
        extra_X, extra_y = self.extra_train
        if set(extra_X.columns) != set(X.columns) or len(extra_X.columns) != len(X.columns):
            missing, unknown = set(X.columns) - set(extra_X.columns), set(extra_X.columns) - set(X.columns)
            raise ValueError(f"The extra training rows must have the columns of X: missing {sorted(map(str, missing))}, "
                             f"unknown {sorted(map(str, unknown))}")
        return pd.concat([X, extra_X[X.columns]]), pd.concat([y, extra_y.rename(y.name)])

    def _train_one(self, train_X: DataFrame, val_X: DataFrame, train_y: Series, val_y: Series,
                   iterations: int | None, params: dict | None) -> DataFrame:
        """
        Trains one model, with early stopping without iterations.
        :return: the transformed validation rows.
        """
        train_X, train_y = self._with_extra_rows(train_X, train_y)
        if iterations is None:
            _, processed_val_X = self.train_model(train_X, train_y, val_X, val_y, params=params)
            return processed_val_X
        self.train_model(train_X, train_y, iterations=iterations, params=params)
        return self.pipeline.transform(val_X)

    @abstractmethod
    def validate_model(self, X: DataFrame, y: Series, log_level=1, iterations=None, params=None,
                       output_prediction_comparison=False,
                       on_fold: Callable[[int, float], None] | None = None,
                       keep_models: bool = False) -> tuple[float, int, DataFrame]:
        """
        Validates the model.
        :param X:
        :param y:
        :param log_level:
        :param iterations:
        :param params:
        :param output_prediction_comparison:
        :param on_fold: called after each validation fold with its index and the mean score so far. It may raise to
            stop the validation, e.g. to prune a tuning trial.
        :param keep_models: keep a copy of every fold's fitted pipeline and model in fold_models, for final_model.
        :return:
        """

    def final_model(self, X: DataFrame, y: Series, params: dict | None = None, strategy: str = 'folds',
                    scale_rounds: bool = True) -> FoldAveragedModel:
        """
        Builds the final model, which predicts from raw rows.
        :param strategy: 'folds' averages the fold models of a validation (the kept ones when the last validation with
            keep_models used the same data and params, otherwise a new validation). 'refit' trains one model on all
            rows for the validated mean round count.
        :param scale_rounds: for 'refit' after K-fold cross-validation, multiply the round count by K/(K-1), as the
            refit sees that many more rows than each fold did.
        :raises ValueError: for an unknown strategy.
        """
        if strategy not in ('folds', 'refit'):
            raise ValueError(f"Unknown strategy {strategy!r}: use 'folds' or 'refit'")
        if self._kept_key != self._validation_key(X, y, params):
            self.validate_model(X, y, log_level=0, params=params, keep_models=True)

        if strategy == 'folds':
            folds = list(self.fold_models)
        else:
            rounds = self._kept_rounds
            if scale_rounds:
                rounds = math.ceil(rounds * self._refit_round_scale())
            models = []
            for seed in self.seeds or [None]:
                seeded = params if seed is None else self.model_wrapper.with_seed(params, seed)
                model, _ = self.train_model(*self._with_extra_rows(X, y), iterations=max(1, rounds), params=seeded)
                models.append(copy.deepcopy(model))
            folds = [FoldModel(copy.deepcopy(self.pipeline), models, list(X.columns),
                               self.model_wrapper.get_objective())]
        return FoldAveragedModel(folds, self.model_wrapper.get_objective(), self.metric, self._classes(y))

    def _refit_round_scale(self) -> float:
        """
        How many times more rounds a refit on all rows gets than the validated mean.
        """
        return 1.0

    @staticmethod
    def _validation_key(X: DataFrame, y: Series, params: dict | None) -> tuple:
        return data_fingerprint(X, y), dict(params or {})

    def _classes(self, y: Series) -> np.ndarray | None:
        return np.unique(y) if self.model_wrapper.get_objective() == Objective.CLASSIFICATION else None

    def _fold_model(self, columns: Any, fitted_pipeline: DTPipeline | None = None) -> FoldModel:
        """
        A copy of the fitted pipeline (the trainer's own unless given) and of the fitted model, as a fold model.
        """
        pipeline = fitted_pipeline if fitted_pipeline is not None else copy.deepcopy(self.pipeline)
        # the per-seed copies belong to this fold only: the next fold replaces the list
        models = list(self._seed_models) if self._seed_models else [copy.deepcopy(self.model_wrapper)]
        return FoldModel(pipeline, models, list(columns), self.model_wrapper.get_objective())

    def _record_validation(self, X: DataFrame, y: Series, params: dict | None, rounds: int,
                           fold_models: list[FoldModel] | None) -> None:
        """
        Remembers the round count of a validation, and its fold models when they were kept.
        """
        self.last_rounds = rounds
        if fold_models is not None:
            self.fold_models = fold_models
            self._kept_rounds = rounds
            self._kept_key = self._validation_key(X, y, params)

    def _aggregate_cv_results(self, cv_scores: list, best_rounds: list, oof_comparisons_dataframes: list,
                              log_level: int) -> tuple[float, int, DataFrame]:
        """
        Aggregates cross-validation results: computes mean accuracy, optimal boosting rounds,
        and logs results.
        :param cv_scores: list of accuracy scores from each fold.
        :param best_rounds: list of best iteration counts from each fold.
        :param oof_comparisons_dataframes: list of DataFrames with prediction comparisons per fold.
        :param log_level: verbosity level (0=silent, 1=summary, 2=detailed).
        :return: Tuple of (mean_accuracy, optimal_boost_rounds, oof_prediction_comparisons).
        """
        # compute comparisons across all folds
        if len(oof_comparisons_dataframes) > 0:
            oof_prediction_comparisons = pd.concat(oof_comparisons_dataframes)
            if self.n_repeats > 1:
                oof_prediction_comparisons = self._average_repeats(oof_prediction_comparisons)
        else:
            oof_prediction_comparisons = None
        self.last_fold_scores = [float(value) for value in cv_scores]

        # Calculate the mean accuracy from cross-validation
        mean_accuracy = np.mean(cv_scores)
        # Calculate optimal boosting rounds
        optimal_boost_rounds = int(np.mean(best_rounds))

        if log_level > 0:
            log.result("Cross-Validation {}".format(self.metric.value), mean_accuracy)
            if log_level > 1:
                log.detail(str(cv_scores))
            log.result("Optimal iterations", optimal_boost_rounds)
            if log_level > 1:
                log.detail(str(best_rounds))

        return mean_accuracy, optimal_boost_rounds, oof_prediction_comparisons

    def _average_repeats(self, comparisons: DataFrame) -> DataFrame:
        """
        Averages the out of fold predictions of the repeats, one row per validated row, in first-validated order:
        values and probabilities are averaged, labels recomputed from the averaged probabilities (multiclass labels
        without probabilities take the most frequent one), and the fold is the first repeat's.
        """
        grouped = comparisons.groupby(level=0, sort=False)
        averaged = DataFrame({'real_values': grouped['real_values'].first()})
        objective = self.model_wrapper.get_objective()
        if 'probabilities' in comparisons:
            averaged['probabilities'] = grouped['probabilities'].mean()
            classes = np.unique(comparisons['real_values'])
            averaged['predictions'] = list(to_metric_output(averaged['probabilities'].to_numpy(), self.metric,
                                                            objective, classes))
        elif objective == Objective.REGRESSION:
            averaged['predictions'] = grouped['predictions'].mean()
        elif np.ndim(comparisons['predictions'].iloc[0]) > 0:
            averaged['predictions'] = grouped['predictions'].agg(lambda rows: np.mean(np.stack(rows), axis=0))
        else:
            averaged['predictions'] = grouped['predictions'].agg(lambda rows: rows.mode().iloc[0])
        averaged['fold'] = grouped['fold'].first()
        return averaged[[column for column in comparisons.columns if column in averaged]]

    @staticmethod
    def show_confusion_matrix(real_values: Series, predictions):
        cm = confusion_matrix(real_values, predictions)
        sns.heatmap(cm, annot=True, fmt='', cmap='Blues')
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Real Data')
        plt.show()

    def get_predictions(self, X: DataFrame) -> Series:
        if needs_probabilities(self.metric):
            return self.model_wrapper.predict_proba(X)
        else:
            return self.model_wrapper.predict(X)

    def calculate_accuracy(self, predictions: Series, real_values: Series) -> float:
        """
        Calculates the accuracy of the provided predictions, using the metric specified when creating the trainer.
        :param predictions:
        :param real_values:
        :return:
        """
        return score(self.metric, real_values, predictions)
