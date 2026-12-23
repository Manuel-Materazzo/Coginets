from enum import Enum


class AccuracyMetric(Enum):
    # Regression
    MAE = "MAE"
    MSE = "MSE"
    RMSE = "RMSE"
    RMSLE = "RMSLE"
    MAPE = "MAPE"
    R2 = "R2"
    # Classification
    AUC = "AUC"
    Accuracy = "accuracy"
    QWK = "QWK"
    LogLoss = "log_loss"
    F1 = "F1"
