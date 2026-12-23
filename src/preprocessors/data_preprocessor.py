import pickle
from abc import ABC, abstractmethod

from pandas import DataFrame

from src.utils.paths import get_target_dir


def load_preprocessor() -> 'DataPreprocessor':
    with open(get_target_dir() / 'preprocessor.pkl', 'rb') as file:
        return pickle.load(file)


class DataPreprocessor(ABC):

    @abstractmethod
    def preprocess_data(self, X: DataFrame):
        """
        Preprocesses the data.
        :return:
        """

    def save_preprocessor(self):
        target_dir = get_target_dir()
        target_dir.mkdir(parents=True, exist_ok=True)

        with open(target_dir / 'preprocessor.pkl', 'wb') as file:
            pickle.dump(self, file)
