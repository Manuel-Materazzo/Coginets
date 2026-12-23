from collections.abc import Iterator
from typing import Any

import numpy as np
from pandas import DataFrame, Series


def time_block_ids(order: Series, block_size: int, groups: Series | None = None) -> Series:
    """
    Cuts each group (the whole data without groups) into contiguous blocks of block_size rows, following `order`,
    and gives every block its own id. The last block of a group may be shorter.

    Used as a grouping column, it keeps neighbouring rows on the same side of a split. It does not validate on the
    future, and rows on the two sides of a block boundary stay close in time. Grouping columns reach the pipeline,
    and the test set has no block ids: leave the column out of the features in the pipeline.

    :param order: what sorts the rows in time, e.g. a timestamp or a sequence number.
    :param block_size: rows per block.
    :param groups: independent series, e.g. a patient or a store, aligned row by row with `order`.
    :return: one block id per row, with the index of `order`.
    """
    if block_size < 1:
        raise ValueError(f"block_size must be at least 1, got {block_size}")

    frame = DataFrame({'order': order.to_numpy(), 'group': 0 if groups is None else groups.to_numpy()})
    frame = frame.sort_values(['group', 'order'], kind='stable')
    frame['block'] = frame.groupby('group', dropna=False, observed=True).cumcount() // block_size
    ids = frame.groupby(['group', 'block'], dropna=False, observed=True).ngroup().sort_index()
    return Series(ids.to_numpy(), index=order.index, name='time_block')


class ShuffledGroupKFold:
    """
    K-fold that keeps every group on one side of each split, like scikit-learn's GroupKFold, but shuffles: the groups
    are shuffled with the seed, then each goes to the fold with the fewest rows so far. Fold sizes differ by at most
    the size of the largest group.
    """

    def __init__(self, n_splits: int = 5, random_state: int = 0):
        if n_splits < 2:
            raise ValueError(f"n_splits must be at least 2, got {n_splits}")
        self.n_splits = n_splits
        self.random_state = random_state

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        return self.n_splits

    def split(self, X: Any, y: Any = None, groups: Any = None) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """
        Yields the positions of the training and validation rows of each fold.
        :raises ValueError: without groups, or with fewer groups than folds.
        """
        if groups is None:
            raise ValueError("ShuffledGroupKFold needs groups")
        groups = np.asarray(groups)
        unique, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
        if len(unique) < self.n_splits:
            raise ValueError(f"Cannot split {len(unique)} groups into {self.n_splits} folds")

        fold_of_group = np.empty(len(unique), dtype=int)
        sizes = np.zeros(self.n_splits, dtype=int)
        for group in np.random.default_rng(self.random_state).permutation(len(unique)):
            fold = int(np.argmin(sizes))
            fold_of_group[group] = fold
            sizes[fold] += counts[group]

        row_folds = fold_of_group[inverse.ravel()]
        positions = np.arange(len(groups))
        for fold in range(self.n_splits):
            yield positions[row_folds != fold], positions[row_folds == fold]
