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
