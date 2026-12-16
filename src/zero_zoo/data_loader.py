"""Data loading utilities bridging `zero-grain`."""

from __future__ import annotations

import zero_grain
import zero_jax.numpy as jnp

from ._algebra import (
    raise_on_zoo_err,
    validate_batch_size,
    validate_random_seed,
)
from ._types import BatchDict, JaxArray, as_jax, ensure_eager_mode, scalar_float
from .data_gen import generate_random_tensor


class SyntheticSequenceDataSource(zero_grain.RandomAccessDataSource[BatchDict]):
    """Deterministic in-memory data source backed by `zero_grain`.

    Attributes:
        dataset_size: Total number of items in the dataset.
        seq_len: Sequence length for each generated input vector.
        seed: Base random seed for deterministic sample generation.
    """

    def __init__(self, dataset_size: int, seq_len: int = 10, seed: int = 42) -> None:
        """Initialize the synthetic sequence data source.

        Args:
            dataset_size: Total number of records in the dataset.
            seq_len: Length of each sequence record.
            seed: Random seed for deterministic generation.
        """
        self.dataset_size: int = dataset_size
        self.seq_len: int = seq_len
        self.seed: int = int(validate_random_seed(seed))

    def __len__(self) -> int:
        """Return the number of records in the data source.

        Returns:
            Total record count.
        """
        return self.dataset_size

    def __getitem__(self, record_key: int) -> BatchDict:
        """Retrieve a deterministic record at `record_key`.

        Args:
            record_key: Integer index of the record to fetch.

        Returns:
            Dictionary with `"inputs"` and `"targets"` `JaxArray` entries.
        """
        ensure_eager_mode()
        inputs: JaxArray = generate_random_tensor(
            (self.seq_len,),
            seed=self.seed + record_key,
        )
        targets: JaxArray = as_jax(jnp.asarray(record_key % 2))
        return {"inputs": inputs, "targets": targets}


def mock_zero_grain_loader(
    dataset_size: int,
    batch_size: int,
    variable_seq_len: bool = False,
    seed: int = 42,
) -> list[BatchDict]:
    """Load deterministic batches of synthetic data through `zero-grain`.

    Args:
        dataset_size: Total number of items in the dataset.
        batch_size: Number of items per batch.
        variable_seq_len: Whether to vary sequence lengths across batches.
        seed: Random seed for deterministic sequence length and value generation.

    Returns:
        List of batch dictionaries containing `"inputs"` and `"targets"` arrays.
    """
    ensure_eager_mode()
    checked_batch_size = int(raise_on_zoo_err(validate_batch_size(batch_size)))
    checked_seed = int(validate_random_seed(seed))

    if checked_batch_size == 0 or dataset_size <= 0:
        return []

    base_source = SyntheticSequenceDataSource(
        dataset_size=dataset_size,
        seq_len=10,
        seed=checked_seed,
    )
    base_dataset = zero_grain.MapDataset.source(base_source)
    total_records = len(base_dataset)

    batches: list[BatchDict] = []
    for batch_idx, start_idx in enumerate(range(0, total_records, checked_batch_size)):
        current_batch_size = min(checked_batch_size, total_records - start_idx)
        seq_len = 5 + ((checked_seed + batch_idx * 3) % 10) if variable_seq_len else 10
        batch_source = (
            SyntheticSequenceDataSource(
                dataset_size=dataset_size,
                seq_len=seq_len,
                seed=checked_seed,
            )
            if variable_seq_len
            else base_source
        )
        batch_dataset = zero_grain.MapDataset.source(batch_source)

        input_rows: list[list[float]] = []
        target_vals: list[int] = []
        for idx in range(start_idx, start_idx + current_batch_size):
            _ = batch_dataset[idx]
            record = batch_source[idx]
            row_vals = [scalar_float(record["inputs"][pos]) for pos in range(seq_len)]
            input_rows.append(row_vals)
            target_vals.append(int(scalar_float(record["targets"])))

        batch_inputs: JaxArray = as_jax(jnp.asarray(input_rows))
        batch_targets: JaxArray = as_jax(jnp.asarray(target_vals))
        batches.append({"inputs": batch_inputs, "targets": batch_targets})

    return batches
