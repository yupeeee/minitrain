"""Build data loaders with distributed sampling for training."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Protocol

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torch.utils.data.distributed import DistributedSampler

from .._types import DataInput, LoaderGroup, OptionMapping, Transform
from ..runtime import is_distributed
from .transforms import TransformedDataset, make_transform

if TYPE_CHECKING:
    from ..tasks.base import TrainingTask


def make_loader(
    dataset: Dataset[Any],
    batch_size: int,
    *,
    training: bool = False,
    workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = False,
) -> DataLoader[Any]:
    sampler = (
        DistributedSampler(dataset, drop_last=drop_last)
        if training and is_distributed()
        else None
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=training and sampler is None,
        sampler=sampler,
        num_workers=workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )


def split_training_dataset(
    dataset: Dataset[Any], fraction: float, seed: int, *, stratified: bool = False
) -> tuple[Subset[Any], Subset[Any]]:
    if not 0 < fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    count = int(len(dataset) * fraction)
    if not 0 < count < len(dataset):
        raise ValueError("Both training and validation splits must contain examples")
    if stratified:
        return stratified_split(dataset, count, seed)
    return random_split(
        dataset,
        [len(dataset) - count, count],
        generator=torch.Generator().manual_seed(seed),
    )


def prepare_loader(
    dataset: DataInput,
    batch_size: int,
    *,
    training: bool = False,
    workers: int = 0,
    transform: Transform | None = None,
    drop_last: bool = False,
) -> DataLoader[Any]:
    if isinstance(dataset, DataLoader):
        return dataset
    if transform is not None:
        dataset = TransformedDataset(dataset, transform)
    return make_loader(
        dataset, batch_size, training=training, workers=workers, drop_last=drop_last
    )


def prepare_pair(
    dataset: DataInput,
    batch_size: int,
    *,
    validation: DataInput | None = None,
    validation_fraction: float | None = None,
    split_seed: int = 0,
    stratified: bool = False,
    class_retention: OptionMapping | None = None,
    drop_last: bool = False,
    eval_batch_size: int | None = None,
    train_workers: int = 0,
    eval_workers: int = 0,
    train_transform: Transform | None = None,
    eval_transform: Transform | None = None,
) -> tuple[DataLoader[Any], DataLoader[Any] | None]:
    if validation is None and validation_fraction is not None:
        if isinstance(dataset, DataLoader):
            raise ValueError(
                "Pass a validation dataset or loader when training from a prepared loader"
            )
        dataset, validation = split_training_dataset(
            dataset, validation_fraction, split_seed, stratified=stratified
        )
    if class_retention is not None:
        if isinstance(dataset, DataLoader):
            raise ValueError("class_retention requires a dataset")
        dataset = retain_class(dataset, **class_retention)
    train_loader = prepare_loader(
        dataset,
        batch_size,
        training=True,
        workers=train_workers,
        transform=train_transform,
        drop_last=drop_last,
    )
    validation_loader = None
    if validation is not None:
        validation_loader = prepare_loader(
            validation,
            batch_size if eval_batch_size is None else eval_batch_size,
            workers=eval_workers,
            transform=eval_transform,
        )
    return train_loader, validation_loader


def images_from_batch(batch: Tensor | Sequence[Any]) -> Tensor:
    return batch[0] if isinstance(batch, (tuple, list)) else batch


def prepare_loaders(
    dataset: DataInput,
    *,
    evaluation: Mapping[str, DataInput],
    batch_size: int,
    loader: OptionMapping | None,
    task: TrainingTask,
    distributed: bool,
) -> LoaderGroup:
    """Build training, validation, and named evaluation loaders.

    This is the standard builder for tasks and can be reused by extensions.
    The return value is (train loader, optional validation loader, named
    evaluation loaders). Pass evaluation datasets without rank sharding.

    Parameters
    ----------
    dataset : DataInput
        Dataset or prebuilt DataLoader.
    evaluation : Mapping[str, DataInput]
        Named evaluation datasets or loader inputs.
    batch_size : int
        Batch size per process.
    loader : OptionMapping | None
        DataLoader, splitting, and transform settings.
    task : TrainingTask
        Task name or instance, as indicated by the signature.
    distributed : bool
        Whether distributed execution is enabled.

    Returns
    -------
    LoaderGroup
        Training loader, optional validation loader, and named
        evaluation loaders.
    """
    options = dict(loader or {})
    roles = dict(evaluation or {})
    validation = roles.pop("validation", None)
    if isinstance(dataset, DataLoader) and (
        options.get("class_retention") is not None or options.get("drop_last")
    ):
        raise ValueError(
            "Class retention and drop_last require recipe-controlled loaders"
        )
    for name in ("train_transform", "eval_transform"):
        if name in options:
            options[name] = make_transform(
                options[name], training=name == "train_transform"
            )
    if (
        validation is None
        and task.requires_validation
        and options.get("validation_fraction") is None
    ):
        raise ValueError(
            "Provide evaluation.validation or trainer.loader.validation_fraction"
        )
    train, validation = prepare_pair(
        dataset, batch_size, validation=validation, **options
    )

    def evaluation_loader(data: DataInput) -> DataLoader[Any]:
        return prepare_loader(
            data,
            options.get("eval_batch_size") or batch_size,
            workers=options.get("eval_workers", 0),
            transform=options.get("eval_transform"),
        )

    return (
        train,
        validation,
        {name: evaluation_loader(data) for name, data in roles.items()},
    )


def check_samplers(
    train: DataLoader[Any],
    evaluation: Mapping[str, DataLoader[Any] | None],
    *,
    distributed: bool,
) -> None:
    if not isinstance(train, DataLoader):
        raise ValueError("The training loader builder must return a DataLoader")
    sampler = train.sampler
    if (
        distributed
        and not isinstance(sampler, DistributedSampler)
        and not callable(getattr(sampler, "set_epoch", None))
    ):
        raise ValueError("DDP requires a distributed training sampler")
    for name, loader in evaluation.items():
        if loader is None and name == "validation":
            continue
        if not isinstance(loader, DataLoader):
            raise ValueError(f"evaluation.{name} must produce a DataLoader")
        if isinstance(loader.sampler, DistributedSampler):
            raise ValueError(f"evaluation.{name} must use an unsharded loader")


def _labels(dataset: Dataset[Any]) -> Tensor:
    if isinstance(dataset, Subset):
        return _labels(dataset.dataset)[list(dataset.indices)]
    labels = getattr(dataset, "targets", None)
    if labels is None:
        labels = getattr(dataset, "labels", None)
    if labels is None:
        raise ValueError("Class-based splits require dataset.targets or dataset.labels")
    labels = torch.as_tensor(labels, device="cpu")
    if labels.shape != (len(dataset),):
        raise ValueError("Expected one label per dataset example")
    return labels


def stratified_split(
    dataset: Dataset[Any], count: int, seed: int
) -> tuple[Subset[Any], Subset[Any]]:
    labels = _labels(dataset)
    generator = torch.Generator().manual_seed(seed)
    groups = [torch.where(labels == label)[0] for label in labels.unique()]
    # Allocate remaining slots by largest remainder to keep the total exact.
    shares = [divmod(len(group) * count, len(dataset)) for group in groups]
    counts = [whole for whole, _ in shares]
    order = sorted(range(len(groups)), key=lambda index: -shares[index][1])
    for index in order[: count - sum(counts)]:
        counts[index] += 1
    train, validation = [], []
    for group, size in zip(groups, counts):
        indices = group[torch.randperm(len(group), generator=generator)].tolist()
        validation.extend(indices[:size])
        train.extend(indices[size:])
    return Subset(dataset, sorted(train)), Subset(dataset, sorted(validation))


def retain_class(
    dataset: Dataset[Any], *, label: int, fraction: float, seed: int = 0
) -> Subset[Any]:
    if not 0 <= fraction <= 1:
        raise ValueError("class_retention.fraction must be between zero and one")
    labels = _labels(dataset)
    matching = torch.where(labels == label)[0]
    if not len(matching):
        raise ValueError(f"Class {label!r} is absent from the training split")
    generator = torch.Generator().manual_seed(seed)
    count = int(len(matching) * fraction)
    removed = matching[torch.randperm(len(matching), generator=generator)[count:]]
    keep = torch.ones(len(dataset), dtype=torch.bool)
    keep[removed] = False
    if not keep.any():
        raise ValueError("class_retention leaves an empty training split")
    return Subset(dataset, torch.where(keep)[0].tolist())


class SizedBatches(Protocol):
    def __iter__(self) -> Iterator[list[int]]: ...

    def __len__(self) -> int: ...


class EvaluationBatches:
    """Assign whole batches to ranks without padding or dropping examples.

    Parameters
    ----------
    batches : SizedBatches
        Iterable of index batches with a length.
    rank : int
        Zero-based rank in the process group.
    world_size : int
        Number of ranks in the process group.
    """

    def __init__(self, batches: SizedBatches, rank: int, world_size: int) -> None:
        self.batches = batches
        self.rank = rank
        self.world_size = world_size

    def __iter__(self) -> Iterator[list[int]]:
        from itertools import islice

        return islice(self.batches, self.rank, None, self.world_size)

    def __len__(self) -> int:
        return len(range(self.rank, len(self.batches), self.world_size))


def shard_evaluation_loader(loader: DataLoader[Any]) -> DataLoader[Any] | None:
    from torch import distributed as dist
    from torch.utils.data import BatchSampler, SequentialSampler

    # Custom loaders can have ordering or batching semantics we cannot infer.
    if (
        type(loader) is not DataLoader
        or type(loader.batch_sampler) is not BatchSampler
        or type(loader.sampler) is not SequentialSampler
        or loader.drop_last
    ):
        return None
    return DataLoader(
        loader.dataset,
        batch_sampler=EvaluationBatches(
            loader.batch_sampler, dist.get_rank(), dist.get_world_size()
        ),
        num_workers=loader.num_workers,
        collate_fn=loader.collate_fn,
        pin_memory=loader.pin_memory,
        timeout=loader.timeout,
        worker_init_fn=loader.worker_init_fn,
        multiprocessing_context=loader.multiprocessing_context,
        generator=loader.generator,
        prefetch_factor=loader.prefetch_factor,
        persistent_workers=loader.persistent_workers,
    )
