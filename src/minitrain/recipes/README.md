# Experiment recipes

Write a recipe to configure a dataset, model, and training policy.

## Example usage

### Run a recipe file

```yaml
dataset: {name: mnist, split: train}
model: {name: small_cnn}
trainer:
  task: classification
  epochs: 5
  batch_size: 64
  optimizer: {name: adamw, lr: 0.001}
  loader: {validation_fraction: 0.1, split_seed: 7}
evaluation:
  test: {name: mnist, split: test}
runtime: {seed: 42, run_dir: outputs/mnist}
```

Save this as `experiment.yaml`. Pass the file path to either entry point.

```bash
minitrain experiment.yaml
```

```python
import minitrain as mt

run = mt.run_recipe("experiment.yaml")
```

The runner fills in built-in model dimensions from dataset metadata and
downloads missing native dataset files into the cache. To assemble a recipe
in Python, pass an editable `mt.Recipe` or a settings mapping.

```python
import minitrain as mt

recipe = mt.Recipe(
    dataset="mnist",
    model={"name": "small_cnn"},
    trainer={"task": "classification", "epochs": 5, "batch_size": 64},
    runtime={"seed": 42, "run_dir": "outputs/mnist-python"},
)
run = mt.run_recipe(recipe)
```

### Train from Python

```python
import minitrain as mt

train = mt.load_dataset("mnist", split="train")
test = mt.load_dataset("mnist", split="test")
model = mt.make_model("small_cnn", in_channels=1, num_classes=10)
trainer = mt.make_trainer(
    "classification",
    epochs=5,
    batch_size=64,
    optimizer={"name": "adamw", "lr": 0.001},
    loader={"validation_fraction": 0.1, "split_seed": 7},
)
run = trainer.run(train, model, evaluation={"test": test})
scores = trainer.evaluate(test, model)
```

Pass your own PyTorch datasets and models, or use the built-ins. Use
`mt.load_trainer("classification/cifar10-resnet20", epochs=2)` to extract
a training policy from a preset.

## Python API

Use `load_recipe` to inspect or edit a file or preset. Call `recipe.to_dict()`
for a plain mapping. `run_recipe` accepts a recipe object, mapping, file, or
preset ID. The runner accepts keyword overrides for `device`, `seed`,
`run_dir`, and `resume_from`.

```python
Recipe(*, dataset=None, model=None, trainer=None, evaluation=None, runtime=None)
Recipe.from_dict(mapping: Mapping[str, object]) -> Recipe
recipe.to_dict() -> dict[str, object]
load_recipe(reference: str | PathLike) -> Recipe
run_recipe(recipe_or_ref: Recipe | Mapping[str, object] | str | PathLike, *,
           device: str | torch.device = ..., seed: int = ...,
           run_dir: str | PathLike | None = ...,
           resume_from: str | PathLike | None = ...) -> TrainingRun
load_trainer(name: str | PathLike, **overrides) -> Trainer
trainer.run(dataset: Dataset | DataLoader, model: nn.Module, *,
            evaluation: Dataset | DataLoader | Mapping[str, Dataset | DataLoader] | None = None,
            device: str | torch.device = ..., seed: int = ...,
            run_dir: str | PathLike | None = ...,
            resume_from: str | PathLike | None = ...) -> TrainingRun
trainer.evaluate(dataset: Dataset | DataLoader, model: nn.Module, *,
                 device: str | torch.device | None = None) -> dict[str, float]
evaluate_recipe(reference: str | PathLike) -> dict[str, object] | None
```

An ellipsis in a signature means the argument can be omitted. `run_recipe`
then uses the runtime settings in the recipe. An explicit `run_dir=None`
or `resume_from=None` clears that recipe value. `trainer.run` defaults to
automatic device selection, seed `0`, and in-memory training. Standalone
`trainer.evaluate` uses the model's device by default and restores its
previous training or evaluation mode. Call it from all
ranks in an active distributed group. `evaluate_recipe` returns the metrics
on rank zero and `None` on other ranks.

`TrainingRun` exposes `epoch: int`, `updates: int`, `batches: int`, and
`history: list[dict[str, int | float]]`. Each history row contains the epoch
and available `train_*`, `val_*`, and named evaluation metrics.
`batches` counts consumed training batches. `updates` counts successful
optimizer steps.

## Recipe sections

An experiment has `dataset`, `model`, and `trainer` sections. It can also
have `evaluation` and `runtime`. Constructor options sit directly beside
the component name. YAML and JSON use the same keys. Paths in recipe files
resolve against the file’s directory. Bundled presets and Python arguments
use the working directory.

- [Classification presets](presets/classification/README.md)
- [Generation presets](presets/generation/README.md)
- [Model and sampler options](../models/README.md)

| Field | Type | Meaning |
| --- | --- | --- |
| `dataset` | `str \| Mapping` | Dataset name or mapping of `name` and dataset options. |
| `model` | `str \| PathLike \| Mapping` | Model name, checkpoint or recipe reference, or mapping of `name` and constructor options. |
| `trainer` | `str \| PathLike \| Mapping` | Trainer recipe reference or mapping of `task` and trainer options. |
| `evaluation` | `Mapping[str, str \| Mapping] \| None` | Dataset descriptions keyed by validation or reporting role. |
| `runtime` | `Mapping \| None` | Device, seed, processes, and output or resume paths. |

A full run requires the first three sections. Partial recipe files can
hold just a trainer or model for `load_trainer` or `load_model`.
See [datasets](../datasets/README.md) for factory options and item types.

## Training policy

`make_trainer(task: str, **options) -> Trainer` takes the following
keyword parameters. The same names go under `trainer` in a recipe.
`load_trainer` applies overrides to the saved policy. Changing the name
of an optimizer or scheduler replaces its options. Each run creates its
own optimizer, scheduler, and EMA state. Reusing the model carries
its current weights into the next run.

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `task` | `str` | Required | `"classification"`, `"generation"`, or a registered name. |
| `epochs` | `int` | `1` | Total target epochs, including previous epochs on resume. |
| `batch_size`, `global_batch_size` | `int \| None` | `None`, `None` | Choose one. The local default is 32. A global size must divide evenly across ranks. |
| `optimizer` | `Mapping \| None` | `None` | Use the task default or supply a named optimizer mapping. |
| `scheduler` | `Mapping \| None` | `None` | Use a constant learning rate or a named schedule. |
| `loader`, `task_options` | `Mapping \| None` | `None`, `None` | Loader settings and task-specific settings. |
| `max_batches` | `int \| None` | `None` | Total batch cap. Can end an epoch early. |
| `grad_clip`, `ema_decay` | `float \| None` | `None`, `None` | Positive gradient norm cap and EMA decay in `[0,1)`. |
| `precision` | `str` | `"auto"` | `"fp32"`, `"bf16"`, or CUDA-only `"fp16"`. Auto uses BF16 when native CUDA support is available, FP32 otherwise. |
| `compile_model` | `bool` | `False` | Compile the training forward pass with `torch.compile`. |
| `best_metric`, `best_mode` | `str \| None` | `None`, `None` | Set both to override task selection, e.g. `"val_loss"` and `"min"`. Modes are `"min"` and `"max"`. |
| `checkpoint_every` | `int` | `0` | Snapshot interval in epochs. Zero disables snapshots. |
| `keep_checkpoints` | `int \| None` | `None` | Limit numbered snapshots. |
| `log_every` | `int` | `50` | Optimizer update interval for step logs. Zero disables step logs. |

`compile_model: true` uses the compiler in your PyTorch installation.
On Python 3.13, Triton 3.8.0 can raise an `AnnAssign` deprecation warning
during compilation. If your environment treats warnings as errors, use a
PyTorch/Triton build with the compiler fix or leave `compile_model` at its
default of `false`.

Pass `optimizer={"name": "adamw", "lr": 0.001, "weight_decay": 0.01}`.
Available names are `adamw`, `adam`, `sgd`, and `adadelta`. Additional
optimizer keywords use the selected PyTorch optimizer's types and defaults,
such as SGD's `momentum: float` or AdamW's `betas: tuple[float, float]`.
The task supplies the base learning rate and defaults weight decay to `0.0`. [PyTorch optimizer reference](https://docs.pytorch.org/docs/stable/optim.html)

| Scheduler name | Options | Stepping unit |
| --- | --- | --- |
| `warmup` | `warmup_steps: int = 0` | Successful optimizer update. Constant rate after warmup. |
| `cosine` | `decay_steps: int`, `warmup_steps: int = 0`, `lr_floor: float = 0.0` | Successful optimizer update. Decay target must exceed warmup. |
| `step` | `step_size: int`, `gamma: float = 0.1` | Epoch. Multiplies the rate by gamma every step-size epochs. |

### Loader options

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `validation_fraction` | `float \| None` | `None` | Create a training holdout with a fraction in `(0,1)`. |
| `split_seed`, `stratified` | `int`, `bool` | `0`, `False` | Holdout seed and optional stratification using dataset labels. |
| `class_retention` | `Mapping \| None` | `None` | After splitting, retain a fraction of one training class. Takes `label: int`, `fraction: float` in `[0,1]`, and `seed: int = 0`. |
| `drop_last` | `bool` | `False` | Drop incomplete training batches. |
| `train_workers`, `eval_workers` | `int` | `0`, `0` | DataLoader worker counts per process. |
| `eval_batch_size` | `int \| None` | `None` | Defaults to the per-rank training batch size. |
| `train_transform`, `eval_transform` | `Mapping \| Callable \| None` | `None`, `None` | Transform the input item. Use a mapping for saved recipes or a callable in Python. |

Built-in transform mappings accept `crop_padding: int = 0` and
`horizontal_flip: bool = False` for training, plus `mean` and `std`
as matching per-channel `Sequence[float] | None` for normalization.
Supply both with positive standard deviations. For a registered transform
use `{name: transform_name, options: {...}}`. A prepared DataLoader keeps
its own transforms and batches. Pass a separate validation dataset or loader
if your training input is already batched.

See [Classification](presets/classification/README.md#task-options) and
[Generation](presets/generation/README.md#task-options) for task options.

Put named datasets under `evaluation`. Write the partition explicitly for
native sources, such as `evaluation: {test: {name: mnist, split: test}}`.
The role `validation` takes priority over an automatic holdout.
Other roles log separately and do not select checkpoints. A fresh recipe
without validation has no holdout. Tasks that require validation need an explicit evaluation input or holdout fraction.

In Python, pass a single evaluation dataset for validation or a role
mapping to `trainer.run(..., evaluation=...)`. Under DDP, supply
a sharded training sampler and unsharded evaluation loaders. Built-in
classification and FID assign whole evaluation batches across ranks without
padding, including uneven final batches. Custom sampler or batch policies
run on rank zero.

## Runtime and outputs

| Runtime field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `device` | `str` | `"auto"` | Automatically select CUDA or CPU. Use `"cpu"`, `"cuda"`, or an explicit device such as `"cuda:0"` for a single worker. |
| `seed` | `int` | `0` | Seeds recipe initialization and training. Random dataset builders derive omitted seeds from this value and the dataset role. |
| `processes` | `int` | `1` | CLI worker count. Use `torchrun` for distributed Python code. |
| `run_dir`, `resume_from` | `str \| PathLike \| None` | `None`, `None` | Output directory and optional checkpoint to resume. |

The run directory can contain `last.ckpt`, `best.ckpt`, numbered
`epoch-*.ckpt` snapshots, `metrics.jsonl`, and sample grids.
Train with the same data and settings when resuming. With a run directory, the
trainer saves checkpoints and JSONL metrics. Resume
uses the checkpoint’s directory unless a different run directory is set.
Keep the same architecture, optimizer, schedule, precision, and world size.
`epochs` and `max_batches` remain cumulative targets on resume. A capped
epoch counts as an epoch, so continuation starts with the next one.

Each `metrics.jsonl` record has `scope`, `split`, `epoch`, `update`,
and a nested `metrics` mapping. Open the run with `minitrain logs <folder>`
to view recorded metrics, including each optimizer group’s learning rate.
[Training log viewer](../viewer/README.md)

To resume in place, set `runtime.resume_from` to the existing
`last.ckpt` and raise the target. To branch from a checkpoint, choose a
fresh `run_dir`. Use model weights on a fresh run when you want new
optimizer and scheduler state. `resume_from` restores training state
and cannot be combined with model initialization weights.

## Checkpoint-only evaluation

```yaml
evaluator: task
checkpoints: {model: outputs/mnist/last.ckpt}
run_dir: outputs/mnist-test
options:
  dataset: {name: mnist, split: test}
```

Run `minitrain evaluate eval.yaml` or call `evaluate_recipe`. The runner
writes `metrics.json`. Add `processes: 2` to launch the built-in evaluator
on two workers from the CLI. Use `torchrun` for distributed Python calls.
For FID use `options.task: generation` and install
`minitrain[fid]`. The evaluator uses the checkpoint’s noise schedule.
The request accepts `evaluator: str`, `checkpoints: Mapping[str, str]`,
`run_dir: str`, `device: str = "auto"`, `processes: int = 1`, and
`options: Mapping`. Paths resolve relative to the request file. The
built-in `task` evaluator requires `checkpoints.model` and
`options.dataset`. Its other options are `task: str = "classification"`,
`batch_size: int = 32`, `loader: Mapping | None = None`,
`task_options: Mapping | None = None`, and `use_ema: bool = True`.
Apply the same deterministic preprocessing used in training.

## Distributed runs

Set `runtime: {device: cuda, processes: 2}` in a training recipe and
run it with `minitrain`. Use top-level `device: cuda` and `processes: 2`
in a checkpoint evaluation recipe. In a Python script, call the training
or evaluation function on every rank and launch with
`torchrun --standalone --nproc-per-node=2 script.py`. With DDP, built-in
classification and FID distribute evaluation batches across workers.

## Extensions

Import registration code in Python or pass `--extension my_project.components`
to either CLI command. The module must be importable on every training rank.
Recipes select registered names and pass data values. Registration calls
return `None`. Each `name` is a string and must be unique within its kind.

| Hook | Factory contract |
| --- | --- |
| `register_dataset(name, factory, splits=...)` | With explicit partitions, call `factory(split=..., root=..., **options)`. Use `splits=None` for a builder. |
| `register_model(name, factory)` | `factory(**architecture)` returns a PyTorch module. Import its extension before reconstructing its checkpoint. |
| `register_task(name, factory, loaders=None)` | `factory(**task_options)` returns a `TrainingTask`. A custom loader builder takes `dataset, *, evaluation, batch_size, loader, task, distributed` and returns the training loader, validation loader, and named evaluation loaders. |
| `register_transform(name, factory)` | `factory(**options)` returns an image transform. Select it with `{name: ..., options: {...}}`. |
| `register_evaluator(name, evaluator, distributed=False)` | `evaluator(checkpoints=..., run_dir=..., device=..., **options)` returns a JSON-serializable metric mapping on rank zero. Other ranks may return `None`. Set `distributed=True` to run it on every rank with responsibility for its collectives and side effects. |

A custom task can set `distributed_evaluation = True` when its metric
implementation can combine batches across ranks. Its evaluation hook should
reduce metrics when the loader uses `minitrain.trainers.loaders.EvaluationBatches`.
Other custom tasks evaluate on rank zero.

### Custom tasks in Python

Subclass `TrainingTask` and implement
`batch_loss(model: nn.Module, batch: object, device: torch.device) -> tuple[Tensor, int]`.
Return a mean scalar loss and the number of examples. Override
`training_batch(...) -> tuple[Tensor, int, Tensor | None]` to report the
number of correct predictions. These hooks run once per training batch.

Optional hooks are `evaluate(model, loader: DataLoader, device) -> dict[str, float]`,
`checkpoint_metadata() -> dict[str, object]`,
`validate_checkpoint_metadata(metadata: dict) -> None`, and
`save_previews(model, device, epoch: int, run_dir: Path) -> None`.
Return metric names such as `loss` without a split prefix. Use
`checkpoint_metric: tuple[str, str] | None` to select a prefixed metric and
a mode. Set `default_optimizer: dict`, `evaluation_every: int`, and
`requires_validation: bool` to define the task defaults.
