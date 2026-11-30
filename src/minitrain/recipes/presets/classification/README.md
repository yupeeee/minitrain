# Classification recipes

Use the names below with the `classification/` prefix. See the
[parent reference](../../README.md) for shared trainer settings.

## Example usage

```bash
minitrain classification/mnist-small-cnn
```

## Presets

| Preset | Epochs | What it trains |
| --- | --- | --- |
| [`mnist-small-cnn`](mnist-small-cnn.yaml) | 10 | Lightweight MNIST baseline with AdamW. |
| [`fashionmnist-small-cnn`](fashionmnist-small-cnn.yaml) | 20 | The same small CNN with grayscale normalization. |
| [`fashionmnist-resnet20`](fashionmnist-resnet20.yaml) | 50 | Residual CNN with Adam, horizontal flips, and StepLR. |
| [`cifar10-resnet20`](cifar10-resnet20.yaml) | 20 | Short SGD baseline with random crops and horizontal flips. |
| [`cifar10-wrn28x10`](cifar10-wrn28x10.yaml) | 200 | Wider pre-activation CNN with dropout and Nesterov SGD. |
| [`cifar10-vit`](cifar10-vit.yaml) | 100 | Patch-based transformer with AdamW, warmup, and cosine decay. |
| [`cifar10-cct`](cifar10-cct.yaml) | 100 | Convolutional tokenization and sequence pooling with the same training policy as the ViT. |

WRN follows the published width, dropout, and optimizer. This preset uses
StepLR at epochs 60, 120, and 180. The paper’s third drop is at epoch 160.
The ViT and CCT presets share a training policy for comparison. Their
update counts assume one process and the default 90/10 split.
[Wide ResNet](https://arxiv.org/abs/1605.07146) · [ViT](https://arxiv.org/abs/2010.11929) · [CCT](https://arxiv.org/abs/2104.05704)

## Inputs and metrics

Each dataset item is `(image: Tensor, label: int)`. Batches have
floating-point inputs of shape `(N,C,H,W)` and integer targets of shape
`(N,)`. Custom classifiers can use other input shapes if their model and
dataset agree. The model returns logits `Tensor[N,K]`. Targets are
zero-based class indices.

## Task options

| Parameter in `trainer.task_options` | Type | Default | Meaning |
| --- | --- | --- | --- |
| `ece_bins` | `int` | `15` | Number of confidence bins for expected calibration error. |
| `top_k` | `int \| None` | `None` | Optional top-k accuracy. Use an integer from 1 to the class count. |

The optimizer defaults to AdamW at `lr=0.001`. Override it under
`trainer.optimizer`. The bundled presets use a 10% holdout. For a custom
run, configure the [loader](../../README.md#loader-options) or pass an
explicit validation dataset.

`trainer.evaluate(...) -> dict[str, float]` returns `loss`, `accuracy`,
`ece`, and optional `top{k}_accuracy`. Accuracies are fractions in
`[0, 1]`. Training histories prefix evaluation metrics with the role,
such as `val_accuracy` or `test_accuracy`. The task selects
`best.ckpt` by maximum `val_accuracy` by default.

## Preprocessing

For consistent preprocessing, use the same `eval_transform` for validation
and test data. If supplying a prepared evaluation loader, apply that
preprocessing in the loader. The trainer pools classification statistics
across DDP ranks, including the confidence bins.
