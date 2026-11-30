<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="logo/minitrain-logo-white.svg">
    <img src="logo/minitrain-logo-black.svg" alt="minitrain" width="145">
  </picture>
</p>

<h2 align="center"><em>One recipe to train them all</em></h2>

Train PyTorch models from a YAML or JSON recipe, or run training from Python.

## Setup

Install minitrain with Python 3.10 or newer.

```bash
python -m pip install minitrain
```

For development, run `python -m pip install -e .` from the repository
root. Run the offline tests with `python -m unittest discover -v`.
With Ruff installed, run `ruff check src tests` and
`ruff format --check src tests`.

## Example usage

Train an MNIST classifier with a bundled recipe.

```bash
minitrain classification/mnist-small-cnn
```

The preset saves checkpoints and metrics in `outputs/mnist-classifier`.
Once training starts writing metrics, run the viewer in a second terminal
and open the URL it prints.

```bash
minitrain logs outputs
```

To train from Python, run the same recipe and load the resulting checkpoint.

```python
import minitrain as mt

run = mt.run_recipe(
    "classification/mnist-small-cnn",
    run_dir="outputs/mnist-python",
)
model = mt.load_model("outputs/mnist-python/last.ckpt")
```

## Usage guides

| Guide | What it covers |
| --- | --- |
| [Recipes and training](src/minitrain/recipes/README.md) | Custom recipes, Python training, checkpoints, evaluation, and distributed runs |
| [Classification presets](src/minitrain/recipes/presets/classification/README.md) | Classifiers, preprocessing, and metrics |
| [Generation presets](src/minitrain/recipes/presets/generation/README.md) | Diffusion training, sample previews, and FID |
| [Datasets](src/minitrain/datasets/README.md) | Built-in sources, generated data, and image folders |
| [Models and sampling](src/minitrain/models/README.md) | Architecture options, weights, and diffusion samplers |
| [Training log viewer](src/minitrain/viewer/README.md) | Live metrics, run comparison, and SSH port forwarding |
