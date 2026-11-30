"""Assemble reproducible PyTorch experiments by hand or from recipes."""

from .datasets.api import load_dataset, make_dataset, register_dataset
from .evaluation import evaluate_recipe, register_evaluator
from .experiment import run_recipe
from .models.api import load_model, make_model, register_model
from .models.weights import load_weights
from .recipes.io import load_recipe
from .recipes.schema import Recipe
from .tasks import register_task
from .tasks.base import TrainingTask
from .trainers.api import Trainer, load_trainer, make_trainer
from .trainers.transforms import register_transform

__all__ = [
    "Recipe",
    "Trainer",
    "TrainingTask",
    "evaluate_recipe",
    "load_dataset",
    "load_model",
    "load_recipe",
    "load_trainer",
    "load_weights",
    "make_dataset",
    "make_model",
    "make_trainer",
    "register_dataset",
    "register_evaluator",
    "register_model",
    "register_task",
    "register_transform",
    "run_recipe",
]
