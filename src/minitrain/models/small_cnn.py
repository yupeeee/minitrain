"""Classify small images with a compact LeNet-style network."""

from __future__ import annotations

from torch import Tensor, nn

from .weights import WeightsMixin


class SmallCNN(WeightsMixin, nn.Module):
    """Classify small images with a two-stage LeNet-style network.

    Inputs are floating-point tensors of shape (N, in_channels, H, W) with
    H and W at least 16. The output has shape (N, num_classes).

    Parameters
    ----------
    in_channels : int
        Number of input image channels.
    num_classes : int
        Number of output classes.
    """

    def __init__(self, in_channels: int, num_classes: int = 10) -> None:
        super().__init__()
        self._minitrain_spec = dict(
            name="small_cnn", in_channels=in_channels, num_classes=num_classes
        )
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 6, kernel_size=5),
            nn.ReLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ReLU(),
            nn.AvgPool2d(2),
            nn.AdaptiveAvgPool2d(4),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 4 * 4, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, num_classes),
        )

    def forward(self, images: Tensor) -> Tensor:
        """Return class logits for a batch of images.

        Parameters
        ----------
        images : Tensor
            Floating-point image batch of shape (N, C, H, W).

        Returns
        -------
        Tensor
            Class logits of shape (N, num_classes).
        """
        return self.classifier(self.features(images))
