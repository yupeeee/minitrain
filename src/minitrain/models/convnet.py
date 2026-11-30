"""Classify small images with a configurable convolutional network."""

from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor, nn

from .weights import WeightsMixin


class ConvNet(WeightsMixin, nn.Module):
    """Classify images with configurable convolution and linear stacks.

    ``channels`` sets the convolution widths. ``pool_after`` gives zero-based
    layers that halve the spatial size. ``head_grid`` sets the adaptive
    pooling size and ``hidden`` sets the linear widths. Takes NCHW images
    and returns logits of shape (N, num_classes).

    Parameters
    ----------
    in_channels : int
        Number of input image channels.
    num_classes : int
        Number of output classes.
    channels : Sequence[int]
        Output channel count for each convolution.
    kernel_size : int
        Spatial size of the convolution kernels.
    padding : int
        Padding on each side of a convolution.
    pool_after : Sequence[int]
        Zero-based convolution indices followed by max pooling.
    feature_dropout : float
        Dropout probability in the convolution stack.
    head_grid : int
        Height and width of the adaptive pooling output.
    hidden : Sequence[int]
        Widths of the hidden linear layers in the classifier.
    head_dropout : float
        Dropout probability in the classifier head.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int = 10,
        *,
        channels: Sequence[int] = (32, 64),
        kernel_size: int = 3,
        padding: int = 1,
        pool_after: Sequence[int] = (0, 1),
        feature_dropout: float = 0.0,
        head_grid: int = 1,
        hidden: Sequence[int] = (),
        head_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not channels or any(
            type(width) is not int or width < 1 for width in (*channels, *hidden)
        ):
            raise ValueError("Use positive convolutional and hidden widths")
        if type(head_grid) is not int or head_grid < 1:
            raise ValueError("head_grid must be a positive integer")
        if any(
            type(index) is not int or not 0 <= index < len(channels)
            for index in pool_after
        ):
            raise ValueError(
                "pool_after must contain valid zero-based convolution indices"
            )
        self._minitrain_spec = dict(
            name="convnet",
            in_channels=in_channels,
            num_classes=num_classes,
            channels=list(channels),
            kernel_size=kernel_size,
            padding=padding,
            pool_after=list(pool_after),
            feature_dropout=feature_dropout,
            head_grid=head_grid,
            hidden=list(hidden),
            head_dropout=head_dropout,
        )
        features = []
        width = in_channels
        for index, out_channels in enumerate(channels):
            features.extend(
                (
                    nn.Conv2d(width, out_channels, kernel_size, padding=padding),
                    nn.ReLU(),
                )
            )
            if index in pool_after:
                features.append(nn.MaxPool2d(2))
            width = out_channels
        self.features = nn.Sequential(*features, nn.Dropout(feature_dropout))
        classifier = [nn.AdaptiveAvgPool2d(head_grid), nn.Flatten()]
        width *= head_grid**2
        for units in hidden:
            classifier.extend(
                (nn.Linear(width, units), nn.ReLU(), nn.Dropout(head_dropout))
            )
            width = units
        self.classifier = nn.Sequential(*classifier, nn.Linear(width, num_classes))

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
