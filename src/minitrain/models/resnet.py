"""Classify small images with configurable residual stages."""

from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor, nn

from .weights import WeightsMixin


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        self.activation = nn.ReLU()

    def forward(self, images: Tensor) -> Tensor:
        return self.activation(self.body(images) + self.shortcut(images))


class PreActivationBlock(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, stride: int, dropout: float
    ) -> None:
        super().__init__()
        self.preact = nn.Sequential(nn.BatchNorm2d(in_channels), nn.ReLU())
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        )
        self.project = stride != 1 or in_channels != out_channels
        self.shortcut = (
            nn.Conv2d(in_channels, out_channels, 1, stride, bias=False)
            if self.project
            else nn.Identity()
        )

    def forward(self, images: Tensor) -> Tensor:
        features = self.preact(images)
        shortcut = self.shortcut(features if self.project else images)
        return self.body(features) + shortcut


class ResNet(WeightsMixin, nn.Module):
    """Classify images with a configurable stem and residual stages.

    ``blocks`` gives the depth of each stage. ``stage_widths`` and
    ``stage_strides`` can set explicit stage widths and first-block strides.
    The default follows the CIFAR ResNet-20 layout. Takes NCHW images and
    returns logits of shape (N, num_classes).

    Parameters
    ----------
    in_channels : int
        Number of input image channels.
    num_classes : int
        Number of output classes.
    width : int
        Base channel width.
    blocks : Sequence[int]
        Number of residual blocks in each stage.
    widen_factor : int
        Multiplier for the default residual stage widths.
    preactivation : bool
        Use preactivation residual blocks when true.
    dropout : float
        Dropout probability.
    stage_widths : Sequence[int] | None
        Optional explicit output width of each stage.
    stage_strides : Sequence[int] | None
        Optional stride of the first block in each stage.
    stem_kernel : int
        Spatial size of the stem convolution kernel.
    stem_stride : int
        Stride of the stem convolution.
    stem_pool : bool
        Apply max pooling after the stem when true.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int = 10,
        *,
        width: int = 16,
        blocks: Sequence[int] = (3, 3, 3),
        widen_factor: int = 1,
        preactivation: bool = False,
        dropout: float = 0.0,
        stage_widths: Sequence[int] | None = None,
        stage_strides: Sequence[int] | None = None,
        stem_kernel: int = 3,
        stem_stride: int = 1,
        stem_pool: bool = False,
    ) -> None:
        super().__init__()
        if (
            width < 1
            or widen_factor < 1
            or not blocks
            or any(count < 1 for count in blocks)
        ):
            raise ValueError("width, widen_factor, and stage depths must be positive")
        if not 0 <= dropout < 1 or (dropout and not preactivation):
            raise ValueError(
                "dropout must be in [0, 1) and requires preactivation when nonzero"
            )
        if stage_widths is not None and widen_factor != 1:
            raise ValueError("Choose stage_widths or widen_factor")
        for name, values in (
            ("stage_widths", stage_widths),
            ("stage_strides", stage_strides),
        ):
            if values is not None and (
                len(values) != len(blocks)
                or any(type(value) is not int or value < 1 for value in values)
            ):
                raise ValueError(f"{name} needs one positive integer per stage")
        if stem_kernel < 1 or stem_kernel % 2 == 0 or stem_stride < 1:
            raise ValueError("Use a positive odd stem_kernel and positive stem_stride")
        self._minitrain_spec = dict(
            name="resnet",
            in_channels=in_channels,
            num_classes=num_classes,
            width=width,
            blocks=list(blocks),
            widen_factor=widen_factor,
            preactivation=preactivation,
            dropout=dropout,
        )
        options = self._minitrain_spec
        if stage_widths is not None:
            options["stage_widths"] = list(stage_widths)
        if stage_strides is not None:
            options["stage_strides"] = list(stage_strides)
        if (stem_kernel, stem_stride, stem_pool) != (3, 1, False):
            options.update(
                stem_kernel=stem_kernel, stem_stride=stem_stride, stem_pool=stem_pool
            )
        widths = (
            stage_widths
            if stage_widths is not None
            else [width * widen_factor * 2**stage for stage in range(len(blocks))]
        )
        strides = (
            stage_strides
            if stage_strides is not None
            else [1] + [2] * (len(blocks) - 1)
        )
        stem = [
            nn.Conv2d(
                in_channels,
                width,
                stem_kernel,
                stem_stride,
                padding=stem_kernel // 2,
                bias=False,
            )
        ]
        if not preactivation:
            stem.extend((nn.BatchNorm2d(width), nn.ReLU()))
        if stem_pool:
            stem.append(nn.MaxPool2d(3, stride=2, padding=1))
        self.stem = nn.Sequential(*stem)

        def make_block(
            before: int, after: int, stride: int
        ) -> ResidualBlock | PreActivationBlock:
            if preactivation:
                return PreActivationBlock(before, after, stride, dropout)
            return ResidualBlock(before, after, stride)

        stages = []
        channels = width
        for count, out_channels, stride in zip(blocks, widths, strides):
            stages.append(make_block(channels, out_channels, stride))
            stages.extend(
                make_block(out_channels, out_channels, 1) for _ in range(count - 1)
            )
            channels = out_channels
        if preactivation:
            stages.extend((nn.BatchNorm2d(channels), nn.ReLU()))
        self.features = nn.Sequential(*stages)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(channels, num_classes)
        )
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(
                    layer.weight, mode="fan_out", nonlinearity="relu"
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
        return self.classifier(self.features(self.stem(images)))
