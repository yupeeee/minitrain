"""Classify images with patch or convolutional tokenization."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .weights import WeightsMixin


class VisionTransformer(WeightsMixin, nn.Module):
    """Classify fixed-size square images using a transformer.

    Inputs must match ``image_size``. Use ``patch_size`` with the patch tokenizer,
    or set ``conv_layers`` to enable convolutional tokenization. Use CLS or
    attention pooling to return logits of shape (N, num_classes).

    Parameters
    ----------
    in_channels : int
        Number of input image channels.
    num_classes : int
        Number of output classes.
    image_size : int
        Required input image height and width.
    patch_size : int
        Side length of a patch when using patch tokenization.
    dim : int
        Transformer token embedding width.
    depth : int
        Number of transformer blocks.
    heads : int
        Number of attention heads per transformer block.
    mlp_dim : int
        Hidden width of each transformer feed-forward layer.
    dropout : float
        Dropout probability.
    conv_layers : int
        Number of tokenizer convolutions. Zero uses patches.
    pooling : str
        Token pooling method, "cls" or "attention".
    positional_embedding : bool
        Add learned position embeddings when true.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int = 10,
        *,
        image_size: int = 32,
        patch_size: int = 4,
        dim: int = 128,
        depth: int = 4,
        heads: int = 4,
        mlp_dim: int = 256,
        dropout: float = 0.1,
        conv_layers: int = 0,
        pooling: str = "cls",
        positional_embedding: bool = True,
    ) -> None:
        super().__init__()
        if image_size < 1 or conv_layers < 0:
            raise ValueError("image_size must be positive and conv_layers nonnegative")
        if depth < 1 or heads < 1 or dim < 1 or dim % heads or mlp_dim < 1:
            raise ValueError("Expected positive dimensions and dim divisible by heads")
        if pooling not in ("cls", "attention"):
            raise ValueError("pooling must be cls or attention")
        self._minitrain_spec = dict(
            name="vit",
            in_channels=in_channels,
            num_classes=num_classes,
            image_size=image_size,
            patch_size=patch_size,
            dim=dim,
            depth=depth,
            heads=heads,
            mlp_dim=mlp_dim,
            dropout=dropout,
            conv_layers=conv_layers,
            pooling=pooling,
            positional_embedding=positional_embedding,
        )
        self.image_size = image_size
        if conv_layers:
            layers = []
            grid = image_size
            for _ in range(conv_layers):
                layers.extend(
                    (
                        nn.Conv2d(in_channels, dim, 3, padding=1, bias=False),
                        nn.ReLU(),
                        nn.MaxPool2d(3, stride=2, padding=1),
                    )
                )
                in_channels = dim
                grid = (grid + 1) // 2
            self.patches = nn.Sequential(*layers)
        else:
            if patch_size < 1 or image_size % patch_size:
                raise ValueError("image_size must be a positive multiple of patch_size")
            self.patches = nn.Conv2d(in_channels, dim, patch_size, stride=patch_size)
            grid = image_size // patch_size

        self.class_token = (
            nn.Parameter(torch.zeros(1, 1, dim)) if pooling == "cls" else None
        )
        self.token_score = nn.Linear(dim, 1) if pooling == "attention" else None
        tokens = grid**2 + (pooling == "cls")
        self.position = None
        if positional_embedding:
            self.position = nn.Parameter(torch.empty(1, tokens, dim))
            nn.init.trunc_normal_(self.position, std=0.02)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.Sequential(
            *(
                nn.TransformerEncoderLayer(
                    dim,
                    heads,
                    mlp_dim,
                    dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(depth)
            )
        )
        self.classifier = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, num_classes))

    def forward(self, images: Tensor) -> Tensor:
        """Return class logits for a batch of images matching the configured size.

        Parameters
        ----------
        images : Tensor
            Floating-point image batch of shape (N, C, H, W). H and W must
            equal image_size.

        Returns
        -------
        Tensor
            Class logits of shape (N, num_classes).
        """
        if images.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError(f"Expected {self.image_size}x{self.image_size} images")
        # Move from (N, dim, grid, grid) to (N, spatial_tokens, dim).
        tokens = self.patches(images).flatten(2).transpose(1, 2)
        if self.class_token is not None:
            token = self.class_token.to(tokens.dtype).expand(len(images), -1, -1)
            tokens = torch.cat((token, tokens), dim=1)
        if self.position is not None:
            tokens = tokens + self.position.to(tokens.dtype)
        tokens = self.layers(self.dropout(tokens))
        if self.token_score is None:
            return self.classifier(tokens[:, 0])
        tokens = self.classifier[0](tokens)
        weights = self.token_score(tokens).softmax(dim=1)
        return self.classifier[1]((tokens * weights).sum(dim=1))
