"""Embedding models used by MOSAIC variants."""

from .linear_encoder import LinearProjectionEncoder
from .nn_encoder import RandomMLPEncoder

__all__ = ["LinearProjectionEncoder", "RandomMLPEncoder"]
