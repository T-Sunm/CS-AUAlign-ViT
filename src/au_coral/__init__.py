"""RAF-DB → ExpW baseline with within-image AU attention and CORAL."""

from .models.au_coral import AUCoral
from .training.losses import coral

__all__ = ["AUCoral", "coral"]
