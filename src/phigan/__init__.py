"""Phigan: Japanese OCR for signs, receipts, handwriting, books and manga."""
from .engine import Line, Phigan, Result

__version__ = "1.0.0"
__all__ = ["Phigan", "Result", "Line", "__version__"]
