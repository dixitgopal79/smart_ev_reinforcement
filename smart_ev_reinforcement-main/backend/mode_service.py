"""Backward-compatible import wrapper for older code."""
from backend.model_service import ModelService, model_service
__all__ = ["ModelService", "model_service"]
