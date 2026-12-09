"""Capacity forecasting for hardware procurement with long lead times."""

from .forecaster import CapacityForecaster, Forecast
from .scenarios import SCENARIOS, generate

__all__ = ["CapacityForecaster", "Forecast", "SCENARIOS", "generate"]
__version__ = "0.1.0"
