"""Base classes for hardware analyzers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Generic, TypeVar

from ..configs.models import ChipConfig

T = TypeVar('T')


@dataclass(frozen=True)
class AnalysisResult:
    """Base class for analyzer outputs.

    All results include provenance for reproducibility.
    """
    analyzer_name: str
    timestamp: datetime = field(default_factory=datetime.now)
    config_hash: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert result to dictionary for JSON serialization."""
        return {
            "analyzer_name": self.analyzer_name,
            "timestamp": self.timestamp.isoformat(),
            "config_hash": self.config_hash,
            "metrics": self.metrics,
        }


class Analyzer(ABC, Generic[T]):
    """Abstract base class for all hardware analyzers.

    Analyzers are pure functions: config -> result.
    They should not have side effects (no I/O, no global state).
    """

    name: str = "base_analyzer"
    version: str = "1.0.0"

    @abstractmethod
    def analyze(self, config: ChipConfig) -> T:
        """Run analysis on the provided configuration.

        Args:
            config: Validated chip configuration

        Returns:
            Analysis result (type depends on specific analyzer)
        """
        raise NotImplementedError

    def _make_result(self, config: ChipConfig, metrics: dict[str, Any]) -> AnalysisResult:
        """Helper to create a standardized result object."""
        return AnalysisResult(
            analyzer_name=f"{self.name}@{self.version}",
            config_hash=config.metadata.config_hash or "unknown",
            metrics=metrics,
        )
