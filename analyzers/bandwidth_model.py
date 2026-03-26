"""Memory bandwidth hierarchy analyzer.

Models effective bandwidth considering:
- Access patterns (sequential vs random vs strided)
- Cache hit rates at each level
- Bandwidth bottlenecks
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional

from ..configs.models import ChipConfig, MemoryLevel
from .base import AnalysisResult, Analyzer


class AccessPattern(str, Enum):
    SEQUENTIAL = "sequential"
    RANDOM = "random"
    STRIDED = "strided"


@dataclass(frozen=True)
class BandwidthResult:
    """Results from bandwidth analysis."""
    # Effective bandwidth at each level
    hbm_effective_gbps: float
    l2_effective_gbps: Optional[float]
    l1_effective_gbps: Optional[float]

    # Cache hit rates (estimated)
    l2_hit_rate: Optional[float]
    l1_hit_rate: Optional[float]

    # Bottleneck identification
    bottleneck_level: str  # "hbm", "l2", "l1", or "compute"
    bottleneck_confidence: str  # "High", "Med", "Low"

    # Raw result
    raw: AnalysisResult


class BandwidthModel(Analyzer[BandwidthResult]):
    """Analyzer for memory bandwidth modeling."""

    name = "bandwidth_model"

    def _calculate_effective_bandwidth(
        self,
        level: MemoryLevel,
        access_pattern: AccessPattern,
        hit_rate: Optional[float] = None
    ) -> float:
        """Calculate effective bandwidth for a memory level.

        Args:
            level: Memory level configuration
            access_pattern: How memory is accessed
            hit_rate: Cache hit rate (for L1/L2)

        Returns:
            Effective bandwidth in GB/s
        """
        if level is None:
            return 0.0

        base_bw = level.bandwidth_gbps.expected

        # Apply access pattern efficiency
        if access_pattern == AccessPattern.SEQUENTIAL:
            pattern_eff = 0.9
        elif access_pattern == AccessPattern.RANDOM:
            pattern_eff = 0.3
        else:  # strided
            pattern_eff = 0.6

        if hit_rate is not None:
            # For caches, effective BW depends on hit rate
            return base_bw * hit_rate * pattern_eff
        else:
            # For main memory, no hit rate
            return base_bw * pattern_eff

    def analyze(
        self,
        config: ChipConfig,
        access_pattern: AccessPattern = AccessPattern.SEQUENTIAL,
        working_set_mb: Optional[float] = None
    ) -> BandwidthResult:
        """Run bandwidth analysis.

        Args:
            config: Chip configuration
            access_pattern: Memory access pattern (string or enum)
            working_set_mb: Working set size in MB (for cache hit rate estimation)

        Returns:
            BandwidthResult with effective bandwidths and bottleneck
        """
        # Convert string to enum if needed
        if isinstance(access_pattern, str):
            access_pattern = AccessPattern(access_pattern)

        memory = config.memory

        # Estimate cache hit rates based on working set
        l2_hit_rate: Optional[float] = None
        l1_hit_rate: Optional[float] = None

        if working_set_mb is not None and memory.l2_cache and memory.l2_cache.capacity_gb:
            l2_capacity_mb = memory.l2_cache.capacity_gb * 1024
            if working_set_mb < l2_capacity_mb * 0.8:
                l2_hit_rate = 0.85
            elif working_set_mb < l2_capacity_mb * 2:
                l2_hit_rate = 0.60
            else:
                l2_hit_rate = 0.30

        if working_set_mb is not None and memory.l1_cache and memory.l1_cache.capacity_gb:
            l1_capacity_mb = memory.l1_cache.capacity_gb * 1024
            if working_set_mb < l1_capacity_mb * 0.8:
                l1_hit_rate = 0.90
            else:
                l1_hit_rate = 0.50

        # Calculate effective bandwidths
        hbm_bw = self._calculate_effective_bandwidth(memory.hbm, access_pattern)
        l2_bw = None
        l1_bw = None

        if memory.l2_cache:
            l2_bw = self._calculate_effective_bandwidth(
                memory.l2_cache, access_pattern, l2_hit_rate
            )
        if memory.l1_cache:
            l1_bw = self._calculate_effective_bandwidth(
                memory.l1_cache, access_pattern, l1_hit_rate
            )

        # Identify bottleneck
        bottleneck = "hbm"
        confidence = "High"

        if l1_bw and l1_bw < hbm_bw * 0.5:
            bottleneck = "l1"
            confidence = "Med" if l1_hit_rate and l1_hit_rate < 0.7 else "High"
        elif l2_bw and l2_bw < hbm_bw * 0.5:
            bottleneck = "l2"
            confidence = "Med" if l2_hit_rate and l2_hit_rate < 0.7 else "High"
        else:
            bottleneck = "hbm"
            confidence = "High"

        metrics: dict[str, Any] = {
            "effective_bandwidth_gbps": {
                "hbm": hbm_bw,
                "l2": l2_bw,
                "l1": l1_bw,
            },
            "hit_rates": {
                "l2": l2_hit_rate,
                "l1": l1_hit_rate,
            },
            "access_pattern": access_pattern.value,
            "working_set_mb": working_set_mb,
            "bottleneck": bottleneck,
            "bottleneck_confidence": confidence,
        }

        raw_result = self._make_result(config, metrics)

        return BandwidthResult(
            hbm_effective_gbps=hbm_bw,
            l2_effective_gbps=l2_bw,
            l1_effective_gbps=l1_bw,
            l2_hit_rate=l2_hit_rate,
            l1_hit_rate=l1_hit_rate,
            bottleneck_level=bottleneck,
            bottleneck_confidence=confidence,
            raw=raw_result,
        )
