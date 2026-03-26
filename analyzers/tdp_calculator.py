"""TDP and thermal calculator.

Estimates power consumption and cooling requirements.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..configs.models import ChipConfig, CoolingType
from .base import AnalysisResult, Analyzer


@dataclass(frozen=True)
class TDPResult:
    """Results from TDP analysis."""
    # Power estimates (W)
    tdp_watts: float
    peak_power_watts: float
    idle_power_watts: float

    # Power breakdown
    compute_power_watts: float
    memory_power_watts: float
    interconnect_power_watts: float

    # Thermal
    cooling_required_kw: float
    cooling_margin_percent: float

    # Uncertainty
    best_case_watts: float
    worst_case_watts: float

    # Raw result
    raw: AnalysisResult


class TDPCalculator(Analyzer[TDPResult]):
    """Analyzer for power and thermal estimation."""

    name = "tdp_calculator"

    # Power consumption factors (W per component)
    W_PER_TBPS_HBM = 3.0  # ~3W per TB/s of HBM bandwidth
    W_PER_GB_HBM = 0.5    # ~0.5W per GB of HBM capacity
    W_PER_NVLINK = 10.0   # ~10W per NVLink port

    def _estimate_compute_power(self, config: ChipConfig) -> float:
        """Estimate compute power based on SMs and frequency."""
        # Simplified model: power scales with active SMs and frequency
        sm_count = config.compute.sm_count
        freq_ghz = config.compute.base_clock_mhz.expected / 1000

        # Rough estimate: ~5W per SM at 1GHz (varies by process)
        base_w_per_sm = 5.0 * (4.0 / config.physical.process_node_nm)  # Scale by process
        return sm_count * base_w_per_sm * (freq_ghz ** 2)  # Power ~ f^2

    def _estimate_memory_power(self, config: ChipConfig) -> float:
        """Estimate HBM memory power."""
        hbm = config.memory.hbm
        if not hbm.capacity_gb or not hbm.bandwidth_gbps:
            return 0.0

        # HBM power = static (capacity) + dynamic (bandwidth)
        static = hbm.capacity_gb * self.W_PER_GB_HBM
        dynamic = (hbm.bandwidth_gbps.expected / 1000) * self.W_PER_TBPS_HBM
        return static + dynamic

    def _estimate_interconnect_power(self, config: ChipConfig) -> float:
        """Estimate interconnect power."""
        # Rough estimate based on NVLink-like links
        node_count = config.interconnect.node_count
        if node_count <= 1:
            return 0.0

        # Assume each node has links to multiple neighbors
        links_per_node = min(node_count - 1, 8)  # Cap at 8 links
        return node_count * links_per_node * self.W_PER_NVLINK

    def analyze(self, config: ChipConfig) -> TDPResult:
        """Run TDP analysis.

        Args:
            config: Chip configuration

        Returns:
            TDPResult with power estimates and cooling requirements
        """
        physical = config.physical

        # Calculate power breakdown
        compute_power = self._estimate_compute_power(config)
        memory_power = self._estimate_memory_power(config)
        interconnect_power = self._estimate_interconnect_power(config)

        total_power = compute_power + memory_power + interconnect_power

        # Apply process variation uncertainty
        best_case = total_power * 0.8  # 20% better than expected
        worst_case = total_power * 1.3  # 30% worse than expected

        # Cooling requirements
        cooling_kw = worst_case / 1000 * 1.2  # 20% safety margin
        cooling_margin = (cooling_kw * 1000 - total_power) / total_power * 100

        metrics: dict[str, Any] = {
            "power_breakdown_watts": {
                "compute": compute_power,
                "memory": memory_power,
                "interconnect": interconnect_power,
                "total": total_power,
            },
            "scenarios": {
                "best_case": best_case,
                "expected": total_power,
                "worst_case": worst_case,
            },
            "cooling": {
                "required_kw": cooling_kw,
                "safety_margin_percent": 20.0,
                "recommended_cdu_capacity_kw": round(cooling_kw * 1.5, 2),  # 50% headroom
            },
            "process_node": config.physical.process_node_nm,
        }

        raw_result = self._make_result(config, metrics)

        return TDPResult(
            tdp_watts=physical.tdp_watts.expected if physical.tdp_watts else total_power,
            peak_power_watts=worst_case,
            idle_power_watts=total_power * 0.3,  # Rough estimate
            compute_power_watts=compute_power,
            memory_power_watts=memory_power,
            interconnect_power_watts=interconnect_power,
            cooling_required_kw=cooling_kw,
            cooling_margin_percent=cooling_margin,
            best_case_watts=best_case,
            worst_case_watts=worst_case,
            raw=raw_result,
        )
