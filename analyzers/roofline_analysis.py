"""Roofline performance model analyzer.

Implements the classic roofline model (Williams et al., 2009):
- Performance = min(peak_flops, arithmetic_intensity * memory_bw)
- Ridge point = peak_flops / memory_bw (where compute-bound meets memory-bound)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from ..configs.models import ChipConfig, UncertainValue
from .base import AnalysisResult, Analyzer


@dataclass(frozen=True)
class RooflineResult:
    """Results from roofline analysis."""
    # Ridge points (arithmetic intensity where compute-bound -> memory-bound)
    ridge_point_fp8: float
    ridge_point_fp16: float
    ridge_point_fp32: float

    # Max achievable performance
    max_fp8_tflops: float
    max_fp16_tflops: float
    max_fp32_tflops: float

    # For a given workload intensity, what's the bottleneck?
    workload_bound: str  # "compute" or "memory"
    achievable_flops: float

    # Uncertainty ranges
    best_case_flops: float
    expected_flops: float
    worst_case_flops: float

    # Raw result for serialization
    raw: AnalysisResult


class RooflineAnalyzer(Analyzer[RooflineResult]):
    """Analyzer for roofline performance modeling."""

    name = "roofline"

    def _get_expected(self, uv: UncertainValue) -> float:
        """Extract expected value from UncertainValue."""
        return uv.expected

    def _calculate_ridge_point(
        self,
        peak_flops: UncertainValue,
        memory_bw: UncertainValue
    ) -> tuple[float, float, float]:
        """Calculate ridge point with uncertainty.

        Returns: (best, expected, worst) ridge points
        """
        # Ridge point = FLOPS / BW
        # Best case: max flops / min bw (highest ridge point)
        best = peak_flops.best / memory_bw.worst if memory_bw.worst > 0 else float('inf')
        expected = peak_flops.expected / memory_bw.expected if memory_bw.expected > 0 else float('inf')
        # Worst case: min flops / max bw (lowest ridge point)
        worst = peak_flops.worst / memory_bw.best if memory_bw.best > 0 else float('inf')
        return best, expected, worst

    def _calculate_achievable(
        self,
        arithmetic_intensity: float,
        peak_flops: UncertainValue,
        memory_bw: UncertainValue
    ) -> tuple[float, float, float, str]:
        """Calculate achievable FLOPS given workload intensity.

        Returns: (best, expected, worst, bottleneck_type)
        """
        # Memory-bound performance = AI * BW
        mem_bound_best = arithmetic_intensity * memory_bw.best
        mem_bound_exp = arithmetic_intensity * memory_bw.expected
        mem_bound_worst = arithmetic_intensity * memory_bw.worst

        # Take min of compute-bound and memory-bound
        best = min(peak_flops.best, mem_bound_best)
        expected = min(peak_flops.expected, mem_bound_exp)
        worst = min(peak_flops.worst, mem_bound_worst)

        # Determine bottleneck
        if expected >= peak_flops.expected * 0.95:
            bottleneck = "compute"
        else:
            bottleneck = "memory"

        return best, expected, worst, bottleneck

    def analyze(
        self,
        config: ChipConfig,
        workload_intensity: Optional[float] = None
    ) -> RooflineResult:
        """Run roofline analysis.

        Args:
            config: Chip configuration
            workload_intensity: Arithmetic intensity of target workload (FLOPs/byte)
                If None, defaults to ridge point of FP16

        Returns:
            RooflineResult with ridge points and achievable performance
        """
        compute = config.compute
        memory = config.memory

        # Get memory bandwidth (expected case)
        mem_bw = memory.hbm.bandwidth_gbps

        # Calculate ridge points for each precision
        ridge_fp8 = self._calculate_ridge_point(compute.peak_fp8_tflops, mem_bw)
        ridge_fp16 = self._calculate_ridge_point(compute.peak_fp16_tflops, mem_bw)
        ridge_fp32 = self._calculate_ridge_point(compute.peak_fp32_tflops, mem_bw)

        # Default workload intensity to FP16 ridge point
        if workload_intensity is None:
            workload_intensity = ridge_fp16[1]  # expected value

        # Calculate achievable performance at given intensity
        achievable_fp8 = self._calculate_achievable(
            workload_intensity, compute.peak_fp8_tflops, mem_bw
        )
        achievable_fp16 = self._calculate_achievable(
            workload_intensity, compute.peak_fp16_tflops, mem_bw
        )
        achievable_fp32 = self._calculate_achievable(
            workload_intensity, compute.peak_fp32_tflops, mem_bw
        )

        metrics: dict[str, Any] = {
            "ridge_point": {
                "fp8": {"best": ridge_fp8[0], "expected": ridge_fp8[1], "worst": ridge_fp8[2]},
                "fp16": {"best": ridge_fp16[0], "expected": ridge_fp16[1], "worst": ridge_fp16[2]},
                "fp32": {"best": ridge_fp32[0], "expected": ridge_fp32[1], "worst": ridge_fp32[2]},
            },
            "workload_intensity": workload_intensity,
            "achievable_performance": {
                "fp8_tflops": {"best": achievable_fp8[0], "expected": achievable_fp8[1], "worst": achievable_fp8[2]},
                "fp16_tflops": {"best": achievable_fp16[0], "expected": achievable_fp16[1], "worst": achievable_fp16[2]},
                "fp32_tflops": {"best": achievable_fp32[0], "expected": achievable_fp32[1], "worst": achievable_fp32[2]},
            },
            "bottleneck": achievable_fp16[3],  # Use FP16 as reference
        }

        raw_result = self._make_result(config, metrics)

        return RooflineResult(
            ridge_point_fp8=ridge_fp16[1],
            ridge_point_fp16=ridge_fp16[1],
            ridge_point_fp32=ridge_fp32[1],
            max_fp8_tflops=compute.peak_fp8_tflops.expected,
            max_fp16_tflops=compute.peak_fp16_tflops.expected,
            max_fp32_tflops=compute.peak_fp32_tflops.expected,
            workload_bound=achievable_fp16[3],
            achievable_flops=achievable_fp16[1],
            best_case_flops=achievable_fp16[0],
            expected_flops=achievable_fp16[1],
            worst_case_flops=achievable_fp16[2],
            raw=raw_result,
        )
