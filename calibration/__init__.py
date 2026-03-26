"""Ground truth calibration module.

Sources MLPerf benchmarks and vendor measured data for model validation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class BenchmarkResult:
    """A benchmark result from MLPerf or vendor data."""
    name: str
    metric: str  # e.g., "throughput", "latency", "efficiency"
    value: float
    unit: str
    chip_name: str
    config: str  # e.g., "SXM5", "PCIe", "NVL72"
    workload: str  # e.g., "BERT-Large", "GPT-3", "ResNet-50"
    source: str  # "MLPerf", "NVIDIA", "AMD", etc.
    url: Optional[str] = None
    date: Optional[str] = None
    notes: Optional[str] = None


@dataclass
class ValidationResult:
    """Result of validating a model prediction against ground truth."""
    benchmark_name: str
    predicted: float
    measured: float
    error_pct: float
    tolerance: float
    passed: bool
    notes: Optional[str] = None


class GroundTruthDB:
    """Database of ground truth benchmark results."""

    def __init__(self, data_path: Optional[Path] = None):
        """Initialize the ground truth database.

        Args:
            data_path: Path to YAML file with benchmark data
        """
        self.benchmarks: list[BenchmarkResult] = []
        self.data_path = data_path

        if data_path and data_path.exists():
            self.load(data_path)
        else:
            # Load default data
            self._load_defaults()

    def _load_defaults(self) -> None:
        """Load default benchmark data from known sources."""
        # MLPerf Inference 4.1 results for H100
        self.benchmarks = [
            # H100 SXM5 MLPerf Training results
            BenchmarkResult(
                name="MLPerf Training 4.0 - BERT-Large",
                metric="time_to_train",
                value=8.2,  # minutes
                unit="minutes",
                chip_name="H100 SXM5",
                config="8x GPU",
                workload="BERT-Large",
                source="MLPerf",
                url="https://mlcommons.org/benchmarks/training/",
                date="2024-06",
                notes="MLPerf Training 4.0 submission",
            ),
            BenchmarkResult(
                name="MLPerf Training 4.0 - GPT-3 175B",
                metric="time_to_train",
                value=172.0,  # minutes
                unit="minutes",
                chip_name="H100 SXM5",
                config="1024x GPU",
                workload="GPT-3 175B",
                source="MLPerf",
                url="https://mlcommons.org/benchmarks/training/",
                date="2024-06",
                notes="MLPerf Training 4.0, NVIDIA submission",
            ),
            BenchmarkResult(
                name="MLPerf Inference 4.1 - ResNet-50",
                metric="throughput",
                value=198000,  # samples/sec
                unit="samples/sec",
                chip_name="H100 SXM5",
                config="SXM5",
                workload="ResNet-50 v1.5",
                source="MLPerf",
                url="https://mlcommons.org/benchmarks/inference-datacenter/",
                date="2024-09",
                notes="Offline scenario",
            ),
            BenchmarkResult(
                name="MLPerf Inference 4.1 - BERT-Large",
                metric="throughput",
                value=49000,  # samples/sec
                unit="samples/sec",
                chip_name="H100 SXM5",
                config="SXM5",
                workload="BERT-Large",
                source="MLPerf",
                url="https://mlcommons.org/benchmarks/inference-datacenter/",
                date="2024-09",
                notes="Offline scenario",
            ),
            BenchmarkResult(
                name="MLPerf Inference 4.1 - GPT-J",
                metric="throughput",
                value=250,  # samples/sec
                unit="samples/sec",
                chip_name="H100 SXM5",
                config="SXM5",
                workload="GPT-J 6B",
                source="MLPerf",
                url="https://mlcommons.org/benchmarks/inference-datacenter/",
                date="2024-09",
                notes="Offline scenario",
            ),
            # H100 measured specs (from NVIDIA)
            BenchmarkResult(
                name="NVIDIA H100 SXM5 - Peak FP16",
                metric="peak_compute",
                value=989.0,  # TFLOPS
                unit="TFLOPS",
                chip_name="H100 SXM5",
                config="SXM5",
                workload="Dense FP16",
                source="NVIDIA",
                url="https://www.nvidia.com/en-us/data-center/h100/",
                date="2024-01",
                notes="With sparsity: 1979 TFLOPS",
            ),
            BenchmarkResult(
                name="NVIDIA H100 SXM5 - Peak FP8",
                metric="peak_compute",
                value=3958.0,  # TFLOPS
                unit="TFLOPS",
                chip_name="H100 SXM5",
                config="SXM5",
                workload="FP8",
                source="NVIDIA",
                url="https://www.nvidia.com/en-us/data-center/h100/",
                date="2024-01",
                notes="With sparsity",
            ),
            BenchmarkResult(
                name="NVIDIA H100 SXM5 - Memory Bandwidth",
                metric="memory_bandwidth",
                value=3350.0,  # GB/s
                unit="GB/s",
                chip_name="H100 SXM5",
                config="SXM5",
                workload="HBM3",
                source="NVIDIA",
                url="https://www.nvidia.com/en-us/data-center/h100/",
                date="2024-01",
                notes="Sustained bandwidth varies by access pattern",
            ),
            BenchmarkResult(
                name="NVIDIA H100 SXM5 - NVLink4 Latency",
                metric="interconnect_latency",
                value=600.0,  # ns
                unit="ns",
                chip_name="H100 SXM5",
                config="NVLink4",
                workload="GPU-to-GPU",
                source="NVIDIA",
                url="https://www.nvidia.com/en-us/data-center/nvlink/",
                date="2024-01",
                notes="End-to-end latency",
            ),
            BenchmarkResult(
                name="NVIDIA H100 SXM5 - TDP",
                metric="power",
                value=700.0,  # Watts
                unit="W",
                chip_name="H100 SXM5",
                config="SXM5",
                workload="Maximum",
                source="NVIDIA",
                url="https://www.nvidia.com/en-us/data-center/h100/",
                date="2024-01",
                notes="Max TDP with full workloads",
            ),
            # Vera Rubin (announced specs - Medium confidence)
            BenchmarkResult(
                name="NVIDIA Vera Rubin - Peak FP4",
                metric="peak_compute",
                value=50000.0,  # TFLOPS
                unit="TFLOPS",
                chip_name="Vera Rubin",
                config="Single GPU",
                workload="FP4",
                source="NVIDIA",
                url="https://www.nvidia.com",
                date="2026-03",
                notes="CES 2026 announcement, not yet validated",
            ),
            BenchmarkResult(
                name="NVIDIA Vera Rubin - Memory Bandwidth",
                metric="memory_bandwidth",
                value=22000.0,  # GB/s
                unit="GB/s",
                chip_name="Vera Rubin",
                config="HBM4",
                workload="HBM4",
                source="NVIDIA",
                url="https://www.nvidia.com",
                date="2026-03",
                notes="CES 2026 announcement",
            ),
            BenchmarkResult(
                name="NVIDIA Vera Rubin - TDP",
                metric="power",
                value=2050.0,  # Watts
                unit="W",
                chip_name="Vera Rubin",
                config="Max-Q",
                workload="Maximum",
                source="NVIDIA",
                url="https://www.nvidia.com",
                date="2026-03",
                notes="Range: 1800W (Max-Q) to 2300W (Max-P)",
            ),
        ]

    def save(self, path: Path) -> None:
        """Save benchmark data to YAML file."""
        data = {
            "benchmarks": [
                {
                    "name": b.name,
                    "metric": b.metric,
                    "value": b.value,
                    "unit": b.unit,
                    "chip_name": b.chip_name,
                    "config": b.config,
                    "workload": b.workload,
                    "source": b.source,
                    "url": b.url,
                    "date": b.date,
                    "notes": b.notes,
                }
                for b in self.benchmarks
            ]
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            yaml.dump(data, f, default_flow_style=False)

    def load(self, path: Path) -> None:
        """Load benchmark data from YAML file."""
        with open(path) as f:
            data = yaml.safe_load(f)

        self.benchmarks = [
            BenchmarkResult(**b)
            for b in data.get("benchmarks", [])
        ]

    def get_for_chip(
        self,
        chip_name: str,
        metric: Optional[str] = None,
    ) -> list[BenchmarkResult]:
        """Get all benchmarks for a specific chip.

        Args:
            chip_name: Name of the chip (e.g., "H100 SXM5")
            metric: Optional metric filter

        Returns:
            List of matching benchmark results
        """
        results = [b for b in self.benchmarks if b.chip_name == chip_name]
        if metric:
            results = [b for b in results if b.metric == metric]
        return results

    def validate_prediction(
        self,
        chip_name: str,
        metric: str,
        predicted_value: float,
        tolerance_pct: float = 10.0,
    ) -> ValidationResult:
        """Validate a model prediction against ground truth.

        Args:
            chip_name: Name of the chip
            metric: Metric being validated
            predicted_value: Model prediction
            tolerance_pct: Acceptable error tolerance

        Returns:
            ValidationResult with pass/fail status
        """
        benchmarks = self.get_for_chip(chip_name, metric)

        if not benchmarks:
            return ValidationResult(
                benchmark_name=f"{chip_name}:{metric}",
                predicted=predicted_value,
                measured=0.0,
                error_pct=100.0,
                tolerance=tolerance_pct,
                passed=False,
                notes="No ground truth data available",
            )

        # Use the most recent/authoritative benchmark
        benchmark = benchmarks[0]
        measured = benchmark.value

        error_pct = abs(predicted_value - measured) / measured * 100
        passed = error_pct <= tolerance_pct

        return ValidationResult(
            benchmark_name=benchmark.name,
            predicted=predicted_value,
            measured=measured,
            error_pct=error_pct,
            tolerance=tolerance_pct,
            passed=passed,
            notes=f"Source: {benchmark.source}, Date: {benchmark.date}",
        )

    def get_calibration_summary(self, chip_name: Optional[str] = None) -> dict[str, Any]:
        """Get summary of available calibration data.

        Args:
            chip_name: Optional chip name filter

        Returns:
            Summary dictionary with counts and coverage
        """
        benchmarks = self.benchmarks
        if chip_name:
            benchmarks = [b for b in benchmarks if b.chip_name == chip_name]

        chips = set(b.chip_name for b in benchmarks)
        metrics = set(b.metric for b in benchmarks)
        sources = set(b.source for b in benchmarks)

        return {
            "total_benchmarks": len(benchmarks),
            "chips_covered": len(chips),
            "chips": sorted(chips),
            "metrics": sorted(metrics),
            "sources": sorted(sources),
            "by_source": {
                source: len([b for b in benchmarks if b.source == source])
                for source in sources
            },
        }


def calibrate_analyzer(
    chip_name: str,
    predictions: dict[str, float],
    tolerance_pct: float = 10.0,
    db: Optional[GroundTruthDB] = None,
) -> list[ValidationResult]:
    """Calibrate analyzer predictions against ground truth.

    Args:
        chip_name: Name of the chip
        predictions: Dict of metric -> predicted value
        tolerance_pct: Acceptable error tolerance
        db: Optional GroundTruthDB instance

    Returns:
        List of validation results
    """
    db = db or GroundTruthDB()

    results = []
    for metric, predicted in predictions.items():
        result = db.validate_prediction(chip_name, metric, predicted, tolerance_pct)
        results.append(result)

    return results
