#!/usr/bin/env python3
"""CLI for AI Hardware Analysis Framework.

Usage:
    python -m ai_hardware_analysis.cli analyze <config.yaml> [options]
    python -m ai_hardware_analysis.cli example-config > h100.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import (
    BandwidthModel,
    ChipConfig,
    InterconnectSimulator,
    ReportGenerator,
    RooflineAnalyzer,
    TDPCalculator,
    load_config,
    save_config,
)
from .visualization import VisualizationGenerator
from .calibration import GroundTruthDB, calibrate_analyzer


def cmd_analyze(args: argparse.Namespace) -> int:
    """Run full analysis on a config file."""
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}", file=sys.stderr)
        return 1

    print(f"Loading config: {config_path}")
    config = load_config(config_path)
    print(f"Analyzing: {config.chip_name}")

    # Run analyzers
    print("Running roofline analysis...")
    roofline = RooflineAnalyzer().analyze(config)

    print("Running bandwidth model...")
    bandwidth = BandwidthModel().analyze(config)

    print("Running interconnect simulation...")
    interconnect = InterconnectSimulator().analyze(config)

    print("Running TDP calculation...")
    tdp = TDPCalculator().analyze(config)

    # Generate report
    print("Generating report...")
    generator = ReportGenerator(output_dir=args.output_dir)
    report_path = generator.generate_and_save(
        config=config,
        roofline=roofline,
        bandwidth=bandwidth,
        interconnect=interconnect,
        tdp=tdp,
    )

    print(f"\n✅ Report saved: {report_path}")
    print(f"   Metadata: {report_path.with_suffix('.json')}")

    # Generate visualizations if requested
    if args.visualize:
        print("\nGenerating visualizations...")
        try:
            viz = VisualizationGenerator(output_dir=args.output_dir)
            charts = viz.generate_all(config, roofline, bandwidth)
            print(f"   Roofline plot: {charts.roofline_plot}")
            print(f"   Bandwidth chart: {charts.bandwidth_breakdown}")
        except ImportError as e:
            print(f"   ⚠️  Visualization skipped: {e}")

    # Print summary
    print(f"\n--- Summary for {config.chip_name} ---")
    print(f"FP16 Peak: {roofline.max_fp16_tflops:.0f} TFLOPS")
    print(f"Ridge Point: {roofline.ridge_point_fp16:.3f} FLOPs/byte")
    print(f"TDP: {tdp.tdp_watts:.0f}W")
    print(f"Bottleneck: {bandwidth.bottleneck_level} ({bandwidth.bottleneck_confidence} confidence)")

    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    """Run calibration against ground truth benchmarks."""
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}", file=sys.stderr)
        return 1

    print(f"Loading config: {config_path}")
    config = load_config(config_path)
    print(f"Calibrating: {config.chip_name}")

    # Run analyzers to get predictions
    print("\nRunning analyzers...")
    roofline = RooflineAnalyzer().analyze(config)
    bandwidth = BandwidthModel().analyze(config)
    tdp = TDPCalculator().analyze(config)

    # Prepare predictions
    predictions = {
        "peak_compute": roofline.max_fp16_tflops,
        "memory_bandwidth": bandwidth.hbm_effective_gbps,
        "power": tdp.tdp_watts,
    }

    # Calibrate against ground truth
    print("\nValidating against ground truth...")
    db = GroundTruthDB()
    results = calibrate_analyzer(
        config.chip_name,
        predictions,
        tolerance_pct=args.tolerance,
        db=db,
    )

    # Print results
    print(f"\n{'='*60}")
    print(f"Calibration Results for {config.chip_name}")
    print(f"{'='*60}")

    passed = 0
    failed = 0
    for result in results:
        status = "✅ PASS" if result.passed else "❌ FAIL"
        print(f"\n{status} {result.benchmark_name}")
        print(f"   Predicted: {result.predicted:.2f}")
        if result.measured > 0:
            print(f"   Measured:  {result.measured:.2f}")
            print(f"   Error:     {result.error_pct:.1f}% (tolerance: {result.tolerance:.1f}%)")
        else:
            print(f"   Measured:  [No ground truth data]")
        if result.notes:
            print(f"   Notes:     {result.notes}")

        if result.passed:
            passed += 1
        else:
            failed += 1

    print(f"\n{'='*60}")
    print(f"Summary: {passed} passed, {failed} failed")

    # Show available calibration data
    summary = db.get_calibration_summary()
    print(f"\nGround Truth Database:")
    print(f"   Total benchmarks: {summary['total_benchmarks']}")
    print(f"   Chips covered: {summary['chips_covered']}")
    print(f"   Sources: {', '.join(summary['sources'])}")

    return 0 if failed == 0 else 1


def cmd_example_config(args: argparse.Namespace) -> int:
    """Print an example H100-like configuration."""
    example = """# Example AI Hardware Configuration
# Based on NVIDIA H100 SXM5 specifications

schema_version: "1.0.0"
chip_name: "H100 SXM5"
chip_codename: "Hopper"

global_sources:
  - url: "https://www.nvidia.com/en-us/data-center/h100/"
    retrieved: "2026-03-26"
    confidence: "High"
    notes: "Official NVIDIA product page"

compute:
  peak_fp8_tflops:
    best: 4000
    expected: 3958
    worst: 3900
  peak_fp16_tflops:
    best: 1000
    expected: 989
    worst: 950
  peak_fp32_tflops:
    best: 520
    expected: 495
    worst: 450
  tensor_core_count: 132
  vector_unit_count: 132
  sm_count: 132
  base_clock_mhz:
    best: 1980
    expected: 1755
    worst: 1455

memory:
  hbm:
    name: "HBM3"
    capacity_gb: 80
    bandwidth_gbps:
      best: 3400
      expected: 3350
      worst: 3200
  coherence_protocol: "null"
  numa_domains: 1

interconnect:
  topology: "fat_tree"
  node_count: 8
  link_bw_gbps:
    best: 450
    expected: 400
    worst: 350
  link_latency_ns:
    best: 500
    expected: 600
    worst: 700
  traffic_pattern: "all_reduce"
  routing: "minimal"

physical:
  tdp_watts:
    best: 600
    expected: 700
    worst: 750
  process_node_nm: 4
  cooling: "liquid"
  package_type: "CoWoS"
  hbm_stacks: 5

software:
  programming_model:
    - "CUDA"
    - "Triton"
  communication_libs:
    - "NCCL"
  supports_mig: true
  supports_time_slicing: true
  proprietary_ecosystem: true
"""
    print(example)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="ai_hardware_analysis",
        description="AI Hardware System Analysis Framework",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # analyze command
    analyze_parser = subparsers.add_parser(
        "analyze",
        help="Run full analysis on a YAML config",
    )
    analyze_parser.add_argument(
        "config",
        help="Path to YAML configuration file",
    )
    analyze_parser.add_argument(
        "-o", "--output-dir",
        default="outputs",
        help="Output directory for reports (default: outputs)",
    )
    analyze_parser.add_argument(
        "-v", "--visualize",
        action="store_true",
        help="Generate visualization charts",
    )
    analyze_parser.set_defaults(func=cmd_analyze)

    # example-config command
    example_parser = subparsers.add_parser(
        "example-config",
        help="Print an example configuration file",
    )
    example_parser.set_defaults(func=cmd_example_config)

    # calibrate command
    calibrate_parser = subparsers.add_parser(
        "calibrate",
        help="Validate analysis against ground truth benchmarks",
    )
    calibrate_parser.add_argument(
        "config",
        help="Path to YAML configuration file",
    )
    calibrate_parser.add_argument(
        "-t", "--tolerance",
        type=float,
        default=10.0,
        help="Error tolerance percentage (default: 10%%)",
    )
    calibrate_parser.set_defaults(func=cmd_calibrate)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
