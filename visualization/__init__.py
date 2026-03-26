"""Visualization module for generating analysis charts.

Generates roofline plots, bandwidth analysis charts, and comparison visualizations.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np

try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

if TYPE_CHECKING:
    from ..configs.models import ChipConfig
    from .bandwidth_model import BandwidthResult
    from .roofline_analysis import RooflineResult


@dataclass
class ChartPaths:
    """Paths to generated chart files."""
    roofline_plot: Path
    bandwidth_breakdown: Optional[Path] = None
    comparison_chart: Optional[Path] = None


class VisualizationGenerator:
    """Generate visualization charts from analysis results."""

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _check_matplotlib(self) -> None:
        """Ensure matplotlib is available."""
        if not MATPLOTLIB_AVAILABLE:
            raise ImportError(
                "matplotlib is required for visualization. "
                "Install with: pip install matplotlib"
            )

    def generate_roofline_plot(
        self,
        config: ChipConfig,
        roofline: RooflineResult,
        workload_intensity: Optional[np.ndarray] = None,
    ) -> Path:
        """Generate a roofline model plot.

        Args:
            config: Chip configuration
            roofline: Roofline analysis results
            workload_intensity: Optional array of arithmetic intensities to plot

        Returns:
            Path to the generated PNG file
        """
        self._check_matplotlib()

        fig, ax = plt.subplots(figsize=(10, 7))

        # Generate intensity range (log scale from 0.01 to 1000)
        if workload_intensity is None:
            intensity = np.logspace(-2, 3, 500)
        else:
            intensity = workload_intensity

        # Calculate roofline curve
        # Performance = min(peak_flops, bandwidth * intensity)
        peak_flops = roofline.max_fp16_tflops * 1e12  # Convert to FLOPS
        bandwidth = config.memory.hbm.bandwidth_gbps.expected * 1e9  # Convert to bytes/s

        memory_roof = (bandwidth * intensity) / 1e12  # TFLOPS
        compute_roof = np.full_like(intensity, roofline.max_fp16_tflops)

        roofline_curve = np.minimum(memory_roof, compute_roof)

        # Plot the roofline
        ax.loglog(intensity, roofline_curve, 'b-', linewidth=2, label='Roofline')

        # Plot ridge point
        ridge = roofline.ridge_point_fp16
        ax.axvline(x=ridge, color='r', linestyle='--', alpha=0.5, label=f'Ridge Point ({ridge:.3f})')

        # Mark memory-bound vs compute-bound regions
        ax.fill_between(
            intensity, 0, roofline_curve,
            where=(intensity < ridge),
            alpha=0.2, color='red', label='Memory Bound'
        )
        ax.fill_between(
            intensity, 0, roofline_curve,
            where=(intensity >= ridge),
            alpha=0.2, color='green', label='Compute Bound'
        )

        # Add peak performance line
        ax.axhline(
            y=roofline.max_fp16_tflops,
            color='green', linestyle=':', alpha=0.7,
            label=f'Peak FP16: {roofline.max_fp16_tflops:.0f} TFLOPS'
        )

        # Add memory bandwidth line
        mem_line = bandwidth / 1e12 * intensity
        ax.loglog(
            intensity, mem_line,
            'r:', alpha=0.7,
            label=f'HBM BW: {config.memory.hbm.bandwidth_gbps.expected/1e3:.1f} TB/s'
        )

        # Add sample workloads
        workloads = {
            'GEMM (N=4096)': (10, 'compute'),
            'Transformer FFN': (1, 'compute'),
            'Attention': (0.1, 'memory'),
            'Embedding': (0.05, 'memory'),
        }

        for name, (ai, bound_type) in workloads.items():
            perf = min(roofline.max_fp16_tflops, bandwidth * ai / 1e12 / 1e9)
            color = 'green' if bound_type == 'compute' else 'red'
            ax.scatter([ai], [perf], s=100, c=color, alpha=0.6, edgecolors='black')
            ax.annotate(name, (ai, perf), xytext=(5, 5), textcoords='offset points', fontsize=8)

        # Labels and formatting
        ax.set_xlabel('Arithmetic Intensity (FLOPs/byte)', fontsize=12)
        ax.set_ylabel('Performance (TFLOPS)', fontsize=12)
        ax.set_title(f'Roofline Model: {config.chip_name}', fontsize=14, fontweight='bold')
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0.01, 1000)
        ax.set_ylim(0.1, roofline.max_fp16_tflops * 1.2)

        # Add info box
        expected_efficiency = roofline.achievable_flops / roofline.max_fp16_tflops if roofline.max_fp16_tflops > 0 else 0
        info_text = (
            f"Peak FP16: {roofline.max_fp16_tflops:.0f} TFLOPS\n"
            f"HBM BW: {config.memory.hbm.bandwidth_gbps.expected/1e3:.1f} TB/s\n"
            f"Ridge Point: {ridge:.3f} FLOPs/byte\n"
            f"Expected Efficiency: {expected_efficiency*100:.1f}%"
        )
        ax.text(
            0.02, 0.98, info_text,
            transform=ax.transAxes,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
            fontsize=9
        )

        plt.tight_layout()

        output_path = self.output_dir / f"{config.chip_name.lower().replace(' ', '_')}_roofline.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        return output_path

    def generate_bandwidth_chart(
        self,
        config: ChipConfig,
        bandwidth: BandwidthResult,
    ) -> Path:
        """Generate bandwidth breakdown chart.

        Args:
            config: Chip configuration
            bandwidth: Bandwidth analysis results

        Returns:
            Path to the generated PNG file
        """
        self._check_matplotlib()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # Chart 1: Peak vs Effective Bandwidth
        categories = ['Peak', 'Sequential', 'Random', 'Strided']
        peak_bw = config.memory.hbm.bandwidth_gbps.expected

        values = [
            peak_bw,
            bandwidth.hbm_effective_gbps,
            bandwidth.hbm_effective_gbps * 0.4,  # Estimate for random
            bandwidth.hbm_effective_gbps * 0.7,  # Estimate for strided
        ]

        colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12']
        bars = ax1.bar(categories, values, color=colors, alpha=0.8, edgecolor='black')

        # Add efficiency labels
        for bar, val in zip(bars, values):
            height = bar.get_height()
            efficiency = (val / peak_bw) * 100
            ax1.text(
                bar.get_x() + bar.get_width()/2., height,
                f'{val/1e3:.1f} TB/s\n({efficiency:.0f}%)',
                ha='center', va='bottom', fontsize=9
            )

        ax1.set_ylabel('Bandwidth (GB/s)', fontsize=11)
        ax1.set_title(f'{config.chip_name}\nMemory Bandwidth by Access Pattern', fontsize=12, fontweight='bold')
        ax1.set_ylim(0, peak_bw * 1.2)
        ax1.grid(axis='y', alpha=0.3)

        # Chart 2: Bottleneck visualization
        bottleneck_data = {
            'HBM': bandwidth.hbm_effective_gbps,
            'L2': bandwidth.hbm_effective_gbps * 3,  # Estimate
            'L1': bandwidth.hbm_effective_gbps * 10,  # Estimate
        }

        levels = list(bottleneck_data.keys())
        bw_values = list(bottleneck_data.values())

        # Horizontal bar chart showing the bandwidth hierarchy
        y_pos = np.arange(len(levels))
        bars2 = ax2.barh(y_pos, bw_values, color=['#e74c3c', '#f39c12', '#2ecc71'], alpha=0.8)

        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(levels)
        ax2.set_xlabel('Effective Bandwidth (GB/s)', fontsize=11)
        ax2.set_title('Memory Hierarchy\nBandwidth Levels', fontsize=12, fontweight='bold')
        ax2.grid(axis='x', alpha=0.3)

        # Add bottleneck indicator
        bottleneck_idx = levels.index(bandwidth.bottleneck_level.upper())
        ax2.add_patch(plt.Rectangle(
            (0, bottleneck_idx - 0.4), max(bw_values) * 0.05, 0.8,
            facecolor='red', alpha=0.3
        ))
        ax2.text(
            max(bw_values) * 0.02, bottleneck_idx,
            '← Bottleneck', va='center', fontsize=9, color='red', fontweight='bold'
        )

        plt.tight_layout()

        output_path = self.output_dir / f"{config.chip_name.lower().replace(' ', '_')}_bandwidth.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        return output_path

    def generate_comparison_chart(
        self,
        configs: list[ChipConfig],
        rooflines: list[RooflineResult],
        metric: str = 'fp16',
    ) -> Path:
        """Generate comparison chart for multiple chips.

        Args:
            configs: List of chip configurations
            rooflines: List of roofline results
            metric: Metric to compare ('fp16', 'fp8', 'fp32')

        Returns:
            Path to the generated PNG file
        """
        self._check_matplotlib()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        chip_names = [c.chip_name for c in configs]
        x_pos = np.arange(len(chip_names))

        # Chart 1: Peak Performance Comparison
        if metric == 'fp16':
            peaks = [r.max_fp16_tflops for r in rooflines]
            title = 'FP16 Peak Performance'
            ylabel = 'TFLOPS (FP16)'
        elif metric == 'fp8':
            peaks = [r.max_fp8_tflops for r in rooflines]
            title = 'FP8 Peak Performance'
            ylabel = 'TFLOPS (FP8)'
        else:
            peaks = [r.max_fp32_tflops for r in rooflines]
            title = 'FP32 Peak Performance'
            ylabel = 'TFLOPS (FP32)'

        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(chip_names)))
        bars1 = ax1.bar(x_pos, peaks, color=colors, alpha=0.8, edgecolor='black')

        for bar, val in zip(bars1, peaks):
            height = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width()/2., height,
                f'{val:.0f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold'
            )

        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(chip_names, rotation=15, ha='right')
        ax1.set_ylabel(ylabel, fontsize=11)
        ax1.set_title(title, fontsize=13, fontweight='bold')
        ax1.grid(axis='y', alpha=0.3)

        # Chart 2: Ridge Point (Memory vs Compute Bound)
        ridge_points = [r.ridge_point_fp16 for r in rooflines]

        bars2 = ax2.bar(x_pos, ridge_points, color=colors, alpha=0.8, edgecolor='black')

        # Color-code by bound type
        for bar, ridge in zip(bars2, ridge_points):
            if ridge < 1.0:
                bar.set_color('#e74c3c')  # Memory bound (low ridge point)
                bar.set_alpha(0.7)
            else:
                bar.set_color('#2ecc71')  # Compute bound (high ridge point)
                bar.set_alpha(0.7)

        for bar, val in zip(bars2, ridge_points):
            height = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width()/2., height,
                f'{val:.3f}',
                ha='center', va='bottom', fontsize=10
            )

        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(chip_names, rotation=15, ha='right')
        ax2.set_ylabel('Ridge Point (FLOPs/byte)', fontsize=11)
        ax2.set_title('Ridge Point Comparison\n(Lower = More Memory Bound)', fontsize=13, fontweight='bold')
        ax2.axhline(y=1.0, color='r', linestyle='--', alpha=0.5, label='Balanced (1.0)')
        ax2.grid(axis='y', alpha=0.3)
        ax2.legend()

        plt.tight_layout()

        output_path = self.output_dir / f"comparison_{metric}.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        return output_path

    def generate_all(
        self,
        config: ChipConfig,
        roofline: RooflineResult,
        bandwidth: BandwidthResult,
    ) -> ChartPaths:
        """Generate all visualization charts.

        Args:
            config: Chip configuration
            roofline: Roofline analysis results
            bandwidth: Bandwidth analysis results

        Returns:
            ChartPaths with paths to all generated charts
        """
        roofline_path = self.generate_roofline_plot(config, roofline)
        bandwidth_path = self.generate_bandwidth_chart(config, bandwidth)

        return ChartPaths(
            roofline_plot=roofline_path,
            bandwidth_breakdown=bandwidth_path,
        )
