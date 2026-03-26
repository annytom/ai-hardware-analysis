"""Report generation for AI Hardware Analysis Framework.

Generates structured Markdown reports with:
- Executive summary
- Five-dimension analysis
- Comparison tables
- Visualizations (PNG charts)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from ..analyzers import (
    BandwidthResult,
    InterconnectResult,
    RooflineResult,
    TDPResult,
)
from ..configs import ChipConfig, ConfidenceLevel


@dataclass
class ReportSection:
    """A section of the report."""
    title: str
    content: str
    level: int = 2  # Markdown heading level


@dataclass
class AnalysisReport:
    """Complete analysis report."""
    chip_name: str
    generated_at: datetime = field(default_factory=datetime.now)
    sections: list[ReportSection] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_markdown(self) -> str:
        """Generate full Markdown document."""
        lines = [
            f"# AI Hardware Analysis: {self.chip_name}",
            "",
            f"*Generated: {self.generated_at.isoformat()}*",
            "",
            "---",
            "",
        ]

        for section in self.sections:
            heading = "#" * section.level
            lines.extend([
                f"{heading} {section.title}",
                "",
                section.content,
                "",
            ])

        return "\n".join(lines)

    def save(self, path: Path | str) -> None:
        """Save report to file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_markdown(), encoding="utf-8")


class ReportGenerator:
    """Generates analysis reports from chip configurations and analyzer results."""

    def __init__(self, output_dir: Path | str = "outputs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _generate_executive_summary(
        self,
        config: ChipConfig,
        roofline: RooflineResult | None,
        tdp: TDPResult | None,
    ) -> ReportSection:
        """Generate executive summary for decision makers (Arthur)."""
        content_lines = [
            f"**Chip:** {config.chip_name}",
            f"**Process:** {config.physical.process_node_nm}nm",
            "",
            "### Key Metrics",
            "",
        ]

        if roofline:
            content_lines.extend([
                f"| Metric | Value |",
                f"|--------|-------|",
                f"| FP16 Peak | {roofline.max_fp16_tflops:.0f} TFLOPS |",
                f"| Ridge Point | {roofline.ridge_point_fp16:.3f} FLOPs/byte |",
                f"| Workload Bound | {roofline.workload_bound} |",
                "",
            ])

        if tdp:
            content_lines.extend([
                f"| Power | {tdp.tdp_watts:.0f}W TDP |",
                f"| Cooling | {tdp.cooling_required_kw:.2f} kW required |",
                "",
            ])

        # Confidence summary
        high_conf = sum(1 for s in config.global_sources if s.confidence == ConfidenceLevel.HIGH)
        med_conf = sum(1 for s in config.global_sources if s.confidence == ConfidenceLevel.MED)
        low_conf = sum(1 for s in config.global_sources if s.confidence == ConfidenceLevel.LOW)

        content_lines.extend([
            "### Data Confidence",
            "",
            f"- High: {high_conf} sources",
            f"- Medium: {med_conf} sources",
            f"- Low: {low_conf} sources",
            "",
            "---",
            "",
        ])

        return ReportSection(
            title="Executive Summary",
            content="\n".join(content_lines),
            level=2,
        )

    def _generate_compute_section(
        self,
        config: ChipConfig,
        roofline: RooflineResult | None,
    ) -> ReportSection:
        """Generate compute architecture section."""
        compute = config.compute

        content_lines = [
            "### Compute Units",
            "",
            f"| Component | Count |",
            f"|-----------|-------|",
            f"| SMs | {compute.sm_count} |",
            f"| Tensor Cores | {compute.tensor_core_count} |",
            f"| Vector Units | {compute.vector_unit_count} |",
            "",
            "### Peak Performance",
            "",
            f"| Precision | Best | Expected | Worst |",
            f"|-----------|------|----------|-------|",
            f"| FP8 | {compute.peak_fp8_tflops.best:.0f} | {compute.peak_fp8_tflops.expected:.0f} | {compute.peak_fp8_tflops.worst:.0f} |",
            f"| FP16 | {compute.peak_fp16_tflops.best:.0f} | {compute.peak_fp16_tflops.expected:.0f} | {compute.peak_fp16_tflops.worst:.0f} |",
            f"| FP32 | {compute.peak_fp32_tflops.best:.0f} | {compute.peak_fp32_tflops.expected:.0f} | {compute.peak_fp32_tflops.worst:.0f} |",
            "",
        ]

        if roofline:
            content_lines.extend([
                "### Roofline Analysis",
                "",
                f"| Metric | Value |",
                f"|--------|-------|",
                f"| Ridge Point (FP16) | {roofline.ridge_point_fp16:.3f} |",
                f"| Achievable TFLOPS | {roofline.achievable_flops:.0f} |",
                f"| Bottleneck | {roofline.workload_bound} |",
                "",
                "*Ridge point is the arithmetic intensity where compute-bound transitions to memory-bound.*",
                "",
            ])

        return ReportSection(
            title="1. Compute Architecture",
            content="\n".join(content_lines),
            level=2,
        )

    def _generate_memory_section(
        self,
        config: ChipConfig,
        bandwidth: BandwidthResult | None,
    ) -> ReportSection:
        """Generate memory hierarchy section (for Ryan)."""
        memory = config.memory

        content_lines = [
            "### HBM Configuration",
            "",
            f"| Parameter | Value |",
            f"|-----------|-------|",
        ]

        if memory.hbm.capacity_gb:
            content_lines.append(f"| Capacity | {memory.hbm.capacity_gb} GB |")

        content_lines.extend([
            f"| Bandwidth (best) | {memory.hbm.bandwidth_gbps.best:.0f} GB/s |",
            f"| Bandwidth (expected) | {memory.hbm.bandwidth_gbps.expected:.0f} GB/s |",
            f"| Bandwidth (worst) | {memory.hbm.bandwidth_gbps.worst:.0f} GB/s |",
            "",
        ])

        if memory.l2_cache:
            content_lines.extend([
                "### Cache Hierarchy",
                "",
                f"| Level | Capacity | Bandwidth |",
                f"|-------|----------|-----------|",
            ])
            if memory.l2_cache.capacity_gb:
                content_lines.append(
                    f"| L2 | {memory.l2_cache.capacity_gb} GB | "
                    f"{memory.l2_cache.bandwidth_gbps.expected:.0f} GB/s |"
                )
            if memory.l1_cache and memory.l1_cache.capacity_gb:
                content_lines.append(
                    f"| L1 | {memory.l1_cache.capacity_gb * 1024} MB | "
                    f"{memory.l1_cache.bandwidth_gbps.expected:.0f} GB/s |"
                )
            content_lines.append("")

        if bandwidth:
            content_lines.extend([
                "### Effective Bandwidth Analysis",
                "",
                f"| Level | Effective BW | Hit Rate |",
                f"|-------|--------------|----------|",
                f"| HBM | {bandwidth.hbm_effective_gbps:.0f} GB/s | N/A |",
            ])
            if bandwidth.l2_effective_gbps:
                content_lines.append(
                    f"| L2 | {bandwidth.l2_effective_gbps:.0f} GB/s | "
                    f"{bandwidth.l2_hit_rate:.0%} |"
                )
            if bandwidth.l1_effective_gbps:
                content_lines.append(
                    f"| L1 | {bandwidth.l1_effective_gbps:.0f} GB/s | "
                    f"{bandwidth.l1_hit_rate:.0%} |"
                )
            content_lines.extend([
                "",
                f"**Bottleneck:** {bandwidth.bottleneck_level} (confidence: {bandwidth.bottleneck_confidence})",
                "",
            ])

        if memory.coherence_protocol:
            content_lines.extend([
                "### Coherence & NUMA",
                "",
                f"- Protocol: {memory.coherence_protocol}",
                f"- NUMA Domains: {memory.numa_domains}",
                "",
            ])

        return ReportSection(
            title="2. Memory Hierarchy",
            content="\n".join(content_lines),
            level=2,
        )

    def _generate_interconnect_section(
        self,
        config: ChipConfig,
        interconnect: InterconnectResult | None,
    ) -> ReportSection:
        """Generate interconnect topology section."""
        ic = config.interconnect

        content_lines = [
            "### Topology",
            "",
            f"| Parameter | Value |",
            f"|-----------|-------|",
            f"| Type | {ic.topology.value} |",
            f"| Node Count | {ic.node_count} |",
            f"| Link Bandwidth | {ic.link_bw_gbps.expected:.0f} GB/s |",
            f"| Link Latency | {ic.link_latency_ns.expected:.0f} ns |",
            f"| Traffic Pattern | {ic.traffic_pattern.value} |",
            f"| Routing | {ic.routing} |",
            "",
        ]

        if interconnect:
            content_lines.extend([
                "### Simulation Results",
                "",
                f"| Metric | Value |",
                f"|--------|-------|",
                f"| Avg Latency | {interconnect.latency_avg_ns:.0f} ns |",
                f"| P99 Latency | {interconnect.latency_p99_ns:.0f} ns |",
                f"| Max Utilization | {interconnect.max_link_utilization:.1%} |",
                f"| Congested Links | {interconnect.congested_links} |",
                "",
            ])

            if interconnect.validation_error_pct:
                content_lines.extend([
                    f"**Validation:** {interconnect.validation_error_pct:.1f}% error vs H100 reference",
                    "",
                ])

        return ReportSection(
            title="3. Interconnect Topology",
            content="\n".join(content_lines),
            level=2,
        )

    def _generate_physical_section(
        self,
        config: ChipConfig,
        tdp: TDPResult | None,
    ) -> ReportSection:
        """Generate physical implementation section."""
        phys = config.physical

        content_lines = [
            "### Power & Thermal",
            "",
            f"| Parameter | Best | Expected | Worst |",
            f"|-----------|------|----------|-------|",
            f"| TDP | {phys.tdp_watts.best:.0f}W | {phys.tdp_watts.expected:.0f}W | {phys.tdp_watts.worst:.0f}W |",
            "",
        ]

        if tdp:
            content_lines.extend([
                "### Power Breakdown (Estimated)",
                "",
                f"| Component | Power |",
                f"|-----------|-------|",
                f"| Compute | {tdp.compute_power_watts:.0f}W |",
                f"| Memory | {tdp.memory_power_watts:.0f}W |",
                f"| Interconnect | {tdp.interconnect_power_watts:.0f}W |",
                "",
                "### Cooling Requirements",
                "",
                f"| Parameter | Value |",
                f"|-----------|-------|",
                f"| Required Capacity | {tdp.cooling_required_kw:.2f} kW |",
                f"| Safety Margin | {tdp.cooling_margin_percent:.0f}% |",
                f"| Recommended CDU | {tdp.cooling_required_kw * 1.5:.2f} kW |",
                "",
            ])

        content_lines.extend([
            "### Package & Process",
            "",
            f"| Parameter | Value |",
            f"|-----------|-------|",
            f"| Process Node | {phys.process_node_nm}nm |",
            f"| Cooling Type | {phys.cooling.value} |",
            f"| Package | {phys.package_type} |",
            f"| HBM Stacks | {phys.hbm_stacks} |",
            "",
        ])

        if phys.die_size_mm2:
            content_lines.append(f"| Die Size | {phys.die_size_mm2} mm² |")
        if phys.transistor_count_b:
            content_lines.append(f"| Transistors | {phys.transistor_count_b:.1f}B |")

        content_lines.append("")

        return ReportSection(
            title="4. Physical Implementation",
            content="\n".join(content_lines),
            level=2,
        )

    def _generate_software_section(self, config: ChipConfig) -> ReportSection:
        """Generate software stack section."""
        sw = config.software

        content_lines = [
            "### Programming Models",
            "",
        ]

        if sw.programming_model:
            content_lines.append(
                "Supported: " + ", ".join(f"`{m}`" for m in sw.programming_model)
            )
        else:
            content_lines.append("*No specific models configured*")

        content_lines.extend([
            "",
            "### Communication Libraries",
            "",
        ])

        if sw.communication_libs:
            content_lines.append(
                "Supported: " + ", ".join(f"`{l}`" for l in sw.communication_libs)
            )
        else:
            content_lines.append("*No specific libraries configured*")

        content_lines.extend([
            "",
            "### Virtualization",
            "",
            f"| Feature | Support |",
            f"|---------|---------|",
            f"| MIG | {'Yes' if sw.supports_mig else 'No'} |",
            f"| Time Slicing | {'Yes' if sw.supports_time_slicing else 'No'} |",
            f"| Max Partitions | {sw.max_partitions} |",
            "",
            "### Ecosystem",
            "",
            f"- Lock-in: {'Proprietary' if sw.proprietary_ecosystem else 'Open'}",
        ])

        if sw.open_source_runtime:
            content_lines.append(f"- Open Runtime: {sw.open_source_runtime}")

        content_lines.append("")

        return ReportSection(
            title="5. Software Stack",
            content="\n".join(content_lines),
            level=2,
        )

    def _generate_sources_section(self, config: ChipConfig) -> ReportSection:
        """Generate data sources section."""
        all_sources = []
        all_sources.extend(config.global_sources)

        # Collect sources from subsystems
        for uv in [
            config.compute.peak_fp8_tflops,
            config.compute.peak_fp16_tflops,
            config.compute.peak_fp32_tflops,
        ]:
            all_sources.extend(uv.sources)

        all_sources.extend(config.memory.hbm.sources)
        all_sources.extend(config.physical.tdp_watts.sources)
        all_sources.extend(config.interconnect.link_bw_gbps.sources)

        if not all_sources:
            return ReportSection(
                title="Data Sources",
                content="*No sources recorded*",
                level=2,
            )

        content_lines = [
            "| Source | Date | Confidence | Notes |",
            "|--------|------|------------|-------|",
        ]

        for src in all_sources:
            notes = src.notes or ""
            content_lines.append(
                f"| [{src.url[:40]}...]({src.url}) | {src.retrieved} | {src.confidence.value} | {notes} |"
            )

        content_lines.extend([
            "",
            "---",
            "",
            "*Note: Confidence ratings expire after 6 months and should be revalidated.*",
            "",
        ])

        return ReportSection(
            title="Data Sources",
            content="\n".join(content_lines),
            level=2,
        )

    def generate(
        self,
        config: ChipConfig,
        roofline: RooflineResult | None = None,
        bandwidth: BandwidthResult | None = None,
        interconnect: InterconnectResult | None = None,
        tdp: TDPResult | None = None,
    ) -> AnalysisReport:
        """Generate complete analysis report.

        Args:
            config: Chip configuration
            roofline: Optional roofline analysis results
            bandwidth: Optional bandwidth analysis results
            interconnect: Optional interconnect simulation results
            tdp: Optional TDP analysis results

        Returns:
            AnalysisReport with all sections
        """
        sections = [
            self._generate_executive_summary(config, roofline, tdp),
            self._generate_compute_section(config, roofline),
            self._generate_memory_section(config, bandwidth),
            self._generate_interconnect_section(config, interconnect),
            self._generate_physical_section(config, tdp),
            self._generate_software_section(config),
            self._generate_sources_section(config),
        ]

        metadata = {
            "config_hash": config.metadata.config_hash,
            "schema_version": config.metadata.schema_version,
            "analyzers_run": [
                name for name, result in [
                    ("roofline", roofline),
                    ("bandwidth", bandwidth),
                    ("interconnect", interconnect),
                    ("tdp", tdp),
                ] if result is not None
            ],
        }

        return AnalysisReport(
            chip_name=config.chip_name,
            sections=sections,
            metadata=metadata,
        )

    def generate_and_save(
        self,
        config: ChipConfig,
        roofline: RooflineResult | None = None,
        bandwidth: BandwidthResult | None = None,
        interconnect: InterconnectResult | None = None,
        tdp: TDPResult | None = None,
        filename: str | None = None,
    ) -> Path:
        """Generate report and save to file.

        Args:
            config: Chip configuration
            roofline: Optional roofline results
            bandwidth: Optional bandwidth results
            interconnect: Optional interconnect results
            tdp: Optional TDP results
            filename: Optional filename (default: {chip_name}_analysis.md)

        Returns:
            Path to saved report
        """
        report = self.generate(config, roofline, bandwidth, interconnect, tdp)

        if filename is None:
            safe_name = config.chip_name.lower().replace(" ", "_")
            filename = f"{safe_name}_analysis.md"

        output_path = self.output_dir / filename
        report.save(output_path)

        # Also save metadata as JSON
        meta_path = output_path.with_suffix(".json")
        meta_path.write_text(
            json.dumps(report.metadata, indent=2, default=str),
            encoding="utf-8"
        )

        return output_path
