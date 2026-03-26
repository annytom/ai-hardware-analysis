"""Configuration models for AI Hardware Analysis Framework.

All configurations use Pydantic for validation and include:
- schema_version for backward compatibility
- Uncertainty ranges for key metrics
- Source attribution with confidence levels
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Any, List, Optional, Union

from pydantic import BaseModel, Field, field_validator


class ConfidenceLevel(str, Enum):
    """Confidence level for data sources."""
    HIGH = "High"      # Multiple independent sources confirm
    MED = "Med"        # Single authoritative source or industry consensus
    LOW = "Low"        # Leaked info, rumors, or educated guess


class Source(BaseModel):
    """Source attribution for a piece of data."""
    url: str = Field(..., description="Source URL or document reference")
    retrieved: date = Field(default_factory=date.today, description="Date information was retrieved")
    confidence: ConfidenceLevel = Field(..., description="Confidence in this source")
    notes: Optional[str] = Field(None, description="Additional context (page number, section, etc.)")


class UncertainValue(BaseModel):
    """A value with uncertainty bounds.

    Represents best/expected/worst case scenarios for hardware metrics.
    """
    best: float = Field(..., description="Best case (e.g., turbo frequency, ideal conditions)")
    expected: float = Field(..., description="Expected typical case")
    worst: float = Field(..., description="Worst case (e.g., thermal throttling)")
    sources: List[Source] = Field(default_factory=list)

    @field_validator('best', 'expected', 'worst')
    @classmethod
    def validate_positive(cls, v: float) -> float:
        if v < 0:
            raise ValueError("Value must be non-negative")
        return v


class ConfigMetadata(BaseModel):
    """Metadata for version control and reproducibility."""
    schema_version: str = Field(default="1.0.0", pattern=r"^\d+\.\d+\.\d+$")
    config_hash: Optional[str] = Field(None, description="SHA256 of canonicalized config (auto-generated)")
    created_at: date = Field(default_factory=date.today)
    analyzer_version: str = Field(default="1.0.0")

    class Config:
        frozen = True


class ComputeConfig(BaseModel):
    """Compute architecture configuration."""
    peak_fp8_tflops: UncertainValue = Field(..., description="Peak FP8 performance")
    peak_fp16_tflops: UncertainValue = Field(..., description="Peak FP16/bfloat16 performance")
    peak_fp32_tflops: UncertainValue = Field(..., description="Peak FP32 performance")
    peak_int8_tops: Optional[UncertainValue] = Field(None, description="Peak INT8 performance")

    # Compute unit composition
    tensor_core_count: int = Field(..., gt=0, description="Number of Tensor Cores")
    vector_unit_count: int = Field(..., gt=0, description="Number of vector units")
    sm_count: int = Field(..., gt=0, description="Number of SMs/streaming processors")

    # Clock domains
    base_clock_mhz: UncertainValue = Field(..., description="Base/boost/thermal-throttled frequencies")

    sources: List[Source] = Field(default_factory=list)


class MemoryLevel(BaseModel):
    """A single level in the memory hierarchy."""
    name: str = Field(..., description="E.g., 'HBM3', 'L2 Cache'")
    capacity_gb: Optional[float] = Field(None, ge=0)
    bandwidth_gbps: UncertainValue = Field(..., description="Read bandwidth (often asymmetric with write)")
    latency_ns: Optional[UncertainValue] = Field(None, description="Access latency")

    sources: List[Source] = Field(default_factory=list)


class MemoryConfig(BaseModel):
    """Memory hierarchy configuration."""
    hbm: MemoryLevel = Field(..., description="High-bandwidth memory")
    l2_cache: Optional[MemoryLevel] = Field(None, description="L2 cache per SM/GPC")
    l1_cache: Optional[MemoryLevel] = Field(None, description="L1/shared memory per SM")

    # Coherence and NUMA
    coherence_protocol: Optional[str] = Field(None, description="E.g., 'MESI', 'MOESI', custom")
    numa_domains: int = Field(default=1, ge=1, description="Number of NUMA domains")

    # Access patterns (for bandwidth modeling)
    sequential_efficiency: float = Field(default=0.9, ge=0, le=1)
    random_efficiency: float = Field(default=0.3, ge=0, le=1)

    sources: List[Source] = Field(default_factory=list)


class TopologyType(str, Enum):
    """Interconnect topology types."""
    MESH = "mesh"
    TORUS = "torus"
    FAT_TREE = "fat_tree"
    DRAGONFLY = "dragonfly"
    CUSTOM = "custom"


class TrafficPattern(str, Enum):
    """Traffic patterns for interconnect simulation."""
    ALL_REDUCE = "all_reduce"
    ALL_GATHER = "all_gather"
    ALL_TO_ALL = "all_to_all"
    NEAREST_NEIGHBOR = "nearest_neighbor"
    RANDOM = "random"


class InterconnectConfig(BaseModel):
    """Interconnect topology configuration."""
    topology: TopologyType = Field(..., description="Network topology type")
    node_count: int = Field(..., gt=0, le=100000, description="Number of nodes (chips/GPUs)")

    # Link characteristics (can be range for uncertainty)
    link_bw_gbps: UncertainValue = Field(..., description="Per-link bandwidth")
    link_latency_ns: UncertainValue = Field(..., description="Per-link propagation latency")

    # Topology-specific parameters
    radix: Optional[int] = Field(None, description="Switch radix (for fat-tree/dragonfly)")
    dimensions: Optional[int] = Field(None, ge=1, le=3, description="For mesh/torus")

    # Simulation parameters
    traffic_pattern: TrafficPattern = Field(default=TrafficPattern.ALL_REDUCE)
    routing: str = Field(default="minimal", pattern="^(minimal|adaptive)$")

    # Scale handling
    enable_sampling: bool = Field(default=True, description="Sample 10% nodes if >10K")
    monte_carlo_iterations: int = Field(default=1000, ge=100, le=10000)

    sources: List[Source] = Field(default_factory=list)


class CoolingType(str, Enum):
    """Cooling solutions."""
    AIR = "air"
    LIQUID = "liquid"
    IMMERSION = "immersion"
    CDU = "cdu"  # Coolant Distribution Unit


class PhysicalConfig(BaseModel):
    """Physical implementation (power/thermal/package)."""
    tdp_watts: UncertainValue = Field(..., description="Thermal Design Power")
    peak_power_watts: Optional[UncertainValue] = Field(None, description="Peak power draw")
    idle_power_watts: Optional[UncertainValue] = Field(None, description="Idle power draw")

    # Process technology
    process_node_nm: int = Field(..., gt=0, description="Process node (e.g., 4 for N4)")
    transistor_count_b: Optional[float] = Field(None, ge=0, description="Transistor count in billions")
    die_size_mm2: Optional[float] = Field(None, ge=0, description="Die area")

    # Cooling
    cooling: CoolingType = Field(default=CoolingType.LIQUID)
    coolant_temp_c: Optional[float] = Field(None, description="Inlet coolant temperature")

    # Package
    package_type: str = Field(default="CoWoS", description="E.g., CoWoS, EMIB, SoIC")
    hbm_stacks: int = Field(default=6, ge=0, description="Number of HBM stacks")

    sources: List[Source] = Field(default_factory=list)


class SoftwareConfig(BaseModel):
    """Software stack configuration."""
    programming_model: List[str] = Field(default_factory=list, description="E.g., ['CUDA', 'Triton']")
    communication_libs: List[str] = Field(default_factory=list, description="E.g., ['NCCL', 'UCX']")

    # Virtualization
    supports_mig: bool = Field(default=False, description="Multi-Instance GPU support")
    supports_time_slicing: bool = Field(default=False)
    max_partitions: int = Field(default=1, ge=1)

    # Ecosystem
    proprietary_ecosystem: bool = Field(default=True, description="Vendor-locked vs open")
    open_source_runtime: Optional[str] = Field(None, description="E.g., 'OpenGPU', 'ROCm'")

    sources: List[Source] = Field(default_factory=list)


class ChipConfig(BaseModel):
    """Complete chip configuration for analysis.

    This is the top-level configuration that gets validated and passed to analyzers.
    """
    metadata: ConfigMetadata = Field(default_factory=ConfigMetadata)

    chip_name: str = Field(..., min_length=1, description="Chip name (e.g., 'Vera Rubin')")
    chip_codename: Optional[str] = Field(None, description="Internal codename if known")

    compute: ComputeConfig
    memory: MemoryConfig
    interconnect: InterconnectConfig
    physical: PhysicalConfig
    software: SoftwareConfig = Field(default_factory=SoftwareConfig)

    # Global sources (applied to all subsystems unless overridden)
    global_sources: List[Source] = Field(default_factory=list)

    class Config:
        json_schema_extra = {
            "example": {
                "metadata": {"schema_version": "1.0.0"},
                "chip_name": "Vera Rubin",
                "compute": {
                    "peak_fp8_tflops": {"best": 4500, "expected": 4000, "worst": 3500},
                    "peak_fp16_tflops": {"best": 2250, "expected": 2000, "worst": 1750},
                    "peak_fp32_tflops": {"best": 1125, "expected": 1000, "worst": 875},
                    "tensor_core_count": 144,
                    "vector_unit_count": 144,
                    "sm_count": 144,
                    "base_clock_mhz": {"best": 2100, "expected": 1800, "worst": 1400}
                },
                "memory": {
                    "hbm": {
                        "name": "HBM3E",
                        "capacity_gb": 192,
                        "bandwidth_gbps": {"best": 5000, "expected": 4900, "worst": 4500}
                    }
                },
                "interconnect": {
                    "topology": "fat_tree",
                    "node_count": 8,
                    "link_bw_gbps": {"best": 400, "expected": 340, "worst": 300},
                    "link_latency_ns": {"best": 500, "expected": 800, "worst": 1200}
                },
                "physical": {
                    "tdp_watts": {"best": 600, "expected": 700, "worst": 800},
                    "process_node_nm": 4,
                    "cooling": "liquid"
                }
            }
        }
