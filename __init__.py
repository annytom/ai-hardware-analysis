"""AI Hardware System Analysis Framework.

A structured framework for analyzing AI hardware systems (GPUs, TPUs, custom accelerators)
across five dimensions: compute, memory, interconnect, physical, and software.
"""

__version__ = "1.0.0"

from .analyzers import (
    AnalysisResult,
    BandwidthModel,
    BandwidthResult,
    InterconnectResult,
    InterconnectSimulator,
    RooflineAnalyzer,
    RooflineResult,
    TDPCalculator,
    TDPResult,
)
from .calibration import (
    BenchmarkResult,
    GroundTruthDB,
    ValidationResult,
    calibrate_analyzer,
)
from .configs import (
    ChipConfig,
    ComputeConfig,
    ConfidenceLevel,
    ConfigMetadata,
    CoolingType,
    InterconnectConfig,
    MemoryConfig,
    MemoryLevel,
    PhysicalConfig,
    SoftwareConfig,
    Source,
    TopologyType,
    TrafficPattern,
    UncertainValue,
    load_config,
    save_config,
)
from .reports import (
    AnalysisReport,
    ReportGenerator,
    ReportSection,
)
from .visualization import (
    ChartPaths,
    VisualizationGenerator,
)

__all__ = [
    # Analyzers
    'AnalysisResult',
    'BandwidthModel',
    'BandwidthResult',
    'InterconnectResult',
    'InterconnectSimulator',
    'RooflineAnalyzer',
    'RooflineResult',
    'TDPCalculator',
    'TDPResult',
    # Calibration
    'BenchmarkResult',
    'GroundTruthDB',
    'ValidationResult',
    'calibrate_analyzer',
    # Configs
    'ChipConfig',
    'ComputeConfig',
    'ConfidenceLevel',
    'ConfigMetadata',
    'CoolingType',
    'InterconnectConfig',
    'MemoryConfig',
    'MemoryLevel',
    'PhysicalConfig',
    'SoftwareConfig',
    'Source',
    'TopologyType',
    'TrafficPattern',
    'UncertainValue',
    'load_config',
    'save_config',
    # Reports
    'AnalysisReport',
    'ReportGenerator',
    'ReportSection',
    # Visualization
    'ChartPaths',
    'VisualizationGenerator',
]