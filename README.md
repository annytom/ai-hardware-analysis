# AI Hardware Analysis Framework

A structured framework for analyzing AI hardware systems (GPUs, TPUs, custom accelerators) across five dimensions: compute, memory, interconnect, physical, and software.

## Features

- **Roofline Analysis**: Performance modeling and bottleneck identification
- **Bandwidth Modeling**: Memory hierarchy bandwidth analysis
- **Interconnect Simulation**: Multi-chip topology and communication modeling
- **TDP Calculation**: Power and thermal analysis
- **Calibration**: Validate against ground truth benchmarks
- **Visualization**: Generate charts and reports
- **CLI Tool**: Command-line interface for easy analysis

## Installation

```bash
# Clone the repository
git clone https://github.com/annytom/ai-hardware-analysis.git
cd ai-hardware-analysis

# Create virtual environment
uv venv
source .venv/bin/activate

# Install dependencies
uv pip install pydantic pyyaml numpy scipy

# Or install as a package
pip install -e .
```

## Quick Start

### 1. Generate Example Config

```bash
python -m ai_hardware_analysis.cli example-config > h100.yaml
```

### 2. Run Analysis

```bash
python -m ai_hardware_analysis.cli analyze h100.yaml
```

### 3. View Results

Analysis results will be saved to:
- `outputs/<chip_name>_analysis.md` - Markdown report
- `outputs/<chip_name>_analysis.json` - Structured data

## Configuration Format

Example configuration for NVIDIA H100:

```yaml
chip_name: "H100 SXM5"

compute:
  peak_flops_fp16: 989.0  # TFLOPS
  peak_flops_fp32: 495.0  # TFLOPS
  peak_flops_int8: 1979.0  # TOPS
  # ... more fields

memory:
  levels:
    - name: "HBM3"
      capacity_gb: 80
      bandwidth_gbps: 3350
      # ... more fields

interconnect:
  topology: "nvlink"
  bandwidth_gbps: 900
  # ... more fields

physical:
  tdp_w: 700
  process_node_nm: 4
  # ... more fields

software:
  supported_frameworks: ["PyTorch", "TensorFlow", "JAX"]
  # ... more fields
```

## Project Structure

```
ai_hardware_analysis/
├── analyzers/          # Core analysis modules
│   ├── bandwidth_model.py
│   ├── interconnect_simulator.py
│   ├── roofline_analyzer.py
│   └── tdp_calculator.py
├── configs/            # Configuration models and loader
│   ├── models.py
│   └── loader.py
├── calibration/        # Ground truth validation
│   └── ground_truth.py
├── reports/            # Report generation
│   └── generator.py
├── visualization/      # Chart generation
│   └── generator.py
├── cli.py             # Command-line interface
└── __init__.py        # Package exports
```

## CLI Commands

```bash
# Analyze a configuration file
python -m ai_hardware_analysis.cli analyze <config.yaml>

# Generate example configuration
python -m ai_hardware_analysis.cli example-config > example.yaml

# Calibrate against ground truth
python -m ai_hardware_analysis.cli calibrate --benchmarks benchmarks.yaml
```

## Supported Hardware

- NVIDIA: H100, A100, GH200, etc.
- AMD: MI300X, MI250X, etc.
- Intel: Gaudi2, Gaudi3, etc.
- Google: TPU v4, TPU v5p, etc.
- Custom accelerators

## Analysis Dimensions

1. **Compute**: Peak FLOPS, utilization modeling, arithmetic intensity
2. **Memory**: Capacity, bandwidth, hierarchy, cache behavior
3. **Interconnect**: Topology, bandwidth, latency, collective operations
4. **Physical**: Power, thermals, process node, die size
5. **Software**: Framework support, optimization libraries, compiler efficiency

## Development

```bash
# Run tests
pytest

# Run with coverage
pytest --cov=ai_hardware_analysis --cov-report=html

# Type checking
mypy ai_hardware_analysis

# Linting
ruff check ai_hardware_analysis
```

## License

MIT License - see [LICENSE](LICENSE) file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Acknowledgments

- Roofline model inspired by Williams et al.
- Inspired by real-world AI hardware evaluation methodologies
