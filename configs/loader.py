"""YAML configuration loader with validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Union

import yaml

from .models import ChipConfig


def _canonicalize_for_hash(data: dict[str, Any]) -> str:
    """Create a canonical JSON representation for hashing.

    Sorts keys and removes None values to ensure consistent hashes.
    """
    def clean(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in sorted(obj.items()) if v is not None}
        if isinstance(obj, list):
            return [clean(item) for item in obj]
        return obj

    return json.dumps(clean(data), separators=(',', ':'), ensure_ascii=False)


def load_config(path: Union[str, Path]) -> ChipConfig:
    """Load and validate a YAML configuration file.

    Args:
        path: Path to YAML configuration file

    Returns:
        Validated ChipConfig instance with config_hash populated

    Raises:
        FileNotFoundError: If config file doesn't exist
        yaml.YAMLError: If YAML parsing fails
        ValidationError: If config fails Pydantic validation
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, 'r', encoding='utf-8') as f:
        raw_data = yaml.safe_load(f)

    if not isinstance(raw_data, dict):
        raise ValueError(f"Config must be a YAML mapping, got {type(raw_data).__name__}")

    # Compute hash before validation (to catch all input data)
    canonical = _canonicalize_for_hash(raw_data)
    config_hash = hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:16]

    # Inject hash into metadata if not present
    if 'metadata' not in raw_data:
        raw_data['metadata'] = {}
    raw_data['metadata']['config_hash'] = config_hash

    return ChipConfig.model_validate(raw_data)


def save_config(config: ChipConfig, path: Union[str, Path]) -> None:
    """Save a ChipConfig to YAML file.

    Args:
        config: Configuration to save
        path: Output path (parent directories created if needed)
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Pydantic v2 model_dump
    data = config.model_dump(mode='json', exclude_none=True)

    with open(path, 'w', encoding='utf-8') as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False, allow_unicode=True)
