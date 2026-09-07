#!/usr/bin/env python3
"""
Strategy configuration management.
Handles loading and validating YAML and JSON configuration files anchored to PROJECT_ROOT.
"""

import json
from pathlib import Path
from typing import Any, Dict
import yaml

from vectorflow.core.paths import CONFIG_DIRECTORY, get_config_path

DEFAULT_CONFIG_TYPE = "auto"
SUPPORTED_FORMATS = ("yaml", "json")


def load_strategy_config(strategy_name: str, config_type: str = DEFAULT_CONFIG_TYPE) -> Dict[str, Any]:
    """Load strategy configuration from YAML or JSON file.

    Args:
        strategy_name: Name of the strategy (matches config filename)
        config_type: 'auto', 'yaml', or 'json'

    Returns:
        Dict containing strategy configuration

    Raises:
        FileNotFoundError: If config file doesn't exist
        ValueError: If config type is unsupported
    """
    config_path = get_config_path(strategy_name)

    if config_type != "auto" and config_type not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported config type: {config_type}. Use 'yaml' or 'json'.")

    suffix = config_path.suffix.lower()
    if suffix in [".yaml", ".yml"]:
        with open(config_path, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file)
            return config if isinstance(config, dict) else {}
    elif suffix == ".json":
        with open(config_path, "r", encoding="utf-8") as file:
            config = json.load(file)
            return config if isinstance(config, dict) else {}
    else:
        raise ValueError(f"Unrecognized configuration file extension: {suffix}")


def save_config(strategy_name: str, config: Dict[str, Any], format_type: str = "yaml") -> Path:
    """Save configuration to file in CONFIG_DIRECTORY.

    Args:
        strategy_name: Strategy name (determines filename)
        config: Configuration dictionary to save
        format_type: 'yaml' or 'json'

    Returns:
        Path to saved file

    Raises:
        ValueError: If format is not supported
    """
    if format_type not in SUPPORTED_FORMATS:
        raise ValueError(f"Format must be one of {SUPPORTED_FORMATS}")

    CONFIG_DIRECTORY.mkdir(parents=True, exist_ok=True)
    extension = ".yaml" if format_type == "yaml" else ".json"
    target_path = CONFIG_DIRECTORY / f"{strategy_name}{extension}"

    with open(target_path, "w", encoding="utf-8") as file:
        if format_type == "yaml":
            yaml.dump(config, file, default_flow_style=False, sort_keys=False)
        else:
            json.dump(config, file, indent=2)

    return target_path


def update_config_parameter(strategy_name: str, parameter: str, value: Any) -> None:
    """Update a single parameter in a strategy config file.

    Args:
        strategy_name: Strategy name
        parameter: Parameter name (supports nested keys with dots, e.g., 'parameters.fee')
        value: New value for the parameter
    """
    config = load_strategy_config(strategy_name)

    keys = parameter.split(".")
    cursor = config
    for key in keys[:-1]:
        if key not in cursor or not isinstance(cursor[key], dict):
            cursor[key] = {}
        cursor = cursor[key]

    cursor[keys[-1]] = value

    config_path = get_config_path(strategy_name)
    format_type = "json" if config_path.suffix == ".json" else "yaml"
    save_config(strategy_name, config, format_type=format_type)
