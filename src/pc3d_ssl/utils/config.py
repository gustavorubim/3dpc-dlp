"""YAML config loading with CLI overrides."""

import argparse
import copy
from pathlib import Path

import yaml


def _deep_update(base: dict, override: dict) -> dict:
    """Recursively merge override into base dict."""
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def _parse_value(value_str: str):
    """Parse a CLI string value to the appropriate Python type."""
    if value_str.lower() == "true":
        return True
    if value_str.lower() == "false":
        return False
    if value_str.lower() == "none":
        return None
    try:
        return int(value_str)
    except ValueError:
        pass
    try:
        return float(value_str)
    except ValueError:
        pass
    return value_str


def _set_nested(config: dict, key_path: str, value) -> None:
    """Set a nested config value using dot-separated key path."""
    keys = key_path.split(".")
    d = config
    for k in keys[:-1]:
        if k not in d or not isinstance(d[k], dict):
            d[k] = {}
        d = d[k]
    d[keys[-1]] = value


def load_config(config_path: str | Path | None = None, args: list[str] | None = None) -> dict:
    """Load YAML config with CLI overrides.

    CLI overrides use dot notation: --ssl.lr=0.03 --data.num_points=2048

    Args:
        config_path: Path to YAML config file.
        args: CLI arguments to parse. If None, uses sys.argv.

    Returns:
        Merged configuration dict.
    """
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--config", type=str, default=None)
    known, unknown = parser.parse_known_args(args)

    path = config_path or known.config
    if path is None:
        return _apply_cli_overrides({}, unknown)

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path) as f:
        config = yaml.safe_load(f) or {}

    config = copy.deepcopy(config)
    return _apply_cli_overrides(config, unknown)


def _apply_cli_overrides(config: dict, cli_args: list[str]) -> dict:
    """Apply --key=value and --key value CLI overrides to config."""
    i = 0
    while i < len(cli_args):
        arg = cli_args[i]
        if not arg.startswith("--"):
            i += 1
            continue

        if "=" in arg:
            key, value = arg[2:].split("=", 1)
            _set_nested(config, key, _parse_value(value))
        elif i + 1 < len(cli_args) and not cli_args[i + 1].startswith("--"):
            key = arg[2:]
            value = cli_args[i + 1]
            _set_nested(config, key, _parse_value(value))
            i += 1
        else:
            # Flag without value, treat as True
            _set_nested(config, arg[2:], True)
        i += 1
    return config
