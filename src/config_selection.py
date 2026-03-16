"""Helpers for discovering and selecting strategy config files."""

from pathlib import Path
from typing import Callable


def display_config_path(config_path: Path, root: Path | None = None) -> str:
    """Return a user-friendly path, relative to root/cwd when possible."""
    base = (root or Path.cwd()).resolve()
    path = config_path.resolve()
    try:
        return path.relative_to(base).as_posix()
    except ValueError:
        return path.as_posix()


def discover_strategy_configs(config_dir: Path) -> list[Path]:
    """Discover YAML strategy configs under the given directory."""
    if not config_dir.exists():
        return []

    configs = {
        path.resolve()
        for pattern in ("*.yaml", "*.yml")
        for path in config_dir.rglob(pattern)
        if path.is_file()
    }
    return sorted(configs, key=lambda path: path.as_posix().lower())


def resolve_strategy_config(
    config_value: str | Path,
    config_dir: Path,
    configs: list[Path] | None = None,
) -> Path:
    """Resolve a config path from an explicit path or a discovered short name."""
    explicit_path = Path(config_value)
    if explicit_path.exists():
        return explicit_path.resolve()

    discovered = configs if configs is not None else discover_strategy_configs(config_dir)
    if not discovered:
        raise ValueError(f"No strategy configs found in {config_dir}.")

    token = str(config_value).strip().replace("\\", "/")
    if not token:
        raise ValueError("Config name cannot be empty.")

    config_root = config_dir.resolve()
    matches: list[Path] = []
    for path in discovered:
        relative_path = path.relative_to(config_root).as_posix()
        relative_no_suffix = relative_path.rsplit(".", 1)[0]
        known_names = {
            display_config_path(path),
            path.name,
            path.stem,
            relative_path,
            relative_no_suffix,
        }
        if token in known_names:
            matches.append(path)

    if len(matches) == 1:
        return matches[0]

    available = ", ".join(display_config_path(path) for path in discovered)
    if not matches:
        raise ValueError(f"Config '{config_value}' not found. Available configs: {available}")

    ambiguous = ", ".join(display_config_path(path) for path in matches)
    raise ValueError(f"Config '{config_value}' is ambiguous. Matches: {ambiguous}")


def prompt_for_strategy_config(
    configs: list[Path],
    input_func: Callable[[str], str] = input,
    output_func: Callable[[str], None] = print,
) -> Path | None:
    """Prompt the user to choose a strategy config from a numbered list."""
    if not configs:
        raise ValueError("No strategy configs available to select.")

    if len(configs) == 1:
        selected = configs[0]
        output_func(f"Auto-selected config: {display_config_path(selected)}")
        return selected

    output_func("Available strategy configs:")
    for index, path in enumerate(configs, start=1):
        output_func(f"  {index}. {display_config_path(path)}")

    while True:
        choice = input_func(f"Select config [1-{len(configs)}] or 'q' to quit: ").strip()
        if choice.lower() in {"q", "quit", "exit"}:
            return None
        if choice.isdigit():
            selected_index = int(choice)
            if 1 <= selected_index <= len(configs):
                return configs[selected_index - 1]
        output_func("Invalid selection. Enter a number from the list or 'q' to quit.")