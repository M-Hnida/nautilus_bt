from pathlib import Path

# Project root directory (parent of vectorflow package)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Standard directory locations
CONFIG_DIRECTORY = PROJECT_ROOT / "config"
DATA_DIRECTORY = PROJECT_ROOT / "data"
PLOTS_DIRECTORY = PROJECT_ROOT / "plots"


def ensure_directories_exist() -> None:
    """Ensure standard project directories exist."""
    CONFIG_DIRECTORY.mkdir(parents=True, exist_ok=True)
    DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)
    PLOTS_DIRECTORY.mkdir(parents=True, exist_ok=True)


def get_config_path(strategy_name: str) -> Path:
    """
    Resolve configuration path for a strategy, checking .yaml and .yml extensions.
    Raises FileNotFoundError if not found.
    """
    for extension in [".yaml", ".yml", ".json"]:
        candidate_path = CONFIG_DIRECTORY / f"{strategy_name}{extension}"
        if candidate_path.is_file():
            return candidate_path

    raise FileNotFoundError(
        f"No configuration file found for strategy '{strategy_name}' in {CONFIG_DIRECTORY}"
    )


def get_data_path(filename: str) -> Path:
    """Resolve data file path within DATA_DIRECTORY or absolute path."""
    direct_path = Path(filename)
    if direct_path.is_absolute() and direct_path.exists():
        return direct_path

    repo_data_path = DATA_DIRECTORY / filename
    if repo_data_path.exists():
        return repo_data_path

    # Check relative to PROJECT_ROOT
    project_relative_path = PROJECT_ROOT / filename
    if project_relative_path.exists():
        return project_relative_path

    return repo_data_path
