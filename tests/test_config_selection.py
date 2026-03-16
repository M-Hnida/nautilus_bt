from pathlib import Path

import pytest

from src.config_selection import (
    discover_strategy_configs,
    display_config_path,
    prompt_for_strategy_config,
    resolve_strategy_config,
)


def test_discover_strategy_configs_returns_sorted_yaml_files(tmp_path: Path):
    config_dir = tmp_path / "config" / "strategies"
    nested = config_dir / "crypto"
    nested.mkdir(parents=True)
    (config_dir / "zeta.yaml").write_text("strategy: {}\n", encoding="utf-8")
    (config_dir / "alpha.yml").write_text("strategy: {}\n", encoding="utf-8")
    (nested / "beta.yaml").write_text("strategy: {}\n", encoding="utf-8")
    (config_dir / "notes.txt").write_text("ignore\n", encoding="utf-8")

    discovered = discover_strategy_configs(config_dir)

    assert [path.name for path in discovered] == ["alpha.yml", "beta.yaml", "zeta.yaml"]


def test_resolve_strategy_config_accepts_short_name(tmp_path: Path):
    config_dir = tmp_path / "config" / "strategies"
    config_dir.mkdir(parents=True)
    squeeze = config_dir / "squeeze.yaml"
    squeeze.write_text("strategy: {}\n", encoding="utf-8")

    resolved = resolve_strategy_config("squeeze", config_dir)

    assert resolved == squeeze.resolve()


def test_resolve_strategy_config_rejects_ambiguous_name(tmp_path: Path):
    config_dir = tmp_path / "config" / "strategies"
    (config_dir / "forex").mkdir(parents=True)
    (config_dir / "crypto").mkdir(parents=True)
    (config_dir / "forex" / "mean_reversion.yaml").write_text("strategy: {}\n", encoding="utf-8")
    (config_dir / "crypto" / "mean_reversion.yaml").write_text("strategy: {}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="ambiguous"):
        resolve_strategy_config("mean_reversion", config_dir)


def test_prompt_for_strategy_config_reprompts_until_valid_choice(tmp_path: Path):
    config_dir = tmp_path / "config" / "strategies"
    config_dir.mkdir(parents=True)
    configs = [config_dir / "alpha.yaml", config_dir / "beta.yaml"]
    for config in configs:
        config.write_text("strategy: {}\n", encoding="utf-8")

    responses = iter(["x", "2"])
    outputs: list[str] = []

    selected = prompt_for_strategy_config(
        configs=[path.resolve() for path in configs],
        input_func=lambda _: next(responses),
        output_func=outputs.append,
    )

    assert selected == configs[1].resolve()
    assert any("Invalid selection" in output for output in outputs)


def test_display_config_path_returns_relative_path_when_possible(tmp_path: Path):
    config_path = tmp_path / "config" / "strategies" / "demo.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("strategy: {}\n", encoding="utf-8")

    displayed = display_config_path(config_path, root=tmp_path)

    assert displayed == "config/strategies/demo.yaml"