from pathlib import Path

import src.data as data_module


def test_resolve_data_path_returns_existing_explicit_file(tmp_path: Path):
    data_path = tmp_path / "BTCUSDT_15m.csv"
    data_path.write_text("timestamp,open,high,low,close,volume\n", encoding="utf-8")

    resolved = data_module.resolve_data_path(
        {
            "symbol": "BTCUSDT",
            "timeframe": "15m",
            "data": str(data_path),
            "autodownload": {"market": "crypto"},
        },
        default_data_dir=tmp_path,
    )

    assert resolved == data_path


def test_resolve_data_path_autodownloads_crypto_when_present(
    tmp_path: Path, monkeypatch
):
    downloaded_path = tmp_path / "BTCUSDT_15m_2024-2025.csv"
    calls = {}

    def fake_download_crypto(**kwargs):
        calls.update(kwargs)
        downloaded_path.write_text(
            "timestamp,open,high,low,close,volume\n", encoding="utf-8"
        )
        return downloaded_path

    monkeypatch.setattr(data_module, "_download_crypto_data", fake_download_crypto)

    resolved = data_module.resolve_data_path(
        {
            "symbol": "BTCUSDT",
            "timeframe": "15m",
            "autodownload": {
                "days": 7,
                "exchange": "bybit",
            },
        },
        default_data_dir=tmp_path,
    )

    assert resolved == downloaded_path
    assert calls == {
        "symbol": "BTC/USDT",
        "timeframe": "15m",
        "days": 7,
        "exchange": "bybit",
        "output_dir": tmp_path,
    }


def test_resolve_data_path_autodownloads_forex_and_normalizes_timeframe(
    tmp_path: Path,
    monkeypatch,
):
    output_dir = tmp_path / "forex"
    downloaded_path = output_dir / "EURUSD_m15.csv"
    calls = {}

    def fake_download_forex(**kwargs):
        calls.update(kwargs)
        output_dir.mkdir(parents=True, exist_ok=True)
        downloaded_path.write_text(
            "timestamp,open,high,low,close,volume\n", encoding="utf-8"
        )
        return downloaded_path

    monkeypatch.setattr(data_module, "_download_forex_data", fake_download_forex)

    resolved = data_module.resolve_data_path(
        {
            "symbol": "EURUSD",
            "type": "forex",
            "timeframe": "15m",
            "data": str(output_dir / "custom_name.csv"),
            "autodownload": {"market": "forex"},
        },
        default_data_dir=tmp_path,
    )

    assert resolved == downloaded_path
    assert calls == {
        "symbol": "EURUSD",
        "timeframe": "m15",
        "days": 365,
        "output_dir": output_dir,
    }


def test_resolve_data_path_rejects_non_mapping_autodownload(tmp_path: Path):
    try:
        data_module.resolve_data_path(
            {
                "symbol": "BTCUSDT",
                "timeframe": "15m",
                "autodownload": True,
            },
            default_data_dir=tmp_path,
        )
    except ValueError as exc:
        assert "must be a mapping" in str(exc)
    else:
        raise AssertionError("Expected ValueError for non-mapping autodownload config")
