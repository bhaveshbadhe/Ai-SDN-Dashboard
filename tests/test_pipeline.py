"""Tests for sdn_pipeline and the dashboard's figure building, using small synthetic captures."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dashboard  # noqa: E402
import sdn_pipeline as sp  # noqa: E402

HEADER = ["Timestamp", "Epoch", "Src", "Dst", "SrcPort", "DstPort", "Proto", "Length", "Info"]


def _capture(start, n, gap_s, src, base_port, length, proto="TCP"):
    ts = pd.Timestamp(start) + pd.to_timedelta(np.arange(n) * gap_s, unit="s")
    return pd.DataFrame({
        "Timestamp": ts.strftime("%Y-%m-%dT%H:%M:%S.%f"),
        "Epoch": ts.astype("int64") / 1e9,
        "Src": src, "Dst": "10.0.0.2",
        "SrcPort": base_port + np.arange(n), "DstPort": 80,
        "Proto": proto, "Length": length, "Info": "",
    })[HEADER]


@pytest.fixture
def data_dir(tmp_path):
    # Benign: slow traffic (5 packets/s). Malicious: a flood (2,000 packets/s).
    d = tmp_path / "Analysis" / "CSV"
    d.mkdir(parents=True)
    _capture("2025-01-01 10:00:00", 400, 0.2, "10.0.0.1", 40000, 60).to_csv(d / "benign_sample.csv", index=False)
    _capture("2025-01-01 10:05:00", 4000, 0.0005, "10.0.0.66", 1000, 54).to_csv(d / "malicious_sample.csv", index=False)
    return d


def test_columns_are_normalized(data_dir):
    df = sp.load_dataset(data_dir)
    for col in ("timestamp", "src_ip", "dst_ip", "protocol", "packet_size", "src_port", "dst_port", "label"):
        assert col in df.columns
    assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])
    assert set(df["label"]) == {"Benign", "Malicious"}


def test_data_dir_is_found_case_insensitively(data_dir, monkeypatch):
    monkeypatch.chdir(data_dir.parent.parent)
    assert sp.resolve_data_dir("analysis/csv").samefile(data_dir)


def test_missing_column_is_reported(tmp_path):
    bad = pd.DataFrame({"Timestamp": ["2025-01-01T00:00:00"], "Src": ["a"]})
    with pytest.raises(ValueError, match="missing required column"):
        sp.normalize_columns(bad)


def test_rate_features(data_dir):
    df = sp.load_dataset(data_dir)
    benign = df[df["label"] == "Benign"]
    flood = df[df["label"] == "Malicious"]
    assert benign["pkts_last_1s"].max() <= 6
    assert flood["pkts_last_1s"].median() > 1000
    assert flood["iat"].median() == pytest.approx(0.0005, abs=1e-4)


def test_features_exclude_time_and_addresses():
    for leaky in ("timestamp", "epoch", "src_ip", "dst_ip", "src_port", "dst_port"):
        assert leaky not in sp.FEATURES


def test_holdout_is_the_end_of_each_capture(data_dir):
    df = sp.load_dataset(data_dir)
    test = sp.is_test_row(df)
    assert test.mean() == pytest.approx(sp.TEST_FRACTION, abs=0.01)
    for _, g in df.assign(test=test).groupby("source_file"):
        assert g.loc[g["test"], "timestamp"].min() > g.loc[~g["test"], "timestamp"].max()


def test_train_predict_and_reload(data_dir, tmp_path):
    df = sp.load_dataset(data_dir)
    bundle = sp.train_model(df, n_estimators=20)
    assert bundle["metrics"]["accuracy"] > 0.95  # clean synthetic data is easy to separate
    path = sp.save_bundle(bundle, tmp_path / "m.joblib")
    reloaded = sp.load_bundle(path)
    scored = sp.predict(reloaded, df)
    assert scored["prob_malicious"].between(0, 1).all()
    assert set(scored["split"]) == {"train", "test"}


def test_old_model_files_are_ignored(tmp_path):
    import joblib

    joblib.dump({"features": ["Src", "Dst"]}, tmp_path / "old.joblib")
    assert sp.load_bundle(tmp_path / "old.joblib") is None
    assert sp.load_bundle(tmp_path / "absent.joblib") is None


def test_overlapping_capture_is_flagged(tmp_path):
    d = tmp_path / "csv"
    d.mkdir()
    # Benign capture that is itself a flood -> should be flagged.
    _capture("2025-01-01 10:00:00", 3000, 0.0005, "10.0.0.66", 1000, 54).to_csv(d / "benign.csv", index=False)
    _capture("2025-01-01 10:05:00", 3000, 0.0005, "10.0.0.66", 1000, 54).to_csv(d / "malicious.csv", index=False)
    warnings = sp.data_quality_warnings(sp.load_dataset(d))
    assert any("overlaps the attack" in w for w in warnings)


def test_dashboard_outputs_and_empty_filters(data_dir, tmp_path):
    df, bundle, _ = dashboard.prepare(data_dir, tmp_path / "m.joblib")
    figs, cards, table = dashboard.build_outputs(df, bundle)
    assert len(figs) == 8 and len(cards) == 6
    assert 0 < len(table) <= dashboard.TABLE_ROWS

    empty = dashboard.filter_frame(df, protocols=["NOPE"])
    figs, cards, table = dashboard.build_outputs(empty, bundle)
    assert len(figs) == 8 and table == []

    app = dashboard.create_app(df, bundle)
    assert app.title == "AI SDN Packet Dashboard"
