"""End-to-end tests for data hygiene, rebalancing invariants, chart output, and API."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

import app.main as api_module
from src.generate_messy_data import CANONICAL_CATALOG, generate_dataset
from src.rebalancer import SaltVectorMatcher, run_rebalance_pipeline
from src.visualize import generate_diagnostics_chart


def test_pipeline_quarantines_defects_and_preserves_accounting(tmp_path: Path) -> None:
    generate_dataset(tmp_path, seed=42)
    report = run_rebalance_pipeline(tmp_path, tmp_path / "pharmacy.db")
    summary = report["summary"]

    assert summary["quarantined_batches"] == 3
    assert summary["quarantined_sales"] == 5
    assert summary["transfer_orders_count"] > 0
    assert summary["drift_alerts_count"] > 0
    assert summary["waste_reduction_pct"] > 50.0
    assert (
        round(summary["recovered_value_inr"] + summary["residual_expiry_loss_inr"], 2)
        == summary["baseline_expiry_loss_inr"]
    )


def test_salt_matcher_resolves_typos_and_rejects_unlisted() -> None:
    matcher = SaltVectorMatcher(CANONICAL_CATALOG, threshold=0.28)
    med_id, score = matcher.match("Paracetml 650")
    assert med_id == 101
    assert score >= 0.28

    bad_id, bad_score = matcher.match("UNKNOWN_COUNTER_ITEM_99")
    assert bad_id is None
    assert bad_score < 0.28


def test_visualization_exports_valid_png(tmp_path: Path) -> None:
    generate_dataset(tmp_path, seed=42)
    run_rebalance_pipeline(tmp_path, tmp_path / "pharmacy.db")
    out_png = generate_diagnostics_chart(
        report_path=tmp_path / "rebalance_report.json",
        output_path=tmp_path / "diag.png",
    )
    assert out_png.exists()
    assert out_png.stat().st_size > 10_000


def test_fastapi_endpoints_end_to_end(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(api_module, "DATA_DIR", tmp_path)
    monkeypatch.setattr(api_module, "DB_PATH", tmp_path / "pharmacy.db")
    client = TestClient(api_module.app)

    run_resp = client.post(
        "/rebalance/run",
        json={"as_of_date": "2026-12-15", "horizon_days": 60, "regenerate_sample_data": True},
    )
    assert run_resp.status_code == 200
    assert run_resp.json()["summary"]["waste_reduction_pct"] > 50.0

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json() == {"status": "ok", "report_ready": True, "db_ready": True}

    orders_resp = client.get("/rebalance/orders", params={"min_value_inr": 10000})
    assert orders_resp.status_code == 200
    assert all(
        o["value_saved_inr"] >= 10000 for o in orders_resp.json()["transfer_orders"]
    )

    drift_resp = client.get("/drift/alerts", params={"direction": "surge"})
    assert drift_resp.status_code == 200
    assert drift_resp.json()["count"] > 0

    match_ok = client.post("/match-salt", json={"raw_med_name": "Azithrl-500mg"})
    assert match_ok.status_code == 200
    assert match_ok.json()["matched"] is True
    assert match_ok.json()["med_id"] == 102

    match_bad = client.post("/match-salt", json={"raw_med_name": "MISC_UNLISTED_SYRUP"})
    assert match_bad.status_code == 200
    assert match_bad.json()["matched"] is False