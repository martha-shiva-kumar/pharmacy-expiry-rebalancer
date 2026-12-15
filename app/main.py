"""FastAPI service for Multi-Branch Pharmacy Dead-Stock & Expiry Rebalancer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.generate_messy_data import generate_dataset
from src.rebalancer import SaltVectorMatcher, run_rebalance_pipeline

DATA_DIR = Path("data")
DB_PATH = DATA_DIR / "pharmacy.db"

DASHBOARD_PATH = Path(__file__).resolve().parent / "static" / "index.html"

app = FastAPI(
    title="Pharmacy Expiry Rebalancer API",
    version="1.0.0",
    description=(
        "Multi-branch pharmacy POS hygiene, fuzzy salt matching, KS demand-drift "
        "detection, and 3NF SQLite dead-stock rebalancing."
    ),
)


class RebalanceRequest(BaseModel):
    as_of_date: str = Field(default="2026-12-15", pattern=r"^\d{4}-\d{2}-\d{2}$")
    horizon_days: int = Field(default=60, ge=7, le=180)
    regenerate_sample_data: bool = False


class SaltMatchRequest(BaseModel):
    raw_med_name: str = Field(..., min_length=1, max_length=120)
    threshold: float = Field(default=0.28, ge=0.0, le=1.0)


class SaltMatchResponse(BaseModel):
    raw_med_name: str
    matched: bool
    med_id: int | None
    brand_name: str | None
    salt_composition: str | None
    cosine_score: float


def _load_or_run_report() -> dict[str, Any]:
    report_path = DATA_DIR / "rebalance_report.json"
    if not report_path.exists():
        if not (DATA_DIR / "raw_inventory.csv").exists():
            generate_dataset(DATA_DIR)
        return run_rebalance_pipeline(DATA_DIR, DB_PATH)
    return json.loads(report_path.read_text(encoding="utf-8"))


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    """Serve the human-friendly pharmacy operations dashboard."""
    return FileResponse(DASHBOARD_PATH)


@app.get("/health")
def health() -> dict[str, Any]:
    """Service readiness check."""
    return {
        "status": "ok",
        "report_ready": (DATA_DIR / "rebalance_report.json").exists(),
        "db_ready": DB_PATH.exists(),
    }


@app.post("/rebalance/run")
def trigger_rebalance(req: RebalanceRequest) -> dict[str, Any]:
    """Run full ingestion, quarantine, drift audit, and SQL rebalance pipeline."""
    if req.regenerate_sample_data or not (DATA_DIR / "raw_inventory.csv").exists():
        generate_dataset(DATA_DIR)
    report = run_rebalance_pipeline(
        data_dir=DATA_DIR,
        db_path=DB_PATH,
        as_of_date=req.as_of_date,
        horizon_days=req.horizon_days,
    )
    return {
        "summary": report["summary"],
        "transfer_orders_preview": report["transfer_orders"][:5],
        "drift_alerts_preview": report["drift_alerts"][:5],
    }


@app.get("/rebalance/summary")
def get_summary() -> dict[str, Any]:
    """Return latest financial recovery and quarantine summary."""
    return _load_or_run_report()["summary"]


@app.get("/rebalance/orders")
def get_transfer_orders(min_value_inr: float = 0.0) -> dict[str, Any]:
    """Return recommended inter-branch transfers filtered by minimum INR saved."""
    orders = _load_or_run_report()["transfer_orders"]
    filtered = [o for o in orders if o["value_saved_inr"] >= min_value_inr]
    return {"count": len(filtered), "transfer_orders": filtered}


@app.get("/drift/alerts")
def get_drift_alerts(direction: str | None = None) -> dict[str, Any]:
    """Return 30-day Kolmogorov-Smirnov demand drift alerts."""
    alerts = _load_or_run_report()["drift_alerts"]
    if direction in {"surge", "drop"}:
        alerts = [a for a in alerts if a["direction"] == direction]
    return {"count": len(alerts), "drift_alerts": alerts}


@app.post("/match-salt", response_model=SaltMatchResponse)
def match_salt(req: SaltMatchRequest) -> SaltMatchResponse:
    """Resolve a messy branch SKU string against the canonical medicine catalog."""
    catalog_path = DATA_DIR / "canonical_catalog.json"
    if not catalog_path.exists():
        generate_dataset(DATA_DIR)
    if not catalog_path.exists():
        raise HTTPException(status_code=500, detail="Canonical catalog unavailable.")

    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    matcher = SaltVectorMatcher(catalog, threshold=req.threshold)
    med_id, score = matcher.match(req.raw_med_name)

    matched_item = next((m for m in catalog if int(m["med_id"]) == med_id), None)
    return SaltMatchResponse(
        raw_med_name=req.raw_med_name,
        matched=matched_item is not None,
        med_id=med_id,
        brand_name=matched_item["brand_name"] if matched_item else None,
        salt_composition=matched_item["salt_composition"] if matched_item else None,
        cosine_score=score,
    )