"""Production pipeline: fuzzy salt matching, POS hygiene, KS drift, and rebalancing."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.scratch_core import (
    cosine_top_k,
    detect_outliers_iqr,
    init_pharmacy_db,
    ks_two_sample_stat,
    query_expiring_rebalance_candidates,
)


class SaltVectorMatcher:
    """Pure-NumPy character 3-gram matcher powered by scratch_core.cosine_top_k."""

    def __init__(self, catalog: list[dict[str, Any]], threshold: float = 0.28) -> None:
        self.catalog = catalog
        self.threshold = threshold
        self._vocab: dict[str, int] = {}
        self._matrix = self._build_index(catalog)

    @staticmethod
    def _trigrams(text: str) -> list[str]:
        cleaned = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
        padded = f"  {cleaned}  "
        return [padded[i : i + 3] for i in range(max(0, len(padded) - 2))]

    def _build_index(self, catalog: list[dict[str, Any]]) -> np.ndarray:
        docs: list[list[str]] = []
        for item in catalog:
            text = f"{item['brand_name']} {item['salt_composition']}"
            grams = self._trigrams(text)
            docs.append(grams)
            for g in grams:
                if g not in self._vocab:
                    self._vocab[g] = len(self._vocab)

        matrix = np.zeros((len(docs), len(self._vocab)), dtype=np.float64)
        for row_idx, grams in enumerate(docs):
            for g in grams:
                matrix[row_idx, self._vocab[g]] += 1.0
        return matrix

    def _encode(self, raw_name: str) -> np.ndarray:
        vec = np.zeros(len(self._vocab), dtype=np.float64)
        for g in self._trigrams(raw_name):
            idx = self._vocab.get(g)
            if idx is not None:
                vec[idx] += 1.0
        return vec

    def match(self, raw_name: str) -> tuple[int | None, float]:
        """Return (canonical med_id, cosine_score) or (None, score) below threshold."""
        if not isinstance(raw_name, str) or not raw_name.strip():
            return None, 0.0
        query_vec = self._encode(raw_name)
        if np.linalg.norm(query_vec) == 0.0:
            return None, 0.0
        top_idx, top_scores = cosine_top_k(query_vec, self._matrix, k=1)
        score = float(top_scores[0])
        if score < self.threshold:
            return None, round(score, 4)
        return int(self.catalog[int(top_idx[0])]["med_id"]), round(score, 4)


@dataclass
class AuditSummary:
    """Top-level telemetry comparing no-rebalance baseline vs. rebalanced plan."""

    as_of_date: str
    horizon_days: int
    total_raw_batches: int
    quarantined_batches: int
    total_raw_sales: int
    quarantined_sales: int
    baseline_expiry_loss_inr: float
    recovered_value_inr: float
    residual_expiry_loss_inr: float
    waste_reduction_pct: float
    transfer_orders_count: int
    drift_alerts_count: int
    runtime_ms: float


def _clean_batches(
    raw_df: pd.DataFrame,
    matcher: SaltVectorMatcher,
    catalog_costs: dict[int, float],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    clean_rows: list[dict[str, Any]] = []
    quarantine: list[dict[str, Any]] = []

    for row in raw_df.to_dict(orient="records"):
        med_id, score = matcher.match(str(row.get("raw_med_name", "")))
        if med_id is None:
            quarantine.append({**row, "reason": f"unmatched_sku (cos={score})"})
            continue

        qty = row.get("qty_on_hand")
        if pd.isna(qty) or int(qty) < 0:
            quarantine.append({**row, "reason": "negative_or_missing_qty"})
            continue

        parsed_exp = pd.to_datetime(
            row.get("expiry_date"), format="%Y-%m-%d", errors="coerce"
        )
        if pd.isna(parsed_exp):
            quarantine.append({**row, "reason": "invalid_expiry_date"})
            continue

        # Impute missing unit_cost from canonical catalog (zero cross-row leakage)
        unit_cost = row.get("unit_cost")
        cost_val = (
            catalog_costs[med_id]
            if pd.isna(unit_cost) or float(unit_cost) <= 0
            else float(unit_cost)
        )

        clean_rows.append(
            {
                "batch_id": int(row["batch_id"]),
                "branch_id": int(row["branch_id"]),
                "med_id": med_id,
                "qty_on_hand": int(qty),
                "unit_cost": cost_val,
                "expiry_date": parsed_exp.date().isoformat(),
                "match_score": score,
            }
        )

    return pd.DataFrame(clean_rows), quarantine


def _clean_sales(
    raw_df: pd.DataFrame,
    matcher: SaltVectorMatcher,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    quarantine: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    staged_rows: list[dict[str, Any]] = []

    for row in raw_df.to_dict(orient="records"):
        s_id = int(row["sale_id"])
        if s_id in seen_ids:
            quarantine.append({**row, "reason": "duplicate_sale_id"})
            continue
        seen_ids.add(s_id)

        med_id, score = matcher.match(str(row.get("raw_med_name", "")))
        if med_id is None:
            quarantine.append({**row, "reason": f"unmatched_sku (cos={score})"})
            continue

        qty = row.get("qty_sold")
        if pd.isna(qty) or int(qty) < 0:
            quarantine.append({**row, "reason": "negative_or_missing_qty"})
            continue

        parsed_dt = pd.to_datetime(
            row.get("sale_date"), format="%Y-%m-%d", errors="coerce"
        )
        if pd.isna(parsed_dt):
            quarantine.append({**row, "reason": "invalid_sale_date"})
            continue

        staged_rows.append(
            {
                "sale_id": s_id,
                "branch_id": int(row["branch_id"]),
                "med_id": med_id,
                "qty_sold": int(qty),
                "sale_date": parsed_dt.date().isoformat(),
            }
        )

    staged_df = pd.DataFrame(staged_rows)
    if staged_df.empty:
        return staged_df, quarantine

    # Flag fat-finger POS spikes per (branch_id, med_id) using scratch_core IQR detector
    keep_mask = np.ones(len(staged_df), dtype=bool)
    for _, grp in staged_df.groupby(["branch_id", "med_id"]):
        if len(grp) < 10:
            continue
        outlier_flags = detect_outliers_iqr(grp["qty_sold"].to_numpy(), factor=3.0)
        for idx, is_out in zip(grp.index, outlier_flags, strict=True):
            if is_out and int(staged_df.at[idx, "qty_sold"]) > 100:
                keep_mask[idx] = False
                quarantine.append(
                    {**staged_df.loc[idx].to_dict(), "reason": "pos_spike_outlier_iqr"}
                )

    return staged_df.loc[keep_mask].reset_index(drop=True), quarantine


def _detect_demand_drift(
    clean_sales: pd.DataFrame,
    as_of_date: str,
    branch_names: dict[int, str],
    med_names: dict[int, str],
    ks_threshold: float = 0.40,
) -> list[dict[str, Any]]:
    cutoff = date.fromisoformat(as_of_date)
    mid_date = (cutoff - timedelta(days=30)).isoformat()

    alerts: list[dict[str, Any]] = []
    for (b_id, m_id), grp in clean_sales.groupby(["branch_id", "med_id"]):
        prior = grp.loc[grp["sale_date"] < mid_date, "qty_sold"].to_numpy()
        recent = grp.loc[grp["sale_date"] >= mid_date, "qty_sold"].to_numpy()
        if prior.size < 10 or recent.size < 10:
            continue
        ks_stat = ks_two_sample_stat(prior, recent)
        if ks_stat >= ks_threshold:
            alerts.append(
                {
                    "branch_id": int(b_id),
                    "branch_name": branch_names[int(b_id)],
                    "med_id": int(m_id),
                    "brand_name": med_names[int(m_id)],
                    "prior_30d_mean": round(float(np.mean(prior)), 2),
                    "recent_30d_mean": round(float(np.mean(recent)), 2),
                    "ks_stat": round(ks_stat, 4),
                    "direction": "surge" if np.mean(recent) > np.mean(prior) else "drop",
                }
            )
    return sorted(alerts, key=lambda x: x["ks_stat"], reverse=True)


def run_rebalance_pipeline(
    data_dir: Path,
    db_path: Path,
    as_of_date: str = "2026-12-15",
    horizon_days: int = 60,
) -> dict[str, Any]:
    """Execute audit, 3NF SQLite ingestion, drift detection, and transfer planning."""
    t0 = time.perf_counter()

    branches_df = pd.read_csv(data_dir / "branches.csv")
    catalog = json.loads(
        (data_dir / "canonical_catalog.json").read_text(encoding="utf-8")
    )
    raw_batches = pd.read_csv(data_dir / "raw_inventory.csv")
    raw_sales = pd.read_csv(data_dir / "raw_sales.csv")

    branch_names = dict(zip(branches_df["branch_id"], branches_df["name"], strict=True))
    med_names = {int(m["med_id"]): str(m["brand_name"]) for m in catalog}
    catalog_costs = {int(m["med_id"]): float(m["unit_cost"]) for m in catalog}

    matcher = SaltVectorMatcher(catalog, threshold=0.28)
    clean_batches, batch_quarantine = _clean_batches(
        raw_batches, matcher, catalog_costs
    )
    clean_sales, sales_quarantine = _clean_sales(raw_sales, matcher)

    if db_path.exists():
        db_path.unlink()
    conn = init_pharmacy_db(str(db_path))

    conn.executemany(
        "INSERT INTO branches (branch_id, name, city) VALUES (?, ?, ?)",
        branches_df[["branch_id", "name", "city"]].itertuples(index=False, name=None),
    )
    conn.executemany(
        "INSERT INTO medicines (med_id, brand_name, salt_composition) VALUES (?, ?, ?)",
        [(m["med_id"], m["brand_name"], m["salt_composition"]) for m in catalog],
    )
    conn.executemany(
        "INSERT INTO batches "
        "(batch_id, branch_id, med_id, qty_on_hand, unit_cost, expiry_date) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        clean_batches[
            ["batch_id", "branch_id", "med_id", "qty_on_hand", "unit_cost", "expiry_date"]
        ].itertuples(index=False, name=None),
    )
    conn.executemany(
        "INSERT INTO sales (sale_id, branch_id, med_id, qty_sold, sale_date) "
        "VALUES (?, ?, ?, ?, ?)",
        clean_sales[["sale_id", "branch_id", "med_id", "qty_sold", "sale_date"]].itertuples(
            index=False, name=None
        ),
    )
    conn.commit()

    raw_plan = query_expiring_rebalance_candidates(
        conn, as_of_date=as_of_date, horizon_days=horizon_days
    )
    conn.close()

    batch_cost_lookup = dict(
        zip(clean_batches["batch_id"], clean_batches["unit_cost"], strict=True)
    )

    transfer_orders: list[dict[str, Any]] = []
    baseline_loss_inr = 0.0
    recovered_inr = 0.0

    for item in raw_plan:
        unit_cost = float(batch_cost_lookup[int(item["batch_id"])])
        surplus = int(item["surplus_qty"])
        # Cap transfer so destination branch absorbs stock before expiry
        absorbable = max(
            0,
            round(float(item["target_daily_sales"]) * int(item["days_to_expiry"]))
            - int(item["target_stock"]),
        )
        transfer_qty = min(surplus, absorbable)

        baseline_loss_inr += surplus * unit_cost
        if transfer_qty > 0:
            saved_val = round(transfer_qty * unit_cost, 2)
            recovered_inr += saved_val
            transfer_orders.append(
                {
                    "batch_id": int(item["batch_id"]),
                    "from_branch": branch_names[int(item["from_branch_id"])],
                    "to_branch": branch_names[int(item["to_branch_id"])],
                    "brand_name": str(item["brand_name"]),
                    "days_to_expiry": int(item["days_to_expiry"]),
                    "surplus_qty": surplus,
                    "transfer_qty": transfer_qty,
                    "unit_cost_inr": unit_cost,
                    "value_saved_inr": saved_val,
                }
            )

    drift_alerts = _detect_demand_drift(
        clean_sales, as_of_date, branch_names, med_names
    )
    residual_loss = max(0.0, baseline_loss_inr - recovered_inr)
    waste_reduction_pct = (
        round((recovered_inr / baseline_loss_inr) * 100.0, 2)
        if baseline_loss_inr > 0
        else 0.0
    )
    runtime_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    summary = AuditSummary(
        as_of_date=as_of_date,
        horizon_days=horizon_days,
        total_raw_batches=len(raw_batches),
        quarantined_batches=len(batch_quarantine),
        total_raw_sales=len(raw_sales),
        quarantined_sales=len(sales_quarantine),
        baseline_expiry_loss_inr=round(baseline_loss_inr, 2),
        recovered_value_inr=round(recovered_inr, 2),
        residual_expiry_loss_inr=round(residual_loss, 2),
        waste_reduction_pct=waste_reduction_pct,
        transfer_orders_count=len(transfer_orders),
        drift_alerts_count=len(drift_alerts),
        runtime_ms=runtime_ms,
    )

    report = {
        "summary": summary.__dict__,
        "transfer_orders": transfer_orders,
        "drift_alerts": drift_alerts,
        "quarantine": {
            "batches": batch_quarantine,
            "sales": sales_quarantine,
        },
    }

    (data_dir / "rebalance_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    pd.DataFrame(transfer_orders).to_csv(data_dir / "transfer_orders.csv", index=False)
    return report


if __name__ == "__main__":
    result = run_rebalance_pipeline(Path("data"), Path("data/pharmacy.db"))
    print("=== AUDIT SUMMARY ===")
    print(json.dumps(result["summary"], indent=2))
    print("\n=== TOP 5 TRANSFER ORDERS ===")
    print(json.dumps(result["transfer_orders"][:5], indent=2))
    print("\n=== TOP 3 KS DRIFT ALERTS ===")
    print(json.dumps(result["drift_alerts"][:3], indent=2))