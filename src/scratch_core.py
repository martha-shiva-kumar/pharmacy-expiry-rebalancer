"""Core NumPy math, statistical drift/outlier detectors, and 3NF SQLite primitives."""

from __future__ import annotations

import sqlite3
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# 1. Linear Algebra: Vectorized Cosine Similarity
# ---------------------------------------------------------------------------
def cosine_top_k(
    query_vec: np.ndarray,
    matrix: np.ndarray,
    k: int = 3,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Return top-k row indices and cosine similarities without Python loops."""
    q = np.asarray(query_vec, dtype=np.float64).reshape(-1)
    m = np.asarray(matrix, dtype=np.float64)
    if m.ndim != 2 or m.shape[1] != q.shape[0]:
        raise ValueError(f"Shape mismatch: matrix {m.shape} vs query {q.shape}")

    q_norm = q / (np.linalg.norm(q) + eps)
    m_norms = m / (np.linalg.norm(m, axis=1, keepdims=True) + eps)
    scores = m_norms @ q_norm

    k = min(k, m.shape[0])
    top_idx = np.argsort(scores)[::-1][:k]
    return top_idx, scores[top_idx]


# ---------------------------------------------------------------------------
# 2. Statistics: Two-Sample KS Drift Test & IQR Outlier Detector
# ---------------------------------------------------------------------------
def ks_two_sample_stat(sample_a: np.ndarray, sample_b: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov statistic: sup_x |F_a(x) - F_b(x)|."""
    a = np.sort(np.asarray(sample_a, dtype=np.float64))
    b = np.sort(np.asarray(sample_b, dtype=np.float64))
    if a.size == 0 or b.size == 0:
        raise ValueError("Input samples must be non-empty.")

    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / a.size
    cdf_b = np.searchsorted(b, grid, side="right") / b.size
    return float(np.max(np.abs(cdf_a - cdf_b)))


def detect_outliers_iqr(values: np.ndarray, factor: float = 1.5) -> np.ndarray:
    """Return boolean mask where values fall outside [Q1 - factor*IQR, Q3 + factor*IQR]."""
    x = np.asarray(values, dtype=np.float64)
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    return (x < q1 - factor * iqr) | (x > q3 + factor * iqr)


# ---------------------------------------------------------------------------
# 3. Relational SQL (3NF Schema + Window-Function Rebalance Query)
# ---------------------------------------------------------------------------
PHARMACY_SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS branches (
    branch_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS medicines (
    med_id INTEGER PRIMARY KEY,
    brand_name TEXT NOT NULL,
    salt_composition TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS batches (
    batch_id INTEGER PRIMARY KEY,
    branch_id INTEGER NOT NULL,
    med_id INTEGER NOT NULL,
    qty_on_hand INTEGER NOT NULL CHECK (qty_on_hand >= 0),
    unit_cost REAL NOT NULL CHECK (unit_cost >= 0),
    expiry_date TEXT NOT NULL,
    FOREIGN KEY (branch_id) REFERENCES branches(branch_id),
    FOREIGN KEY (med_id) REFERENCES medicines(med_id)
);

CREATE TABLE IF NOT EXISTS sales (
    sale_id INTEGER PRIMARY KEY,
    branch_id INTEGER NOT NULL,
    med_id INTEGER NOT NULL,
    qty_sold INTEGER NOT NULL CHECK (qty_sold >= 0),
    sale_date TEXT NOT NULL,
    FOREIGN KEY (branch_id) REFERENCES branches(branch_id),
    FOREIGN KEY (med_id) REFERENCES medicines(med_id)
);

CREATE INDEX IF NOT EXISTS idx_batches_expiry ON batches(expiry_date, med_id);
CREATE INDEX IF NOT EXISTS idx_sales_branch_med_date ON sales(branch_id, med_id, sale_date);
"""

REBALANCE_QUERY_SQL = """
WITH branch_velocity AS (
    SELECT
        branch_id,
        med_id,
        SUM(qty_sold) / 30.0 AS avg_daily_sales
    FROM sales
    WHERE julianday(:as_of_date) - julianday(sale_date) BETWEEN 0 AND 30
    GROUP BY branch_id, med_id
),
branch_stock AS (
    SELECT
        branch_id,
        med_id,
        SUM(qty_on_hand) AS total_stock
    FROM batches
    WHERE julianday(expiry_date) > julianday(:as_of_date)
    GROUP BY branch_id, med_id
),
expiring_source AS (
    SELECT
        b.batch_id,
        b.branch_id AS from_branch_id,
        b.med_id,
        m.brand_name,
        b.qty_on_hand,
        CAST(julianday(b.expiry_date) - julianday(:as_of_date) AS INTEGER) AS days_to_expiry,
        COALESCE(v.avg_daily_sales, 0.0) AS src_daily_sales
    FROM batches b
    INNER JOIN medicines m ON b.med_id = m.med_id
    LEFT JOIN branch_velocity v
        ON b.branch_id = v.branch_id AND b.med_id = v.med_id
    WHERE (julianday(b.expiry_date) - julianday(:as_of_date)) BETWEEN 1 AND :horizon_days
      AND b.qty_on_hand >
          COALESCE(v.avg_daily_sales, 0.0) * (julianday(b.expiry_date) - julianday(:as_of_date))
),
ranked_targets AS (
    SELECT
        e.batch_id,
        e.from_branch_id,
        br_t.branch_id AS to_branch_id,
        e.med_id,
        e.brand_name,
        e.days_to_expiry,
        CAST(ROUND(e.qty_on_hand - (e.src_daily_sales * e.days_to_expiry)) AS INTEGER)
            AS surplus_qty,
        COALESCE(vt.avg_daily_sales, 0.0) AS target_daily_sales,
        COALESCE(st.total_stock, 0) AS target_stock,
        ROW_NUMBER() OVER (
            PARTITION BY e.batch_id
            ORDER BY COALESCE(vt.avg_daily_sales, 0.0) DESC, COALESCE(st.total_stock, 0) ASC
        ) AS rank_in_batch
    FROM expiring_source e
    INNER JOIN branches br_t ON br_t.branch_id != e.from_branch_id
    LEFT JOIN branch_velocity vt
        ON br_t.branch_id = vt.branch_id AND e.med_id = vt.med_id
    LEFT JOIN branch_stock st
        ON br_t.branch_id = st.branch_id AND e.med_id = st.med_id
    WHERE COALESCE(vt.avg_daily_sales, 0.0) > e.src_daily_sales
)
SELECT
    batch_id,
    from_branch_id,
    to_branch_id,
    med_id,
    brand_name,
    days_to_expiry,
    surplus_qty,
    ROUND(target_daily_sales, 2) AS target_daily_sales,
    target_stock
FROM ranked_targets
WHERE rank_in_batch = 1 AND surplus_qty > 0
ORDER BY days_to_expiry ASC, surplus_qty DESC;
"""


def init_pharmacy_db(db_path: str = ":memory:") -> sqlite3.Connection:
    """Create a 3NF SQLite connection with foreign-key enforcement enabled."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(PHARMACY_SCHEMA_SQL)
    return conn


def query_expiring_rebalance_candidates(
    conn: sqlite3.Connection,
    as_of_date: str,
    horizon_days: int = 60,
) -> list[dict[str, Any]]:
    """Find best destination branch for expiring dead-stock via SQL window functions."""
    cur = conn.execute(
        REBALANCE_QUERY_SQL,
        {"as_of_date": as_of_date, "horizon_days": horizon_days},
    )
    return [dict(row) for row in cur.fetchall()]