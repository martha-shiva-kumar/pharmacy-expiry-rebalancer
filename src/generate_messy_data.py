"""Generate realistic messy multi-branch pharmacy POS CSV drops."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

AS_OF_DATE = date(2026, 12, 15)

BRANCHES = [
    {"branch_id": 1, "name": "Mulugu Main", "city": "Mulugu"},
    {"branch_id": 2, "name": "Hanamkonda Hub", "city": "Warangal"},
    {"branch_id": 3, "name": "Manthani Town", "city": "Peddapalli"},
    {"branch_id": 4, "name": "Kazipet Junction", "city": "Warangal"},
]

CANONICAL_CATALOG = [
    {
        "med_id": 101,
        "brand_name": "Dolo 650",
        "salt_composition": "Paracetamol 650mg",
        "unit_cost": 30.0,
        "messy_aliases": [
            "Dolo 650",
            "DOLO-650mg",
            "Paracetml 650",
            "Dolo 650 Tab",
        ],
    },
    {
        "med_id": 102,
        "brand_name": "Azithral 500",
        "salt_composition": "Azithromycin 500mg",
        "unit_cost": 115.0,
        "messy_aliases": [
            "Azithral 500",
            "Azithrl-500mg",
            "Azithromycin 500",
            "Azithral 500 Tab",
        ],
    },
    {
        "med_id": 103,
        "brand_name": "Pan-D",
        "salt_composition": "Pantoprazole 40mg Domperidone 30mg",
        "unit_cost": 195.0,
        "messy_aliases": [
            "Pan-D",
            "Pan D Cap",
            "Pantoprazole 40 Domperidone",
            "PAN-D 40mg",
        ],
    },
    {
        "med_id": 104,
        "brand_name": "Montair-LC",
        "salt_composition": "Montelukast 10mg Levocetirizine 5mg",
        "unit_cost": 210.0,
        "messy_aliases": [
            "Montair-LC",
            "Montair LC Tab",
            "Montelukast Levocetirizine",
        ],
    },
    {
        "med_id": 105,
        "brand_name": "Telma 40",
        "salt_composition": "Telmisartan 40mg",
        "unit_cost": 225.0,
        "messy_aliases": [
            "Telma 40",
            "Telma-40mg",
            "Telmisartan 40 Tab",
        ],
    },
    {
        "med_id": 106,
        "brand_name": "Shelcal 500",
        "salt_composition": "Calcium 500mg Vitamin D3",
        "unit_cost": 130.0,
        "messy_aliases": [
            "Shelcal 500",
            "Shelcal-500mg",
            "Calcium 500 Vit D3",
        ],
    },
]


def generate_dataset(output_dir: Path, seed: int = 42) -> dict[str, int]:
    """Write canonical catalog and messy branch CSV drops to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    pd.DataFrame(BRANCHES).to_csv(output_dir / "branches.csv", index=False)

    catalog_clean = [
        {
            "med_id": m["med_id"],
            "brand_name": m["brand_name"],
            "salt_composition": m["salt_composition"],
            "unit_cost": m["unit_cost"],
        }
        for m in CANONICAL_CATALOG
    ]
    (output_dir / "canonical_catalog.json").write_text(
        json.dumps(catalog_clean, indent=2),
        encoding="utf-8",
    )

    # 1. Generate 60 days of daily POS sales (30d baseline + 30d recent with hub drift)
    sales_rows: list[dict[str, object]] = []
    sale_id = 1
    for day_offset in range(60, 0, -1):
        sale_dt = AS_OF_DATE - timedelta(days=day_offset)
        is_recent = day_offset <= 30
        for branch in BRANCHES:
            b_id = int(branch["branch_id"])
            for med in CANONICAL_CATALOG:
                m_id = int(med["med_id"])
                aliases: list[str] = med["messy_aliases"]
                raw_name = str(rng.choice(aliases))

                # Urban hubs (2, 4) move faster; rural branches (1, 3) move slower
                base_rate = 1.2 if b_id in (1, 3) else 4.5
                # Inject seasonal demand drift on fever/respiratory SKUs at hubs
                if is_recent and b_id in (2, 4) and m_id in (101, 102, 104):
                    rate = base_rate * 2.4
                elif is_recent and b_id == 1 and m_id in (103, 105):
                    rate = 0.5
                else:
                    rate = base_rate

                qty = int(rng.poisson(lam=rate))
                sales_rows.append(
                    {
                        "sale_id": sale_id,
                        "branch_id": b_id,
                        "raw_med_name": raw_name,
                        "qty_sold": qty,
                        "sale_date": sale_dt.isoformat(),
                    }
                )
                sale_id += 1

    # Inject realistic POS sales defects: spikes, negative qty, duplicates, bad SKU
    sales_rows[12]["qty_sold"] = -7
    sales_rows[45]["qty_sold"] = 9999
    sales_rows[180]["qty_sold"] = 4500
    sales_rows[210]["raw_med_name"] = "MISC_UNLISTED_SYRUP_XYZ"
    sales_rows.append(dict(sales_rows[20]))  # exact duplicate sale_id

    pd.DataFrame(sales_rows).to_csv(output_dir / "raw_sales.csv", index=False)

    # 2. Generate branch inventory batches (with expiring surplus at slower branches)
    batch_rows: list[dict[str, object]] = []
    batch_id = 1001
    for branch in BRANCHES:
        b_id = int(branch["branch_id"])
        for med in CANONICAL_CATALOG:
            aliases = med["messy_aliases"]
            raw_name = str(rng.choice(aliases))
            cost = float(med["unit_cost"])

            if b_id in (1, 3):
                qty = int(rng.integers(140, 280))
                exp_days = int(rng.integers(18, 52))
            else:
                qty = int(rng.integers(25, 70))
                exp_days = int(rng.integers(120, 300))

            batch_rows.append(
                {
                    "batch_id": batch_id,
                    "branch_id": b_id,
                    "raw_med_name": raw_name,
                    "qty_on_hand": qty,
                    "unit_cost": cost,
                    "expiry_date": (AS_OF_DATE + timedelta(days=exp_days)).isoformat(),
                }
            )
            batch_id += 1

    # Inject realistic inventory defects
    batch_rows.extend(
        [
            {
                "batch_id": 9901,
                "branch_id": 1,
                "raw_med_name": "DOLO-650mg",
                "qty_on_hand": -20,
                "unit_cost": 30.0,
                "expiry_date": "2027-01-20",
            },
            {
                "batch_id": 9902,
                "branch_id": 3,
                "raw_med_name": "Pan D Cap",
                "qty_on_hand": 80,
                "unit_cost": 195.0,
                "expiry_date": "32/13/2026",
            },
            {
                "batch_id": 9903,
                "branch_id": 2,
                "raw_med_name": "UNKNOWN_COUNTER_ITEM_99",
                "qty_on_hand": 50,
                "unit_cost": 100.0,
                "expiry_date": "2027-02-01",
            },
            {
                "batch_id": 9904,
                "branch_id": 1,
                "raw_med_name": "Telma-40mg",
                "qty_on_hand": 60,
                "unit_cost": None,
                "expiry_date": "2027-01-25",
            },
        ]
    )

    pd.DataFrame(batch_rows).to_csv(output_dir / "raw_inventory.csv", index=False)

    return {
        "branches": len(BRANCHES),
        "catalog": len(catalog_clean),
        "raw_sales": len(sales_rows),
        "raw_batches": len(batch_rows),
    }


if __name__ == "__main__":
    counts = generate_dataset(Path("data"))
    print("Generated messy pharmacy drops:", json.dumps(counts, indent=2))