# Multi-Branch Pharmacy Dead-Stock & Expiry Rebalancer

An operations-first data engineering & applied statistics system that ingests messy multi-branch pharmacy POS drops, unifies misspelled medicine names via pure-NumPy cosine similarity, quarantines corrupted records, detects 30-day demand drift using a two-sample Kolmogorov-Smirnov test, and computes inter-branch transfer orders through a 3NF SQLite ledger and FastAPI service.

![Rebalance Diagnostics](assets/rebalance_diagnostics.png)

## Architecture

```text
Messy Branch POS CSVs (Typos, Negative Qty, Fat-Finger Spikes, Bad Dates)
        │
        ▼
[1] Pure-NumPy 3-Gram Cosine Salt Matcher + IQR Outlier & Schema Quarantine
        │
        ▼
[2] 3NF SQLite Ledger (FK-Enforced: branches, medicines, batches, sales)
        │
        ├──► [3] SQL Window-Function Rebalancer (Capacity-Capped Transfer Orders)
        ├──► [4] Two-Sample KS Demand-Drift Auditor (Prior 30d vs. Recent 30d)
        └──► [5] FastAPI Service + Matplotlib Diagnostics + GitHub Actions CI

```

## Quickstart

```powershell
# 1. Install dependencies
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Generate sample POS data, run rebalance pipeline & export chart
.\.venv\Scripts\python.exe -m src.generate_messy_data
.\.venv\Scripts\python.exe -m src.rebalancer
.\.venv\Scripts\python.exe -m src.visualize

# 3. Start FastAPI server
#    - Live Operations Web Dashboard: [http://127.0.0.1:8000](http://127.0.0.1:8000)
#    - Developer Swagger API Docs:    [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```