"""Generate 3-panel Matplotlib diagnostic chart from rebalance_report.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def generate_diagnostics_chart(
    report_path: Path = Path("data/rebalance_report.json"),
    output_path: Path = Path("assets/rebalance_diagnostics.png"),
) -> Path:
    """Render financial recovery, top transfer orders, and KS drift alerts to PNG."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    summary = report["summary"]
    orders = sorted(
        report["transfer_orders"],
        key=lambda x: x["value_saved_inr"],
        reverse=True,
    )[:6]
    alerts = report["drift_alerts"][:6]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=160)
    fig.patch.set_facecolor("white")

    # Panel 1: Financial Recovery Breakdown
    ax0 = axes[0]
    labels = ["Baseline\nExpiry Loss", "Recovered\nvia Transfers", "Residual\nLoss"]
    values = [
        summary["baseline_expiry_loss_inr"],
        summary["recovered_value_inr"],
        summary["residual_expiry_loss_inr"],
    ]
    colors = ["#D9534F", "#2E8B57", "#F0AD4E"]
    bars = ax0.bar(labels, values, color=colors, width=0.55)
    ax0.set_title(
        f"Financial Impact ({summary['waste_reduction_pct']}% Waste Cut)",
        fontsize=11,
        fontweight="bold",
    )
    ax0.set_ylabel("Value (INR)")
    ax0.grid(axis="y", linestyle="--", alpha=0.4)
    ax0.set_axisbelow(True)
    for bar, val in zip(bars, values, strict=True):
        ax0.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(values) * 0.02,
            f"₹{val:,.0f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax0.set_ylim(0, max(values) * 1.18 if max(values) > 0 else 100)

    # Panel 2: Top Transfer Orders by Value Saved
    ax1 = axes[1]
    if orders:
        order_labels = [
            f"{o['brand_name']}\n({o['from_branch'].split()[0]}→{o['to_branch'].split()[0]})"
            for o in reversed(orders)
        ]
        order_vals = [o["value_saved_inr"] for o in reversed(orders)]
        ax1.barh(order_labels, order_vals, color="#2B6CB0", height=0.6)
        for idx, val in enumerate(order_vals):
            ax1.text(
                val + max(order_vals) * 0.02,
                idx,
                f"₹{val:,.0f}",
                va="center",
                fontsize=8,
            )
        ax1.set_xlim(0, max(order_vals) * 1.25)
    ax1.set_title("Top Transfer Orders (INR Saved)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Recovered Value (INR)")
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    ax1.set_axisbelow(True)

    # Panel 3: Top KS Demand Drift Alerts
    ax2 = axes[2]
    if alerts:
        drift_labels = [
            f"{a['brand_name']}\n({a['branch_name'].split()[0]})"
            for a in reversed(alerts)
        ]
        drift_vals = [a["ks_stat"] for a in reversed(alerts)]
        drift_colors = [
            "#C53030" if a["direction"] == "surge" else "#3182CE"
            for a in reversed(alerts)
        ]
        ax2.barh(drift_labels, drift_vals, color=drift_colors, height=0.6)
        ax2.axvline(0.40, color="#4A5568", linestyle="--", linewidth=1.2, label="KS=0.40")
        for idx, val in enumerate(drift_vals):
            ax2.text(val + 0.02, idx, f"{val:.2f}", va="center", fontsize=8)
        ax2.set_xlim(0, 1.08)
        ax2.legend(loc="lower right", fontsize=8)
    ax2.set_title("30d Demand Drift (KS Stat)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Two-Sample KS Statistic")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.set_axisbelow(True)

    fig.suptitle(
        f"Multi-Branch Pharmacy Expiry Rebalancer — As of {summary['as_of_date']} "
        f"(Quarantined: {summary['quarantined_batches']} batches, "
        f"{summary['quarantined_sales']} sales)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


if __name__ == "__main__":
    saved = generate_diagnostics_chart()
    print(f"Saved diagnostic chart to {saved}")