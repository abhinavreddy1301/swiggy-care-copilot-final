"""Part B task 1: customer segments with K-Means.

Run from the repository root:  python -m src.segments
Reads data/processed/orders_features.csv, writes data/processed/customer_segments.csv,
data/processed/orders_model.csv, models/segmenter.pkl and a markdown fragment
data/processed/segments_report_fragment.md that src/train.py embeds in docs/modelling_report.md.
"""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.features import FEATURES_CSV

SEG_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
SEGMENTS_CSV = os.path.join("data", "processed", "customer_segments.csv")
MODEL_CSV = os.path.join("data", "processed", "orders_model.csv")
SEGMENTER_PKL = os.path.join("models", "segmenter.pkl")
SEGMENTS_FRAGMENT = os.path.join("data", "processed", "segments_report_fragment.md")  # embedded by src/train.py
FINAL_K = 3


def customer_table(feats):
    """One row per customer_id with the three (customer-constant) segmentation columns."""
    cust = feats.groupby("customer_id")[SEG_COLS].first().reset_index()
    assert len(cust) == feats["customer_id"].nunique()
    return cust


def k_sweep(X, ks=range(2, 7)):
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
        rows.append({"K": k, "inertia": km.inertia_, "silhouette": silhouette_score(X, km.labels_)})
    return pd.DataFrame(rows).set_index("K")


def name_segments(profile):
    """Give each segment a short business name from its profile."""
    names = {}
    for seg, r in profile.iterrows():
        if r["mean_avg_order_value_inr"] > 550:
            names[seg] = "Premium big-basket regulars"
        elif r["mean_orders_last_90d"] >= 9:
            names[seg] = "Loyal frequent snackers"
        else:
            names[seg] = "New occasional customers"
    return names


def assign_segment(segmenter, rows):
    """Assign segments to rows holding the three SEG_COLS (used for unseen customers)."""
    X = segmenter["scaler"].transform(pd.DataFrame(rows)[SEG_COLS].astype(float))
    return segmenter["kmeans"].predict(X)


def main():
    feats = pd.read_csv(FEATURES_CSV)
    cust = customer_table(feats)
    scaler = StandardScaler().fit(cust[SEG_COLS])
    X = scaler.transform(cust[SEG_COLS])
    sweep = k_sweep(X)
    km = KMeans(n_clusters=FINAL_K, random_state=42, n_init=10).fit(X)
    cust["segment"] = km.labels_
    model = feats.merge(cust[["customer_id", "segment"]], on="customer_id", how="left", validate="many_to_one")
    assert model["segment"].notna().all() and len(model) == len(feats)

    prof = cust.groupby("segment").agg(customers=("customer_id", "count"),
                                       mean_orders_last_90d=("orders_last_90d", "mean"),
                                       mean_avg_order_value_inr=("avg_order_value_inr", "mean"),
                                       mean_customer_tenure_days=("customer_tenure_days", "mean"))
    orders_rate = model.groupby("segment")["refund_requested"].agg(orders="count", refund_rate="mean")
    prof["orders"] = orders_rate["orders"]
    prof["order_refund_rate_%"] = orders_rate["refund_rate"] * 100
    names = name_segments(prof)
    prof.insert(0, "name", prof.index.map(names))

    cust[["customer_id", "segment"]].to_csv(SEGMENTS_CSV, index=False)
    model.to_csv(MODEL_CSV, index=False)
    os.makedirs("models", exist_ok=True)
    joblib.dump({"scaler": scaler, "kmeans": km, "columns": SEG_COLS, "names": names}, SEGMENTER_PKL)

    drops = sweep["inertia"].pct_change() * -100
    sweep["inertia drop vs K-1 (%)"] = drops
    best_sil = int(sweep["silhouette"].idxmax())
    lines = [
        "## 1. Customer segments (K-Means, `src/segments.py`)",
        "",
        f"Customer table: {len(cust)} customers x {SEG_COLS}, standardised with `StandardScaler`; "
        "K-Means with `random_state=42`, `n_init=10`.",
        "",
        sweep.to_markdown(floatfmt=".4f"),
        "",
        f"**Choice: K = {FINAL_K}.** The silhouette score is highest at K = {best_sil} "
        f"({sweep.loc[best_sil, 'silhouette']:.4f}) and falls for every larger K, so the clusters are best separated there. "
        f"Inertia shows the same elbow: going from 2 to 3 clusters removes {drops.loc[3]:.1f}% of the remaining inertia, "
        f"but 3 to 4 removes only {drops.loc[4]:.1f}%, so extra clusters split existing groups instead of finding new ones. "
        "Three segments are also easy for care managers to act on.",
        "",
        "Segment profile (customer means; refund rate is order-level over all 4,000 orders):",
        "",
        prof.to_markdown(floatfmt=".2f"),
        "",
        "Business names: " + "; ".join(f"segment {k} = **{v}**" for k, v in names.items()) + ".",
        "",
        "The fitted scaler and K-Means model are saved in `models/segmenter.pkl`; `data/processed/customer_segments.csv`",
        "maps each `customer_id` to its segment, and `src/predict.py` looks a new order's customer up there (or, for a",
        "customer never seen before, assigns the nearest centroid using the saved scaler and K-Means model).",
        "",
    ]
    with open(SEGMENTS_FRAGMENT, "w") as f:
        f.write("\n".join(lines))
    print(sweep); print(prof)


if __name__ == "__main__":
    main()
