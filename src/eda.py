"""Part A: exploratory analysis written to docs/eda_findings.md.

Run from the repository root:  python -m src.eda
Uses the raw orders with exact duplicates removed (4,000 unique orders) and missing values
left as missing (pandas skips them), so the statistics describe the data before any filling.
"""
import os

import pandas as pd

from src.data import iqr_fences, read_orders

COLS = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]


def five_number_summary(df, cols=COLS):
    rows = []
    for c in cols:
        s = df[c].dropna()
        rows.append({"column": c, "min": s.min(), "Q1": s.quantile(0.25), "median": s.median(),
                     "Q3": s.quantile(0.75), "max": s.max(), "mean": s.mean(), "skewness": s.skew()})
    return pd.DataFrame(rows).set_index("column")


def outlier_counts(df, cols=COLS):
    rows = []
    for c in cols:
        s = df[c].dropna()
        q1, q3, iqr, lo, hi = iqr_fences(s)
        rows.append({"column": c, "Q1": q1, "Q3": q3, "IQR": iqr, "lower fence": lo, "upper fence": hi,
                     "below lower": int((s < lo).sum()), "above upper": int((s > hi).sum()),
                     "total outliers": int(((s < lo) | (s > hi)).sum())})
    return pd.DataFrame(rows).set_index("column")


def refund_correlations(df):
    num = df.select_dtypes("number")
    corr = num.corr()["refund_requested"].drop("refund_requested")
    return corr.reindex(corr.abs().sort_values(ascending=False).index).to_frame("corr with refund_requested")


def refund_rate_by(df, col):
    g = df.groupby(col)["refund_requested"].agg(orders="count", refunds="sum", refund_rate="mean")
    g["refund_rate_%"] = g.pop("refund_rate") * 100
    return g.sort_values("refund_rate_%", ascending=False)


def main(path=os.path.join("docs", "eda_findings.md")):
    df = read_orders().drop_duplicates().reset_index(drop=True)
    df["delay_min"] = df["actual_delivery_min"] - df["promised_eta_min"]
    fns = five_number_summary(df)
    most_skewed = fns["skewness"].abs().idxmax()
    out = outlier_counts(df)
    corr = refund_correlations(df)
    overall = df["refund_requested"].mean() * 100
    lines = [
        "# EDA findings (Part A)",
        "",
        "Produced by `python -m src.eda` on the 4,000 unique orders (raw file with exact duplicates removed, missing values",
        "skipped). `delay_min` = actual - promised minutes is added for item (c) because it is the main driver of refunds.",
        f"Overall refund rate: **{overall:.3f}%** ({int(df.refund_requested.sum())} of {len(df)}).",
        "",
        "## (a) Five-number summary",
        "",
        fns.to_markdown(floatfmt=".3f"),
        "",
        f"**Most skewed: `{most_skewed}`** (skewness {fns.loc[most_skewed, 'skewness']:.2f}). Its maximum "
        f"({fns.loc[most_skewed, 'max']:,.0f}) is about {fns.loc[most_skewed, 'max'] / fns.loc[most_skewed, 'median']:.0f} times the median "
        f"({fns.loc[most_skewed, 'median']:,.0f}) while Q1 to Q3 spans only {fns.loc[most_skewed, 'Q1']:,.0f} to {fns.loc[most_skewed, 'Q3']:,.0f}: "
        "a long right tail from high-spending customers plus the 8 injected 4,500 to 9,000 INR orders pulls the mean far "
        "above the median. (`actual_delivery_min` is also right-skewed from the occasional very late order, and "
        "`restaurant_rating` is almost symmetric because it is clipped to 2.5 to 5.0.)",
        "",
        "## (b) Outliers by the 1.5 x IQR rule",
        "",
        "Lower fence = Q1 - 1.5 x IQR, upper fence = Q3 + 1.5 x IQR.",
        "",
        out.to_markdown(floatfmt=".2f"),
        "",
        f"`order_value_inr` has by far the most outliers ({out.loc['order_value_inr', 'total outliers']}, all above the upper fence): "
        "the high-AOV customer segment sits above the fence, so most of these are legitimate large orders, not errors. "
        "They are flagged (`is_high_value_order`), not deleted.",
        "",
        "## (c) Correlation of each numeric column with `refund_requested` (sorted by absolute value)",
        "",
        corr.to_markdown(floatfmt=".4f"),
        "",
        f"Delay (`delay_min`, {corr.loc['delay_min'].iloc[0]:.3f}) and lateness (`actual_delivery_min`) are the strongest linear "
        f"signals, followed by `restaurant_rating` ({corr.loc['restaurant_rating'].iloc[0]:.3f}, lower-rated restaurants are refunded more). "
        "Order value, distance and the customer columns have correlations close to zero. These are linear correlations "
        "only; a binary target limits their size.",
        "",
        "## (d) Refund rate by group",
        "",
        "### By `city_tier`", "", refund_rate_by(df, "city_tier").to_markdown(floatfmt=".2f"), "",
        "### By `payment_mode`", "", refund_rate_by(df, "payment_mode").to_markdown(floatfmt=".2f"), "",
        "### By `weather`", "", refund_rate_by(df, "weather").to_markdown(floatfmt=".2f"), "",
    ]
    t = refund_rate_by(df, "city_tier")["refund_rate_%"]
    pm = refund_rate_by(df, "payment_mode")["refund_rate_%"]
    w = refund_rate_by(df, "weather")["refund_rate_%"]
    lines += [
        "### Reading the group rates",
        "",
        f"- Tier-2 orders are refunded at {t['Tier-2']:.2f}% versus {t['Metro']:.2f}% for Metro: Tier-2 deliveries carry "
        "about 7 extra minutes of delay in the data, and delay drives refunds.",
        f"- Payment mode matters little: rates range from {pm.min():.2f}% ({pm.idxmin()}) to {pm.max():.2f}% ({pm.idxmax()}). "
        f"The generator adds a small Wallet effect (Wallet {pm['Wallet']:.2f}%), but with only about 400 Wallet orders the "
        "differences between modes are within sampling noise.",
        f"- Rain raises the refund rate to {w['Rain']:.2f}% from {w['Clear']:.2f}% in clear weather, again through longer delays.",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(fns.round(3)); print(out); print(corr.round(4))
    print(t, pm, w)


if __name__ == "__main__":
    main()
