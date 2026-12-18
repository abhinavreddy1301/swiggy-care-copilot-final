## 1. Customer segments (K-Means, `src/segments.py`)

Customer table: 1048 customers x ['orders_last_90d', 'avg_order_value_inr', 'customer_tenure_days'], standardised with `StandardScaler`; K-Means with `random_state=42`, `n_init=10`.

|   K |   inertia |   silhouette |   inertia drop vs K-1 (%) |
|----:|----------:|-------------:|--------------------------:|
|   2 | 1473.6338 |       0.5337 |                  nan      |
|   3 |  465.9061 |       0.7000 |                   68.3839 |
|   4 |  362.4480 |       0.5825 |                   22.2058 |
|   5 |  305.2331 |       0.5777 |                   15.7857 |
|   6 |  260.3505 |       0.4919 |                   14.7044 |

**Choice: K = 3.** The silhouette score is highest at K = 3 (0.7000) and falls for every larger K, so the clusters are best separated there. Inertia shows the same elbow: going from 2 to 3 clusters removes 68.4% of the remaining inertia, but 3 to 4 removes only 22.2%, so extra clusters split existing groups instead of finding new ones. Three segments are also easy for care managers to act on.

Segment profile (customer means; refund rate is order-level over all 4,000 orders):

|   segment | name                        |   customers |   mean_orders_last_90d |   mean_avg_order_value_inr |   mean_customer_tenure_days |   orders |   order_refund_rate_% |
|----------:|:----------------------------|------------:|-----------------------:|---------------------------:|----------------------------:|---------:|----------------------:|
|         0 | New occasional customers    |         366 |                   2.22 |                     325.95 |                       60.99 |      675 |                 11.41 |
|         1 | Loyal frequent snackers     |         412 |                  14.00 |                     278.58 |                      704.57 |     2605 |                  9.90 |
|         2 | Premium big-basket regulars |         270 |                   5.12 |                     740.00 |                      510.99 |      720 |                 12.78 |

Business names: segment 0 = **New occasional customers**; segment 1 = **Loyal frequent snackers**; segment 2 = **Premium big-basket regulars**.

The fitted scaler and K-Means model are saved in `models/segmenter.pkl`; `data/processed/customer_segments.csv`
maps each `customer_id` to its segment, and `src/predict.py` looks a new order's customer up there (or, for a
customer never seen before, assigns the nearest centroid using the saved scaler and K-Means model).
