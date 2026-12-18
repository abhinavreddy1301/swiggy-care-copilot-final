# Data audit (Part A)

Produced by `python -m src.data` from the committed `data/raw/orders.csv`. Every number below is printed by
`audit_orders` / `clean_orders` in `src/data.py`.

Python 3.13.18, NumPy 2.5.3, pandas 3.0.5.

## 1. Raw orders: shape and duplicates

| item | value |
|---|---|
| rows | 4080 |
| columns | 21 |
| fully duplicated rows | 80 |
| unique orders after removing duplicates | 4000 |
| distinct order_id after removing duplicates | 4000 |
| distinct customers | 1048 |
| refund_requested = 1 (unique orders) | 427 (10.675%) |

These counts match the brief's reference table exactly (4,080 x 21, 80 duplicates, 4,000 unique orders,
1,048 customers, 427 refunds).

## 2. Data types and missing values per column

|                      | dtype   |   missing (raw) |   missing (after de-duplication) |   missing (after cleaning) |
|:---------------------|:--------|----------------:|---------------------------------:|---------------------------:|
| order_id             | str     |               0 |                                0 |                          0 |
| customer_id          | str     |               0 |                                0 |                          0 |
| order_date           | str     |               0 |                                0 |                          0 |
| order_hour           | int64   |               0 |                                0 |                          0 |
| city                 | str     |               0 |                                0 |                          0 |
| city_tier            | str     |               0 |                                0 |                          0 |
| cuisine_category     | str     |               0 |                                0 |                          0 |
| membership_level     | str     |               0 |                                0 |                          0 |
| payment_mode         | str     |               0 |                                0 |                          0 |
| weather              | str     |               0 |                                0 |                          0 |
| items_count          | int64   |               0 |                                0 |                          0 |
| order_value_inr      | int64   |               0 |                                0 |                          0 |
| delivery_distance_km | float64 |               0 |                                0 |                          0 |
| promised_eta_min     | int64   |               0 |                                0 |                          0 |
| actual_delivery_min  | int64   |               0 |                                0 |                          0 |
| restaurant_rating    | float64 |             169 |                              165 |                          0 |
| customer_age         | float64 |             195 |                              189 |                          0 |
| customer_tenure_days | int64   |               0 |                                0 |                          0 |
| orders_last_90d      | int64   |               0 |                                0 |                          0 |
| avg_order_value_inr  | int64   |               0 |                                0 |                          0 |
| refund_requested     | int64   |               0 |                                0 |                          0 |

`order_date` is read as text (`object`/`str`); it is converted to a datetime in cleaning.

## 3. `describe()` of the numeric columns (raw file, duplicates included)

|                      |   count |   mean |    std |    min |    25% |    50% |    75% |     max |
|:---------------------|--------:|-------:|-------:|-------:|-------:|-------:|-------:|--------:|
| order_hour           | 4080.00 |  17.28 |   3.78 |  10.00 |  14.00 |  18.00 |  20.00 |   23.00 |
| items_count          | 4080.00 |   3.59 |   1.58 |   1.00 |   2.00 |   3.00 |   5.00 |    9.00 |
| order_value_inr      | 4080.00 | 397.34 | 370.40 |  95.00 | 244.75 | 312.00 | 430.00 | 8874.00 |
| delivery_distance_km | 4080.00 |   4.13 |   2.37 |   0.40 |   2.40 |   3.70 |   5.40 |   14.00 |
| promised_eta_min     | 4080.00 |  36.51 |   9.92 |  15.00 |  29.00 |  35.00 |  42.00 |   80.00 |
| actual_delivery_min  | 4080.00 |  50.96 |  18.84 |  13.00 |  39.00 |  49.00 |  59.00 |  290.00 |
| restaurant_rating    | 3911.00 |   4.08 |   0.49 |   2.50 |   3.70 |   4.10 |   4.40 |    5.00 |
| customer_age         | 3885.00 |  40.80 |  13.89 |  18.00 |  28.00 |  41.00 |  53.00 |   65.00 |
| customer_tenure_days | 4080.00 | 557.57 | 293.42 |   3.00 | 417.75 | 588.00 | 755.00 | 1309.00 |
| orders_last_90d      | 4080.00 |  10.91 |   5.78 |   1.00 |   5.00 |  13.00 |  15.00 |   22.00 |
| avg_order_value_inr  | 4080.00 | 370.72 | 184.17 | 156.00 | 262.00 | 298.50 | 355.00 |  963.00 |
| refund_requested     | 4080.00 |   0.11 |   0.31 |   0.00 |   0.00 |   0.00 |   0.00 |    1.00 |

## 4. Cleaning choices (`clean_orders`)

| step | what the code does | result |
|---|---|---|
| duplicates | `drop_duplicates(keep='first')` on all columns | 4080 -> 4000 rows, `order_id` unique |
| dates | `pd.to_datetime(order_date, format='%d-%m-%Y')` | dtype `datetime64[us]`, range 2026-01-01 to 2026-06-30 |
| restaurant_rating | filled with the **median** 4.10 | 165 cells filled |
| customer_age | filled with the **median** 41.0 | 189 cells filled |
| order_value_inr outliers | `is_high_value_order` = value < -31.0 or > 705.0 INR (1.5 x IQR fences) | 410 orders flagged (10.25%), 410 above the upper fence; none deleted |

Final table: 4000 rows x 22 columns, 0 missing values, 0 duplicate `order_id`.

**Why the median for `restaurant_rating`.** Ratings are bounded (2.5 to 5.0) and clipped at both ends, so a few
extreme values can pull the mean; the median (4.10) is the typical restaurant and is a value that
actually occurs on the 0.1-step scale (skew of the observed ratings = -0.137). Only about 4 percent of cells
are missing and their refund rate is not systematically different, so a single central value is adequate.

**Why the median for `customer_age`.** Age is a customer attribute that is missing for whole customers (about 5 percent
of customers), so it cannot be recovered from the customer's other orders. Its observed distribution is roughly
uniform between 18 and 65 (skew -0.009); the median (41) is robust and keeps the filled
value an integer age, while the mean would be a non-integer age with no advantage.

**Why flag, not delete, the order-value outliers.** The 1.5 x IQR rule flags about 10 percent of orders, far more than
the 8 injected extreme values, because order value is right-skewed and high-spending customers (the ~750 INR average
segment) legitimately sit above the fence. These are real, valid orders that can still be late and still be refunded;
deleting them would remove a whole customer group from the model and from the care system that must serve every order.
Flagging keeps them and lets the model use the flag as a feature. Even the 8 injected 4,500 to 9,000 INR values are
plausible large orders (one is a Cash on Delivery order above the P06 cap of 2000 INR, which is a policy violation to
investigate, not a data error to erase).

## 5. Feature engineering choices (`build_features` in `src/features.py`)

**distance_band edges (km):** [0, 2, 4, 6, 9, 14] with labels ['0-2km', '2-4km', '4-6km', '6-9km', '9-14km']. The bins are right-closed and the first
bin includes its left edge, so every distance from 0 to 14 km (the generator clips to 0.4 to 14) lands in a band;
the code asserts that no band is missing.

**membership_level_code:** explicit mapping {'Basic': 0, 'Silver': 1, 'Gold': 2}. An alphabetical integer encoding would give
Basic=0, Gold=1, Silver=2, which tells a model that Silver is "more" than Gold and that Gold sits between Basic
and Silver. The membership tiers have a real order (Basic < Silver < Gold, driven by orders in the last 90 days),
so the codes must preserve it for any model that uses the number as a magnitude.

**Nominal columns** (`city_tier`, `cuisine_category`, `payment_mode`, `weather`) are one-hot encoded against a fixed
list of categories, so a single new order always produces the same columns as the training table.

**No scaling in `build_features`.** Scaling uses statistics (mean, standard deviation). If it were done here on all
4,000 rows, the test orders' values would leak into the statistics the model is trained with. Instead, scaling is
done inside the model pipeline in Part B and is fitted on the training split only, so the test set stays unseen.

**Known simplification.** The cleaning statistics (median fill values, IQR fences for `is_high_value_order`) and
the customer segmentation in Part B are computed on all 4,000 rows by design, before the train/test split. That is a
mild form of leakage: a few test rows contribute to a median or a fence. It is accepted here because the brief asks
for it and the effect on these robust statistics is negligible; a production pipeline would fit them on training data
only and store them, exactly as `data/processed/cleaning_params.json` is reused for single new orders.
