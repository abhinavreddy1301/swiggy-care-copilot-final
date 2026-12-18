# EDA findings (Part A)

Produced by `python -m src.eda` on the 4,000 unique orders (raw file with exact duplicates removed, missing values
skipped). `delay_min` = actual - promised minutes is added for item (c) because it is the main driver of refunds.
Overall refund rate: **10.675%** (427 of 4000).

## (a) Five-number summary

| column               |    min |      Q1 |   median |      Q3 |      max |    mean |   skewness |
|:---------------------|-------:|--------:|---------:|--------:|---------:|--------:|-----------:|
| order_value_inr      | 95.000 | 245.000 |  311.000 | 429.000 | 8874.000 | 396.194 |     12.594 |
| delivery_distance_km |  0.400 |   2.400 |    3.700 |   5.400 |   14.000 |   4.133 |      1.065 |
| actual_delivery_min  | 13.000 |  39.000 |   49.000 |  59.000 |  290.000 |  50.930 |      2.599 |
| restaurant_rating    |  2.500 |   3.700 |    4.100 |   4.400 |    5.000 |   4.084 |     -0.137 |

**Most skewed: `order_value_inr`** (skewness 12.59). Its maximum (8,874) is about 29 times the median (311) while Q1 to Q3 spans only 245 to 429: a long right tail from high-spending customers plus the 8 injected 4,500 to 9,000 INR orders pulls the mean far above the median. (`actual_delivery_min` is also right-skewed from the occasional very late order, and `restaurant_rating` is almost symmetric because it is clipped to 2.5 to 5.0.)

## (b) Outliers by the 1.5 x IQR rule

Lower fence = Q1 - 1.5 x IQR, upper fence = Q3 + 1.5 x IQR.

| column               |     Q1 |     Q3 |    IQR |   lower fence |   upper fence |   below lower |   above upper |   total outliers |
|:---------------------|-------:|-------:|-------:|--------------:|--------------:|--------------:|--------------:|-----------------:|
| order_value_inr      | 245.00 | 429.00 | 184.00 |        -31.00 |        705.00 |          0.00 |        410.00 |           410.00 |
| delivery_distance_km |   2.40 |   5.40 |   3.00 |         -2.10 |          9.90 |          0.00 |        105.00 |           105.00 |
| actual_delivery_min  |  39.00 |  59.00 |  20.00 |          9.00 |         89.00 |          0.00 |        105.00 |           105.00 |
| restaurant_rating    |   3.70 |   4.40 |   0.70 |          2.65 |          5.45 |         12.00 |          0.00 |            12.00 |

`order_value_inr` has by far the most outliers (410, all above the upper fence): the high-AOV customer segment sits above the fence, so most of these are legitimate large orders, not errors. They are flagged (`is_high_value_order`), not deleted.

## (c) Correlation of each numeric column with `refund_requested` (sorted by absolute value)

|                      |   corr with refund_requested |
|:---------------------|-----------------------------:|
| delay_min            |                       0.3859 |
| actual_delivery_min  |                       0.3323 |
| restaurant_rating    |                      -0.1226 |
| order_hour           |                       0.0784 |
| items_count          |                       0.0503 |
| avg_order_value_inr  |                       0.0366 |
| orders_last_90d      |                      -0.0364 |
| customer_tenure_days |                      -0.0175 |
| delivery_distance_km |                       0.0161 |
| promised_eta_min     |                       0.0143 |
| customer_age         |                      -0.0074 |
| order_value_inr      |                       0.0032 |

Delay (`delay_min`, 0.386) and lateness (`actual_delivery_min`) are the strongest linear signals, followed by `restaurant_rating` (-0.123, lower-rated restaurants are refunded more). Order value, distance and the customer columns have correlations close to zero. These are linear correlations only; a binary target limits their size.

## (d) Refund rate by group

### By `city_tier`

| city_tier   |   orders |   refunds |   refund_rate_% |
|:------------|---------:|----------:|----------------:|
| Tier-2      |   817.00 |    107.00 |           13.10 |
| Metro       |  3183.00 |    320.00 |           10.05 |

### By `payment_mode`

| payment_mode     |   orders |   refunds |   refund_rate_% |
|:-----------------|---------:|----------:|----------------:|
| Cash on Delivery |   694.00 |     84.00 |           12.10 |
| Wallet           |   406.00 |     46.00 |           11.33 |
| Card             |   743.00 |     80.00 |           10.77 |
| UPI              |  2157.00 |    217.00 |           10.06 |

### By `weather`

| weather   |   orders |   refunds |   refund_rate_% |
|:----------|---------:|----------:|----------------:|
| Rain      |   770.00 |    113.00 |           14.68 |
| Clear     |  3230.00 |    314.00 |            9.72 |

### Reading the group rates

- Tier-2 orders are refunded at 13.10% versus 10.05% for Metro: Tier-2 deliveries carry about 7 extra minutes of delay in the data, and delay drives refunds.
- Payment mode matters little: rates range from 10.06% (UPI) to 12.10% (Cash on Delivery). The generator adds a small Wallet effect (Wallet 11.33%), but with only about 400 Wallet orders the differences between modes are within sampling noise.
- Rain raises the refund rate to 14.68% from 9.72% in clear weather, again through longer delays.
