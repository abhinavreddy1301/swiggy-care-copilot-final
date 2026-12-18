# Modelling report (Part B)

Every number below is written by `python -m src.segments` (section 1) and `python -m src.train` (sections 2-9)
from the committed data. Models predict `refund_requested`.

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

## 2. Train/test split

`train_test_split(test_size=0.2, random_state=42, stratify=refund_requested)` on `orders_model.csv`.
Model matrix: 41 features (identifier columns and the target removed; `distance_band` and `segment` one-hot encoded).

|               | train   | test   |
|:--------------|:--------|:-------|
| 0 (no refund) | 2858    | 715    |
| 1 (refund)    | 342     | 85     |
| total         | 3200    | 800    |
| refund rate % | 10.688  | 10.625 |

Features: `order_hour`, `items_count`, `order_value_inr`, `delivery_distance_km`, `promised_eta_min`, `actual_delivery_min`, `restaurant_rating`, `customer_age`, `customer_tenure_days`, `orders_last_90d`, `avg_order_value_inr`, `is_high_value_order`, `order_month`, `order_dayofweek`, `is_weekend`, `delay_min`, `delay_ratio`, `value_per_item`, `membership_level_code`, `city_tier_Metro`, `city_tier_Tier-2`, `cuisine_category_Biryani`, `cuisine_category_Chinese`, `cuisine_category_Desserts`, `cuisine_category_Fast Food`, `cuisine_category_North Indian`, `cuisine_category_South Indian`, `payment_mode_Card`, `payment_mode_Cash on Delivery`, `payment_mode_UPI`, `payment_mode_Wallet`, `weather_Clear`, `weather_Rain`, `distance_band_0-2km`, `distance_band_2-4km`, `distance_band_4-6km`, `distance_band_6-9km`, `distance_band_9-14km`, `segment_0`, `segment_1`, `segment_2`.

## 3. Baseline and the right metric

Always predicting "no refund" gives test accuracy **0.8938** (89.38%) while catching zero refunds.
Because only about 10.7 percent of orders are refunds, a model can look 89 percent accurate while being useless, so accuracy mostly measures the majority class. What care managers need is how many refunds we catch (recall), how many flags are real (precision), and how well the model ranks risky orders above safe ones (ROC AUC).

**Logistic regression** (StandardScaler fitted inside the pipeline on the training part only, threshold 0.5):

|                      |   predicted 0 |   predicted 1 |
|:---------------------|--------------:|--------------:|
| actual 0 (no refund) |           713 |             2 |
| actual 1 (refund)    |            67 |            18 |

| model               |   precision |   recall |     F1 |   ROC AUC |
|:--------------------|------------:|---------:|-------:|----------:|
| Logistic regression |      0.9000 |   0.2118 | 0.3429 |    0.7934 |

## 4. Ensembles and 5-fold stratified cross-validation

All three models at the default threshold 0.5 on the test set; cross-validation is `StratifiedKFold(5, shuffle=True, random_state=42)` on the training part only.

| model               |   precision |   recall |     F1 |   ROC AUC |   CV ROC AUC mean |   CV ROC AUC std |
|:--------------------|------------:|---------:|-------:|----------:|------------------:|-----------------:|
| Logistic regression |      0.9000 |   0.2118 | 0.3429 |    0.7934 |            0.7675 |           0.0291 |
| Random forest       |      0.9375 |   0.1765 | 0.2970 |    0.7306 |            0.7361 |           0.0152 |
| XGBoost             |      0.7273 |   0.1882 | 0.2991 |    0.7144 |            0.7177 |           0.0166 |

Confusion matrix, Logistic regression (test, threshold 0.5):

|                      |   predicted 0 |   predicted 1 |
|:---------------------|--------------:|--------------:|
| actual 0 (no refund) |           713 |             2 |
| actual 1 (refund)    |            67 |            18 |

Confusion matrix, Random forest (test, threshold 0.5):

|                      |   predicted 0 |   predicted 1 |
|:---------------------|--------------:|--------------:|
| actual 0 (no refund) |           714 |             1 |
| actual 1 (refund)    |            70 |            15 |

Confusion matrix, XGBoost (test, threshold 0.5):

|                      |   predicted 0 |   predicted 1 |
|:---------------------|--------------:|--------------:|
| actual 0 (no refund) |           709 |             6 |
| actual 1 (refund)    |            69 |            16 |

**Overfitting check** (training-set ROC AUC of the model fitted on the full training part versus its cross-validated ROC AUC):

| model               |   train ROC AUC |   CV ROC AUC mean |   gap (train - CV) |
|:--------------------|----------------:|------------------:|-------------------:|
| Logistic regression |          0.7931 |            0.7675 |             0.0257 |
| Random forest       |          1.0000 |            0.7361 |             0.2639 |
| XGBoost             |          1.0000 |            0.7177 |             0.2823 |

- Logistic regression: gap 0.0257 ROC AUC points -> no meaningful overfitting.
- Random forest: gap 0.2639 ROC AUC points -> strong overfitting (it memorises the training rows).
- XGBoost: gap 0.2823 ROC AUC points -> strong overfitting (it memorises the training rows).

The gap matters less than the CV score itself for the trees: a forest always scores near 1.0 on the rows it was grown on, so its honest estimate is the CV (or out-of-bag) score.

## 5. Hyperparameter tuning

**Scoring metric: `average_precision`** (area under the precision-recall curve). With 10.7 percent positives, ROC AUC can look good while the top of the ranking is still full of false alarms, because it rewards ranking the many easy negatives correctly. Average precision focuses on how clean the flagged (positive) predictions are at every recall level, which is exactly what a proactive-check list needs, and it does not depend on a threshold, which is chosen separately with a cost in section 6.

| search | candidates evaluated | fits (x 5 folds) |
|---|---|---|
| GridSearchCV, random forest (300 trees) | 18 (every combination of max_depth=[4, 8, None], min_samples_leaf=[1, 5, 20], max_features=['sqrt', 0.5]) | 90 |
| RandomizedSearchCV, XGBoost (`n_iter=25`, `random_state=42`) | 25 sampled from a space of 8,100 combinations | 125 |

- Random forest `best_params_`: `{'model__max_depth': 8, 'model__max_features': 0.5, 'model__min_samples_leaf': 20}`
- XGBoost `best_params_`: `{'model__subsample': 0.8, 'model__reg_lambda': 10, 'model__n_estimators': 500, 'model__min_child_weight': 5, 'model__max_depth': 3, 'model__learning_rate': 0.01, 'model__colsample_bytree': 1.0}`

Cross-validated score on the training part and test metrics of each `best_estimator_` (threshold 0.5):

| model                                         |   CV average_precision |   CV std |   precision |   recall |     F1 |   ROC AUC |
|:----------------------------------------------|-----------------------:|---------:|------------:|---------:|-------:|----------:|
| Tuned random forest (GridSearchCV)            |                 0.4073 |   0.0470 |      1.0000 |   0.1882 | 0.3168 |    0.7747 |
| Tuned XGBoost (RandomizedSearchCV)            |                 0.4079 |   0.0560 |      0.9474 |   0.2118 | 0.3462 |    0.7906 |
| Logistic regression (untuned, for comparison) |                 0.4131 |   0.0568 |      0.9000 |   0.2118 | 0.3429 |    0.7934 |

**Champion: Tuned XGBoost (RandomizedSearchCV)**, chosen because it has the higher cross-validated average_precision of the two tuned models (0.4079); test scores were not used for this choice.

Honest caveat: the untuned logistic regression (v1) has a cross-validated average_precision of 0.4131, within about 0.01 of both tuned ensembles. That is expected: the generator creates refunds from a logistic function that is linear in delay, rating and a few flags, so a linear model already matches the true shape and the ensembles' extra flexibility mostly fits noise. The differences are smaller than the CV standard deviation of each model's fold scores (about 0.05 to 0.06), so the three models are statistically tied; the tuned ensemble is kept as v2 because it is the output of the tuning step and its CV score does not depend on a scaler, and v1 stays registered as the simpler fallback.

## 6. Decision threshold with a cost (champion, test set)

Cost model: each false positive costs INR 15 (an unnecessary proactive check), each false negative costs INR 120 (a refund that was not prevented).

|   threshold |   TN |   FP |   FN |   TP |   precision |   recall |     F1 |   cost FP (INR) |   cost FN (INR) |   total cost (INR) |
|------------:|-----:|-----:|-----:|-----:|------------:|---------:|-------:|----------------:|----------------:|-------------------:|
|      0.2000 |  642 |   73 |   45 |   40 |      0.3540 |   0.4706 | 0.4040 |            1095 |            5400 |               6495 |
|      0.3000 |  693 |   22 |   55 |   30 |      0.5769 |   0.3529 | 0.4380 |             330 |            6600 |               6930 |
|      0.4000 |  707 |    8 |   65 |   20 |      0.7143 |   0.2353 | 0.3540 |             120 |            7800 |               7920 |
|      0.5000 |  714 |    1 |   67 |   18 |      0.9474 |   0.2118 | 0.3462 |              15 |            8040 |               8055 |

**Cheapest threshold: 0.2** (total INR 6,495 on 800 test orders, versus INR 8,055 at 0.5). It is recorded as `RISK_THRESHOLD = 0.2` in `src/predict.py`. Because a missed refund costs 8 times a needless check, the cheapest threshold is well below 0.5. Only the four thresholds the brief lists were evaluated; the cost is still falling at 0.2, so an even lower threshold might be cheaper, which should be checked on validation data, not on this test set.

Limitation: this threshold is chosen on the test set (as the brief instructs), so its cost is an optimistic estimate; a cleaner choice would use out-of-fold training predictions and keep the test set for reporting only.

## 7. Regularization and interpretation

Both models: standardised features, same training data, `C=0.1` (same strength), solver **`liblinear`** for both (it supports L1; the default `lbfgs` does not).

| model     |   exact zero coefficients |   test ROC AUC |
|:----------|--------------------------:|---------------:|
| L2, C=0.1 |                         0 |         0.7945 |
| L1, C=0.1 |                        26 |         0.7991 |

L1 sets 26 of 41 coefficients to exactly zero, L2 sets none. **Features L1 removes:** `order_value_inr`, `delivery_distance_km`, `promised_eta_min`, `actual_delivery_min`, `customer_age`, `customer_tenure_days`, `is_high_value_order`, `order_month`, `order_dayofweek`, `is_weekend`, `delay_ratio`, `value_per_item`, `membership_level_code`, `city_tier_Metro`, `city_tier_Tier-2`, `cuisine_category_North Indian`, `cuisine_category_South Indian`, `payment_mode_Card`, `payment_mode_Cash on Delivery`, `payment_mode_Wallet`, `weather_Clear`, `weather_Rain`, `distance_band_2-4km`, `distance_band_4-6km`, `segment_0`, `segment_1`.

Non-zero L1 coefficients (standardised scale, sorted by size):

|                            |   L1 coef |   L2 coef |
|:---------------------------|----------:|----------:|
| delay_min                  |    1.0062 |    0.5810 |
| restaurant_rating          |   -0.4051 |   -0.4202 |
| distance_band_9-14km       |    0.1480 |    0.1588 |
| payment_mode_UPI           |   -0.1251 |   -0.0947 |
| items_count                |    0.1172 |    0.1457 |
| orders_last_90d            |   -0.0665 |   -0.1816 |
| distance_band_0-2km        |    0.0627 |    0.0584 |
| cuisine_category_Fast Food |    0.0305 |    0.0546 |
| distance_band_6-9km        |   -0.0231 |   -0.0691 |
| avg_order_value_inr        |    0.0199 |    0.0622 |
| cuisine_category_Biryani   |   -0.0171 |   -0.0534 |
| cuisine_category_Chinese   |    0.0133 |    0.0462 |
| order_hour                 |    0.0127 |    0.0406 |
| cuisine_category_Desserts  |   -0.0060 |   -0.0416 |
| segment_2                  |    0.0010 |    0.0242 |

**Random forest out-of-bag score** (accuracy on the rows each tree did not see): **0.9044**. Like accuracy, it is close to the always-no-refund rate and says little on this imbalanced target.

Ten most important features of the (untuned) random forest, with permutation importance on the test set (`scoring="roc_auc"`, 10 repeats, reporting only):

|                      |   impurity importance |   permutation importance (mean drop in ROC AUC) |    std |
|:---------------------|----------------------:|------------------------------------------------:|-------:|
| delay_min            |                0.1047 |                                          0.0270 | 0.0173 |
| delay_ratio          |                0.1045 |                                          0.0279 | 0.0176 |
| actual_delivery_min  |                0.0888 |                                          0.0051 | 0.0088 |
| value_per_item       |                0.0553 |                                         -0.0036 | 0.0093 |
| avg_order_value_inr  |                0.0537 |                                         -0.0027 | 0.0075 |
| restaurant_rating    |                0.0521 |                                          0.0102 | 0.0081 |
| order_value_inr      |                0.0520 |                                         -0.0069 | 0.0073 |
| customer_tenure_days |                0.0509 |                                         -0.0018 | 0.0050 |
| delivery_distance_km |                0.0488 |                                         -0.0043 | 0.0079 |
| promised_eta_min     |                0.0435 |                                         -0.0063 | 0.0078 |

**Business sense.** The top features (`delay_min`, `delay_ratio`, `actual_delivery_min`) are all measures of how late the order was, and `restaurant_rating` is also in the top ten: late food and weak restaurants are exactly what makes customers ask for money back, so the ranking makes business sense. The many order-value, tenure and distance columns in the list are less convincing and are checked below with permutation importance.

**No real signal (permutation importance not larger than its own standard deviation):** `actual_delivery_min`, `value_per_item`, `avg_order_value_inr`, `order_value_inr`, `customer_tenure_days`, `delivery_distance_km`, `promised_eta_min`. These features rank high by impurity only because continuous columns with many distinct values offer many split points; shuffling them on the test set does not hurt ROC AUC.

## 8. Fairness check by `city_tier` (champion at RISK_THRESHOLD, test set)

| group        | test orders   | positives   | predicted risky   |   share predicted risky |   recall |   precision |
|:-------------|:--------------|:------------|:------------------|------------------------:|---------:|------------:|
| Metro        | 634           | 67          | 81                |                  0.1278 |   0.4478 |      0.3704 |
| Tier-2       | 166           | 18          | 32                |                  0.1928 |   0.5556 |      0.3125 |
| absolute gap |               |             |                   |                  0.0650 |   0.1078 |      0.0579 |

Sample sizes: Metro 634 test orders with 67 refunds; Tier-2 166 orders with only 18 refunds, so one Tier-2 refund moves Tier-2 recall by 0.056. All gaps are indicative only.

- **Demographic parity** (share flagged risky at threshold 0.2): gap 0.0650; Tier-2 orders are flagged more often. The model does not use tier directly (L1 drops both `city_tier` columns); the difference comes from Tier-2 deliveries being about 7 minutes later on average, and delay is the true driver of refunds. Acceptable: being flagged means an extra proactive check, not a penalty for the customer.
- **Equalized odds, recall** (true-positive rate): gap 0.1078. This is about 1.9 Tier-2 refunds' worth of difference on 18 positives, well inside sampling noise, and the group with fewer resources is not the one being missed. Acceptable for now, to be re-checked on more data.
- **Equalized odds, precision**: gap 0.0579. Acceptable: a flag is about equally reliable in both tiers.

**Mitigation if a gap were not acceptable:** choose a separate threshold per `city_tier` on out-of-fold training predictions so that recall is equal across tiers (post-processing for equal opportunity), or reweight the training rows of the under-served tier; and in either case collect more Tier-2 orders before trusting any per-group number.

## 9. Versioning

- `models/model_v1.pkl`: best untuned baseline by CV ROC AUC = **Logistic regression**.
- `models/model_v2.pkl`: champion = **Tuned XGBoost (RandomizedSearchCV)**.
- `models/model_registry.md` lists both with their test ROC AUC and F1.

Total training run time: 100 s.
