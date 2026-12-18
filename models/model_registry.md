# Model registry

Refund-risk models for `refund_requested`. Training data: the 80 percent stratified split (`random_state=42`) of the file named below. Test metrics are on the 20 percent hold-out (800 orders).

| version | file | training data file | model type | key hyperparameters | test ROC AUC | test F1 (thr 0.5) | test F1 (RISK_THRESHOLD) | date |
|---|---|---|---|---|---|---|---|---|
| v1 | models/model_v1.pkl | data/processed/orders_model.csv | Logistic regression (best untuned baseline by CV ROC AUC), LogisticRegression | alpha=1.0, l1_ratio=0.0, solver=auto, max_iter=2000 | 0.7934 | 0.3429 | - | 2026-12-18 |
| v2 | models/model_v2.pkl | data/processed/orders_model.csv | Tuned XGBoost (RandomizedSearchCV) (champion by CV average_precision), XGBClassifier | n_estimators=500, learning_rate=0.01, max_depth=3, subsample=0.8, colsample_bytree=1.0, min_child_weight=5, reg_lambda=10 | 0.7906 | 0.3462 | 0.4040 (thr 0.2) | 2026-12-18 |

Both files are scikit-learn `Pipeline` objects; `models/feature_columns.json` lists the input columns in order. Load with `src.predict.load_model("v1")` / `load_model("v2")`.
