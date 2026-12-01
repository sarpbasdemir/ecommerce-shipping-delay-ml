# E-Commerce Supply Chain: Shipment Delay Prediction (LightGBM + Optuna + SHAP)

[![Live Demo](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://sarpbasdemir-ecommerce-shipping-delay.streamlit.app/)

An Industrial Engineering machine learning project predicting shipment delay risk (`Reached.on.Time_Y.N`) across 10,999 e-commerce deliveries, tuned with **Optuna**, explained with **SHAP**, and served via an interactive **Streamlit** web app: **https://sarpbasdemir-ecommerce-shipping-delay.streamlit.app/**

## Project Structure
- `ecommerce_shipping_delay_lgbm_shap.ipynb`: End-to-end Kaggle notebook featuring EDA, domain feature engineering, 25-trial **Optuna** Bayesian optimization, 5-fold stratified cross-validation (`LogisticRegression`, `RandomForest`, `LightGBM_Tuned`), and **SHAP** explainability.
- `app.py`: Interactive **Streamlit** decision-support interface for estimating real-time shipment delay probability.
- `requirements.txt`: Python dependencies.

## Methodology
- **Leakage-Free Pipeline:** All scaling and one-hot encoding steps are encapsulated inside `StratifiedKFold` via `Pipeline` and `ColumnTransformer`.
- **Domain Feature Engineering:** `Cost_per_Gram`, `Discount_Ratio`, `Calls_per_Purchase`, `Is_Heavy_Item`.
- **Hyperparameter Tuning:** 25-trial Optuna TPE search (`max_depth=3`, `num_leaves=21`, `min_child_samples=46`, `learning_rate=0.0155`) improved both Accuracy and ROC-AUC while preventing overfitting.
- **Explainability:** `shap.TreeExplainer` quantifies the operational drivers behind delivery delays.

## Kaggle Results (5-Fold Stratified CV — Version #2)
- **Dataset:** 10,999 shipments (`59.67%` delayed / `40.33%` on-time)
- **LightGBM_Tuned (Optuna):** Accuracy `0.6850` | F1 `0.6617` | ROC-AUC `0.7440`
- **RandomForest:** Accuracy `0.6798` | F1 `0.6599` | ROC-AUC `0.7403`
- **LogisticRegression:** Accuracy `0.6584` | F1 `0.6872` | ROC-AUC `0.7356`
- **Kaggle Notebook (Public, Version #2):** https://www.kaggle.com/code/sarpbasdemir/e-commerce-shipping-delay-prediction-lightgbm-s

## Key Business Findings & Local Run
- **Primary Delay Drivers:** SHAP analysis shows that high `Discount_offered`, heavier `Weight_in_gms` (`>= 4,000g`), `Cost_of_the_Product`, and `Customer_care_calls` are the strongest predictors of late delivery.
- **Operational Action:** Flagging high-discount promotional shipments and heavy items for priority carrier routing before warehouse dispatch.

```bash
pip install -r requirements.txt
streamlit run app.py
```
