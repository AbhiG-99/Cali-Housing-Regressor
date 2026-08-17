# California Housing Price Predictor

A machine learning pipeline that predicts median house values in California using the classic California Housing dataset. Built as a hands-on project to practice the end-to-end ML workflow: stratified sampling, preprocessing pipelines, and comparing regression models.

## Dataset

The dataset (`housing.csv`) contains ~20,600 records of California housing data from the 1990 census, including location (latitude/longitude), housing age, room counts, population, income, and proximity to the ocean.

## Approach

1. **Stratified train/test split** — split on income category (`median_income` binned into 5 groups) to ensure the test set is representative of the overall income distribution, rather than a purely random split.
2. **Preprocessing pipeline** (via `ColumnTransformer`):
   - Numerical features: median imputation + standard scaling
   - Categorical feature (`ocean_proximity`): one-hot encoding
3. **Model comparison** using 10-fold cross-validation on the training set:
   - Linear Regression
   - Decision Tree Regressor
   - Random Forest Regressor
4. **Final evaluation** of the best-performing model (Random Forest) on the held-out test set.

## Feature engineering

Added three ratio features, which often carry more signal than raw counts:
- `rooms_per_household`
- `bedrooms_per_room`
- `population_per_household`

## Results

| Model | Mean CV RMSE |
|---|---|
| Linear Regression | ~68,400 |
| Decision Tree | ~70,700 |
| Random Forest | ~50,300 |

**Final Random Forest RMSE on the test set: ~48,400**

Random Forest clearly outperforms the other two, which is expected — it captures non-linear relationships and reduces overfitting compared to a single decision tree.

Interestingly, the engineered ratio features improved Linear Regression but slightly hurt the tree-based models. This makes sense: trees can already learn non-linear interactions between raw features (e.g. rooms vs. households) on their own, so explicit ratio features mainly help models that can't discover those interactions themselves, like linear regression.

## Next steps

- Hyperparameter tuning with `RandomizedSearchCV` / `GridSearchCV`
- Try gradient boosting models (XGBoost / LightGBM)
- Add EDA visualizations (geographic scatter of prices, correlation heatmap)

## Running it

```bash
pip install pandas numpy scikit-learn
python main.py
```

## Notes

This project is based on the dataset and workflow popularized by *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow* by Aurélien Géron. It's a learning/practice project — see commit history for the iteration from baseline to fixed pipeline.
