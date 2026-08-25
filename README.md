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

## Exploratory Data Analysis

Three plots are generated from the training data (test set is never touched, even for plotting):

**Geographic scatter** — house prices plotted by location, bubble size = population. Shows the classic California shape, with clear price premiums along the coast (SF Bay Area, LA).

![Geographic scatter of housing prices](eda_geographic_scatter.png)

**Correlation heatmap** — `median_income` is by far the strongest predictor of price (0.69 correlation). Also notable: `total_rooms`, `total_bedrooms`, `population`, and `households` are all highly correlated with *each other* (0.86–0.98), which is exactly why the engineered ratio features (below) add more signal than the raw counts.

![Correlation heatmap](eda_correlation_heatmap.png)

**Median income distribution** — right-skewed with a hard cap around $150k (visible spike at the top bin), which is why the train/test split is stratified on this feature rather than randomly split.

![Median income distribution](eda_income_distribution.png)

Run `python main.py` to regenerate these plots.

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

## Hyperparameter tuning

Tuned the Random Forest using `RandomizedSearchCV` over `n_estimators`, `max_features`, `max_depth`, `min_samples_split`, and `min_samples_leaf`.

| Model | Test RMSE |
|---|---|
| Random Forest (default params) | ~48,400 |
| Random Forest (tuned) | ~48,100 |

Best params found: `max_depth=14, max_features=8, min_samples_leaf=2, min_samples_split=4, n_estimators=73`

The improvement here is modest because the search was limited to 6 iterations / 3-fold CV to keep runtime reasonable. A wider search (`n_iter=30-50`, `cv=5`) would likely find a better configuration — worth revisiting with more compute.

## Next steps

- Wider hyperparameter search (`GridSearchCV` around the best `RandomizedSearchCV` region)
- Try gradient boosting models (XGBoost / LightGBM)
- Feature importance plot from the final Random Forest
- Save the trained model with `joblib` for reuse without retraining

## Running it

```bash
pip install pandas numpy scikit-learn
python main.py
```

## Notes

This project is based on the dataset and workflow popularized by *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow* by Aurélien Géron. It's a learning/practice project — see commit history for the iteration from baseline to fixed pipeline.
