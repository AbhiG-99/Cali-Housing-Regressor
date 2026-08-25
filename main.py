import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint



#Load the Dataset
housing=pd.read_csv('housing.csv')

# Create a stratified test set
housing['income_cat']=pd.cut(housing['median_income'],bins=[0.0,1.5,3.0,4.5,6.0,np.inf],
                         labels=[1,2,3,4,5])

split=StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

for train_index, test_index in split.split(housing, housing['income_cat']):
    strat_train_set=housing.loc[train_index].drop('income_cat', axis=1)
    strat_test_set=housing.loc[test_index].drop('income_cat', axis=1)

# Create a copy of training data
housing=strat_train_set.copy()

# --- EDA visualizations (on training data only, to avoid peeking at the test set) ---

# 1. Geographic scatter plot: where are homes located, and how does price vary by location?
plt.figure(figsize=(10, 7))
scatter = plt.scatter(
    housing['longitude'], housing['latitude'],
    alpha=0.4, s=housing['population']/100,
    c=housing['median_house_value'], cmap='viridis'
)
plt.colorbar(scatter, label='Median House Value ($)')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.title('California Housing: Location vs. Price (bubble size = population)')
plt.tight_layout()
plt.savefig('eda_geographic_scatter.png', dpi=120)
plt.close()

# 2. Correlation heatmap: which numeric features correlate most with price?
corr_matrix = housing.drop('ocean_proximity', axis=1).corr()
plt.figure(figsize=(9, 7))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Correlation Heatmap of Numeric Features')
plt.tight_layout()
plt.savefig('eda_correlation_heatmap.png', dpi=120)
plt.close()

# 3. Median income distribution: shows why we stratified the train/test split on this
plt.figure(figsize=(8, 5))
housing['median_income'].hist(bins=50)
plt.xlabel('Median Income (tens of thousands $)')
plt.ylabel('Count')
plt.title('Distribution of Median Income')
plt.tight_layout()
plt.savefig('eda_income_distribution.png', dpi=120)
plt.close()

print("Saved EDA plots: eda_geographic_scatter.png, eda_correlation_heatmap.png, eda_income_distribution.png")
print("\nTop correlations with median_house_value:")
print(corr_matrix['median_house_value'].sort_values(ascending=False))

# Seperate features and labels
housing_labels=housing['median_house_value'].copy()
housing=housing.drop('median_house_value', axis=1)

print(housing, housing_labels)

# Feature engineering: ratio features often carry more signal than raw counts
housing['rooms_per_household']=housing['total_rooms']/housing['households']
housing['bedrooms_per_room']=housing['total_bedrooms']/housing['total_rooms']
housing['population_per_household']=housing['population']/housing['households']

# Seperate numerical and categorical columns
num_attribs=housing.drop('ocean_proximity', axis=1).columns.tolist()
cat_attribs=['ocean_proximity']

# Make the pipeline for numerical columns
num_pipeline=Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Make the pipeline for categorical columns
cat_pipeline=Pipeline([
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# Construct full pipeline
full_pipeline=ColumnTransformer([
    ('num', num_pipeline, num_attribs),
    ('cat', cat_pipeline, cat_attribs)
])


# Transform the data
housing_prepared=full_pipeline.fit_transform(housing)

print(housing_prepared.shape)


# Training the model

# Linear regression model
lin_reg=LinearRegression()
lin_reg.fit(housing_prepared, housing_labels)
lin_rmses=-cross_val_score(lin_reg, housing_prepared, housing_labels, scoring='neg_root_mean_squared_error',cv=10)
print("Linear Regression RMSE (10-fold CV):")
print(pd.Series(lin_rmses).describe())

# Decision tree model
dec_reg=DecisionTreeRegressor(random_state=42)
dec_reg.fit(housing_prepared, housing_labels)
dec_rmses=-cross_val_score(dec_reg, housing_prepared, housing_labels, scoring='neg_root_mean_squared_error',cv=10)
print("Decision Tree RMSE (10-fold CV):")
print(pd.Series(dec_rmses).describe())

# Random Forest model (default hyperparameters, for comparison against the tuned version below)
random_forest_reg=RandomForestRegressor(random_state=42)
random_forest_reg.fit(housing_prepared, housing_labels)
random_forest_rmses=-cross_val_score(random_forest_reg, housing_prepared, housing_labels, scoring='neg_root_mean_squared_error',cv=10)
print("Random Forest RMSE (10-fold CV, default params):")
print(pd.Series(random_forest_rmses).describe())

# --- Hyperparameter tuning ---
# Search over key Random Forest hyperparameters to see if we can beat the default-params score above.
param_distribs={
    'n_estimators': randint(low=50, high=120),
    'max_features': randint(low=2, high=10),
    'max_depth': randint(low=10, high=25),
    'min_samples_split': randint(low=2, high=10),
    'min_samples_leaf': randint(low=1, high=5),
}

random_search=RandomizedSearchCV(
    RandomForestRegressor(random_state=42),
    param_distributions=param_distribs,
    n_iter=6,
    cv=3,
    scoring='neg_root_mean_squared_error',
    random_state=42,
    n_jobs=1,
)
random_search.fit(housing_prepared, housing_labels)

print("\nBest hyperparameters found:")
print(random_search.best_params_)
print(f"Best CV RMSE: {-random_search.best_score_:.2f}")

best_random_forest=random_search.best_estimator_

# --- Final evaluation on the held-out test set ---
# Use the tuned Random Forest as our final model.
X_test = strat_test_set.drop('median_house_value', axis=1)
y_test = strat_test_set['median_house_value'].copy()

X_test['rooms_per_household']=X_test['total_rooms']/X_test['households']
X_test['bedrooms_per_room']=X_test['total_bedrooms']/X_test['total_rooms']
X_test['population_per_household']=X_test['population']/X_test['households']

X_test_prepared = full_pipeline.transform(X_test)
final_preds = best_random_forest.predict(X_test_prepared)
final_rmse = root_mean_squared_error(y_test, final_preds)
print(f"\nFinal tuned Random Forest RMSE on held-out test set: {final_rmse:.2f}")
