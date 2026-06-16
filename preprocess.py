import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import (train_test_split, cross_val_score, GridSearchCV )

from sklearn.preprocessing import (
LabelEncoder,
StandardScaler,
PolynomialFeatures
)

from sklearn.linear_model import LinearRegression

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
mean_absolute_error,
mean_squared_error,
r2_score
)

# Load dataset
crop_data = pd.read_csv("crop_data.csv")
rainfall_data = pd.read_csv("rainfall.csv")

# Remove missing values
crop_data.dropna(inplace=True)

# Remove duplicates
crop_data.drop_duplicates(inplace=True)

# Clean text columns
crop_data["State_Name"] = crop_data["State_Name"].str.strip()
crop_data["District_Name"] = crop_data["District_Name"].str.strip()
crop_data["Season"] = crop_data["Season"].str.strip()
crop_data["Crop"] = crop_data["Crop"].str.strip()

# Remove invalid values
crop_data.replace([np.inf, -np.inf],np.nan,inplace=True)
crop_data.dropna(inplace=True)

# Remove outliers using IQR
Q1 = crop_data["Production"].quantile(0.25)
Q3 = crop_data["Production"].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
crop_data = crop_data[
(crop_data["Production"] >= lower)
&
(crop_data["Production"] <= upper)
]

# Label Encoding
state_encoder = LabelEncoder()
district_encoder = LabelEncoder()
season_encoder = LabelEncoder()
crop_encoder = LabelEncoder()

crop_data["State_Code"] = state_encoder.fit_transform(
crop_data["State_Name"]
)
crop_data["District_Code"] = district_encoder.fit_transform(
crop_data["District_Name"]
)
crop_data["Season_Code"] = season_encoder.fit_transform(
crop_data["Season"]
)
crop_data["Crop_Code"] = crop_encoder.fit_transform(
crop_data["Crop"]
)

rainfall_data = rainfall_data[
    ["YEAR", "ANNUAL"]
]

rainfall_data.columns = [
    "Crop_Year",
    "Annual_Rainfall"
]

crop_data = crop_data.merge(
    rainfall_data,
    on="Crop_Year",
    how="left"
)
# Features

X = crop_data[
    [
    "State_Code",
    "Season_Code",
    "Crop_Code",
    "Area",
    "Annual_Rainfall"
    ]
]

# Target

y = crop_data["Production"]

print("\nDataset Shape:")
print(crop_data.shape)

print("\nFeatures Used:")
print(X.columns.tolist())

# Feature Scaling

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# Train Test Split

X_train, X_test, y_train, y_test = train_test_split(
X_scaled,
y,
test_size=0.2,
random_state=42
)

results = []

# Polynomial Regression

poly = PolynomialFeatures(
degree=2,
include_bias=False
)

X_poly = poly.fit_transform(X_scaled)

X_train_poly, X_test_poly, y_train_poly, y_test_poly = train_test_split(
X_poly,
y,
test_size=0.2,
random_state=42
)

poly_model = LinearRegression()

poly_model.fit(
X_train_poly,
y_train_poly
)

poly_pred = poly_model.predict(
X_test_poly
)

poly_r2 = r2_score(
y_test_poly,
poly_pred
)

results.append(
["Polynomial Regression", poly_r2]
)

# Random Forest Regression

# Hyperparameter Tuning using GridSearchCV

rf = RandomForestRegressor(
    n_estimators=20,
    max_depth=6,
    random_state=42
)
rf.fit(
    X_train,
    y_train
)

rf_pred = rf.predict(
    X_test
)

rf_r2 = r2_score(
    y_test,
    rf_pred
)

results.append(
    ["Random Forest", rf_r2]
)

# Model Comparison

results_df = pd.DataFrame(
results,
columns=[
"Model",
"R2 Score"
]
)

print("\nModel Comparison")
print(results_df)

best_row = results_df.loc[
results_df["R2 Score"].idxmax()
]

print("\nBest Model:")
print(best_row["Model"])

print(
"Best R2 Score:",
round(best_row["R2 Score"], 4)
)

# Evaluation Metrics

mae = mean_absolute_error(
y_test,
rf_pred
)

mse = mean_squared_error(
y_test,
rf_pred
)

rmse = np.sqrt(mse)

r2 = r2_score(
y_test,
rf_pred
)

accuracy = r2 * 100

n = len(y_test)
p = X.shape[1]

adjusted_r2 = 1 - (
((1 - r2) * (n - 1))
/
(n - p - 1)
)

train_score = rf.score(
X_train,
y_train
)

test_score = rf.score(
X_test,
y_test
)

print("\n===== Final Evaluation =====")

print(
"Accuracy:",
round(accuracy, 2),
"%"
)

print(
"MAE:",
round(mae, 4)
)

print(
"MSE:",
round(mse, 4)
)

print(
"RMSE:",
round(rmse, 4)
)

print(
"R2 Score:",
round(r2, 4)
)

print(
"Training Score:",
round(train_score, 4)
)

print(
"Testing Score:",
round(test_score, 4)
)

# Save model files

pickle.dump(
rf,
open("model.pkl", "wb")
)

pickle.dump(
scaler,
open("scaler.pkl", "wb")
)

pickle.dump(
state_encoder,
open("state_encoder.pkl", "wb")
)

pickle.dump(
season_encoder,
open("season_encoder.pkl", "wb")
)

pickle.dump(
crop_encoder,
open("crop_encoder.pkl", "wb")
)

print("\nRandom Forest model saved successfully")
print("Dataset Shape:", crop_data.shape)