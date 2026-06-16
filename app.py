from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import pickle

app = Flask(__name__)

# Load model and preprocessing files
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))


state_encoder = pickle.load(open("state_encoder.pkl", "rb"))
season_encoder = pickle.load(open("season_encoder.pkl", "rb"))
crop_encoder = pickle.load(open("crop_encoder.pkl", "rb"))

# Read dataset
crop_data = pd.read_csv("crop_data.csv")
rainfall_data = pd.read_csv("rainfall.csv")

# Remove spaces
crop_data["State_Name"] = crop_data["State_Name"].str.strip()
crop_data["District_Name"] = crop_data["District_Name"].str.strip()
crop_data["Season"] = crop_data["Season"].str.strip()
crop_data["Crop"] = crop_data["Crop"].str.strip()

# Dropdown values
states = sorted(crop_data["State_Name"].unique().tolist())
seasons = sorted(crop_data["Season"].unique().tolist())

# State -> District mapping
state_district_dict = {}

for state in states:
    districts = sorted(
        crop_data[
            crop_data["State_Name"] == state
        ]["District_Name"].unique().tolist()
    )

    state_district_dict[state] = districts

# State -> Crop mapping
state_crop_dict = {}

for state in states:
    crops = sorted(
        crop_data[
            crop_data["State_Name"] == state
        ]["Crop"].unique().tolist()
    )

    state_crop_dict[state] = crops


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict-page")
def predict_page():

    return render_template(
    "predict.html",
    states=states,
    seasons=seasons,
    state_crop_dict=state_crop_dict
)


@app.route("/predict", methods=["POST"])
def predict():

    state_name = request.form["state"]
    district_name = crop_data[
        crop_data["State_Name"] == state_name
    ]["District_Name"].mode()[0]
    season_name = request.form["season"]
    crop_name = request.form["crop"]

    crop_year =2025
    area = float(request.form["area"])

    annual_rainfall = rainfall_data[
        rainfall_data["YEAR"] == 2015
    ]["ANNUAL"].iloc[0]

    # Encoding

    state_code = state_encoder.transform(
        [state_name]
    )[0]

    season_code = season_encoder.transform(
        [season_name]
    )[0]

    crop_code = crop_encoder.transform(
        [crop_name]
    )[0]

    # Feature array

    features = np.array([[
    state_code,
    season_code,
    crop_code,
    area,
    annual_rainfall
]])

    # Scaling

    # Scaling

    features_scaled = scaler.transform(
        features
    )

    # Prediction

    prediction = model.predict(
        features_scaled
    )[0]
    result = round(prediction, 2)

    # Simple explanation

    if result < 1000:
     risk = "Low Expected Production"

    elif result < 5000:
     risk = "Average Expected Production"

    else:
     risk = "High Expected Production"


    return render_template(
        "result.html",
        result=result,
        risk=risk,
        state=state_name,
        crop=crop_name,
        season=season_name,
        area=area
    )


if __name__ == "__main__":
    app.run(debug=True)