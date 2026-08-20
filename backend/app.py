from flask import Flask,request,jsonify,send_from_directory
import pandas as pd
import numpy as np
from catboost import CatBoostRegressor

app=Flask(__name__)

MODEL_PATH="../model/car_price_model.cbm"
DATA_PATH="../dataset/car data 4k.csv"
FRONTEND_PATH="../frontend"

model=CatBoostRegressor()
model.load_model(MODEL_PATH)

df=pd.read_csv(DATA_PATH)
car_names=sorted(df["name"].dropna().astype(str).unique().tolist())
MAX_KM=float(df["km_driven"].max())
RELIABLE_KM=float(df["km_driven"].quantile(0.99))

categorical_features=[
    "name",
    "model",
    "brand",
    "fuel",
    "seller_type",
    "transmission",
    "owner"
]

def get_brand(name):
    if name.startswith("Land Rover"):
        return "Land Rover"
    return name.split()[0]

def get_model(name):
    parts=name.split()

    if parts[0]=="Land" and len(parts)>1:
        if len(parts)>2:
            return "Land Rover "+parts[2]
        return "Land Rover"

    if parts[0]=="Mercedes-Benz":
        if len(parts)>=3:
            return " ".join(parts[:3])
        return "Mercedes-Benz"

    if len(parts)>=2:
        return " ".join(parts[:2])

    return name

def make_input(name,year,km_driven,fuel,seller_type,transmission,owner):
    row=pd.DataFrame([{
        "name":name,
        "model":get_model(name),
        "year":year,
        "car_age":2026-year,
        "km_driven":km_driven,
        "km_driven_log": np.log1p(km_driven),
        "brand":get_brand(name),
        "fuel":fuel,
        "seller_type":seller_type,
        "transmission":transmission,
        "owner":owner
    }])

    for column in categorical_features:
        row[column]=row[column].astype(str)

    return row

def predict_with_km_constraint(base_input,requested_km):
    requested_km=float(requested_km)
    model_km=min(requested_km,MAX_KM)

    km_points=[
        1,
        5000,
        10000,
        20000,
        30000,
        40000,
        50000,
        60000,
        80000,
        100000,
        120000,
        150000,
        200000,
        250000,
        300000,
        400000,
        500000,
        600000,
        700000,
        MAX_KM
    ]

    km_points.append(model_km)
    km_points=sorted(set(km_points))

    rows=[]

    for km in km_points:
        row=base_input.copy()
        row["km_driven"]=km
        row["km_driven_log"]=np.log1p(km)
        rows.append(row)

    all_rows=pd.concat(rows,ignore_index=True)
    predictions=model.predict(all_rows)

    index=km_points.index(model_km)

    return max(0,float(predictions[index]))

@app.route("/")
def home():
    return send_from_directory(FRONTEND_PATH,"index.html")

@app.route("/<path:path>")
def frontend_files(path):
    return send_from_directory(FRONTEND_PATH,path)

@app.route("/cars",methods=["GET"])
def cars():
    search=request.args.get("search","").strip().lower()

    if search:
        results=[
            name for name in car_names
            if search in name.lower()
        ]
    else:
        results=car_names

    return jsonify(results)

@app.route("/predict",methods=["POST"])
def predict():
    try:
        data=request.get_json()

        name=data["name"]
        year=int(data["year"])
        km_driven=float(data["km_driven"])
        fuel=str(data["fuel"])
        seller_type=str(data["seller_type"])
        transmission=str(data["transmission"])
        owner=str(data["owner"])

        if name not in car_names:
            return jsonify({"error":"Car not found"}),400

        if year<1900 or year>2020:
            return jsonify({"error":"Invalid year"}),400

        if km_driven<0:
            return jsonify({"error":"Kilometres driven cannot be negative"}),400

        input_data=make_input(
            name,
            year,
            km_driven,
            fuel,
            seller_type,
            transmission,
            owner
        )

        predicted_price=predict_with_km_constraint(
            input_data,
            km_driven
        )

        response={
        "predicted_price":round(predicted_price,2),
        "max_dataset_km":int(MAX_KM)
    }

        if km_driven>RELIABLE_KM:
            response["warning"]=(
                f"This mileage is above the reliable prediction range "
                f"({int(RELIABLE_KM):,} km). "
                f"The model has limited training data above this mileage, "
                f"so the prediction may be less accurate."
            )

        return jsonify(response)

    except Exception as e:
        return jsonify({"error":str(e)}),400

if __name__=="__main__":
    app.run(debug=True)