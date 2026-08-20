# 🚗 Old Car Price Prediction System

A machine learning based web application that predicts the estimated selling price of used cars based on car name, manufacturing year, kilometers driven, fuel type, transmission, seller type, and ownership history.

The system uses a trained CatBoost Regression model with a Flask backend and a web-based frontend to provide real-time price predictions.

---

# 📌 Problem Statement

Buying or selling a used car can be difficult because the price depends on multiple factors such as the car model, age, mileage, fuel type, transmission, ownership history, and seller type.

Traditional methods require manually comparing multiple listings, which can be time-consuming and may not provide a consistent estimate.

This project aims to develop a machine learning based system that estimates the selling price of a used car using historical vehicle data.

---

# 🎯 Objectives

- Develop a machine learning model for used car price prediction.
- Analyze factors that affect used car prices.
- Create a simple web interface for entering vehicle information.
- Provide quick estimated selling prices.
- Integrate a machine learning model with a Flask web application.
- Handle categorical and numerical vehicle features.
- Provide a mileage warning for values outside the dataset range.

---

# ✨ Features

- Search and select a car from the available dataset.
- Enter manufacturing year.
- Enter kilometers driven.
- Select fuel type.
- Select seller type.
- Select transmission type.
- Select ownership history.
- Get an estimated selling price.
- Indian Rupee currency formatting.
- Dark mode interface.
- Car name search with dropdown suggestions.
- Input validation.
- Automatic feature generation.
- Mileage range warning.
- Flask REST API for predictions.
- CatBoost regression model for price estimation.

---

# 🛠️ Technologies Used

Frontend:
- HTML5
- CSS3
- JavaScript

Backend:
- Python
- Flask

Machine Learning:
- Pandas
- NumPy
- Scikit-learn
- CatBoost

Model Storage:
- CatBoost `.cbm` model format

---

# 🤖 Machine Learning Approach

The project uses CatBoost Regression to predict the selling price of used cars.

CatBoost was selected because it works well with tabular datasets and provides native support for categorical features. It can also learn complex relationships between vehicle characteristics without requiring extensive manual encoding of categorical values.

The target variable used for prediction is:

    selling_price

The model uses the following features:

- name
- model
- brand
- year
- car_age
- km_driven
- km_driven_log
- fuel
- seller_type
- transmission
- owner

---

# 🔧 Feature Engineering

Several additional features are created from the original dataset before training.

## Brand

The manufacturer is extracted from the complete car name.

For example, a vehicle beginning with `Maruti` is assigned the brand:

    Maruti

Special handling is also used for names such as `Land Rover`.

## Model

A model-level feature is extracted from the car name so that the model can distinguish between different vehicle families.

## Car Age

Car age is calculated using 2026 as the reference year:

    car_age = 2026 - manufacturing_year

The dataset contains vehicles manufactured up to 2020, so the application currently restricts the manufacturing year to the range supported by the dataset.

## Log-transformed Mileage

The kilometers driven feature is also transformed using:

    km_driven_log = log(1 + km_driven)

This transformation helps reduce the effect of the highly uneven mileage distribution in the dataset.

---

# 📊 Dataset

The project uses a used-car dataset containing information about vehicles and their historical selling prices.

Original dataset:

- 4,340 records
- 8 original columns

After removing duplicate records:

- 3,577 records
- 8 columns

Important vehicle features include:

| Feature | Description |
|---|---|
| name | Complete car name |
| year | Manufacturing year |
| km_driven | Distance travelled |
| fuel | Fuel type |
| seller_type | Type of seller |
| transmission | Manual or Automatic |
| owner | Previous ownership history |
| selling_price | Selling price |

Additional features such as brand, model, car age, and log-transformed mileage are generated during preprocessing.

Target variable:

    selling_price

---

# 🏗️ Project Structure

    old-car-price-prediction
    │
    ├── backend
    │   ├── app.py
    │   └── train_model.py
    │
    ├── frontend
    │   ├── index.html
    │   ├── script.js
    │   └── style.css
    │
    ├── dataset
    │   └── car data 4k.csv
    │
    ├── model
    │   └── car_price_model.cbm
    │
    ├── .gitignore
    └── README.md

---

# ⚙️ How To Run The Project

## 1. Clone Repository

    git clone https://github.com/YOUR_USERNAME/old-car-price-prediction.git

Go to the project directory:

    cd old-car-price-prediction

## 2. Install Dependencies

Install the required Python packages:

    pip install pandas numpy scikit-learn flask catboost

## 3. Train The Model

The repository already contains a trained model, so retraining is optional.

To retrain the model:

    cd backend
    python train_model.py

The trained model will be saved as:

    ../model/car_price_model.cbm

## 4. Start Flask Server

From the `backend` directory:

    python app.py

The Flask server will start on:

    http://127.0.0.1:5000

## 5. Open The Application

Open the following address in a web browser:

    http://127.0.0.1:5000

The Flask application serves the frontend and handles prediction requests through the backend API.

---

# 📈 Model Performance

The current CatBoost Regression model was evaluated using a training/testing split.

Current performance:

    Algorithm:
    CatBoost Regression

    Mean Absolute Error:
    ₹102,560.71

    R² Score:
    0.7967

The model provides reasonable price estimates based on the patterns present in the training dataset.

The prediction is an estimate and may vary from the actual market value of a vehicle.

---

# ⚠️ Problems Faced During Development

## 1. Car Name Feature Problem

Using only general vehicle information was not sufficient to distinguish between different cars.

For example:

- Maruti 800
- Toyota Fortuner

are completely different vehicles and can have very different prices.

To improve this, the model uses:

- Complete car name
- Brand
- Model

as categorical features.

This allows the model to learn differences between individual vehicles and model families.

## 2. Limited Dataset

Some vehicle models have relatively few records in the dataset.

Rare and uncommon vehicles therefore have fewer examples from which the model can learn.

Because the model learns from historical examples, predictions for vehicles with limited training data may be less accurate.

## 3. Price Variation

Used-car prices can vary significantly depending on:

- Manufacturing year
- Kilometers driven
- Vehicle condition
- Brand and model
- Ownership history
- Seller type
- Transmission
- Fuel type
- Location

The dataset does not contain every factor that affects the real-world resale value of a vehicle.

For example, it does not contain detailed information about:

- Accident history
- Vehicle condition
- Maintenance records
- Service history
- Location

Therefore, the model cannot account for these factors.

## 4. Mileage Distribution Problem

The dataset contains many more vehicles with normal mileage than vehicles with extremely high mileage.

The approximate mileage distribution is:

    Median: 60,000 km
    90th Percentile: 120,000 km
    95th Percentile: 140,000 km
    99th Percentile: 220,000 km
    Maximum: 806,599 km

Because there are relatively few examples at very high mileage levels, predictions at extremely high mileage may be less reliable.

The application therefore checks the entered mileage against the maximum mileage available in the dataset.

The maximum mileage is:

    806,599 km

If the user enters a value above this amount, the application displays a warning that the mileage is outside the range observed in the training dataset.

## 5. Car Age Feature

Car age is calculated using 2026 as the reference year:

    car_age = 2026 - manufacturing_year

The dataset contains vehicles manufactured up to 2020.

Therefore, the application currently limits the manufacturing year to 2020 because the model was trained using historical data containing vehicles only up to that year.

---

# 🚧 Limitations

- Prediction accuracy depends on the quality and size of the dataset.
- Vehicle condition is not considered.
- Accident history is not considered.
- Maintenance and service history are not considered.
- Location-based price differences are not considered.
- The dataset is limited in size.
- Rare vehicle models may have less accurate predictions.
- Very high mileage predictions may be less reliable because of limited training examples.
- The dataset contains vehicles manufactured only up to 2020.
- The model cannot predict the effect of features that are not present in the dataset.
- The predicted price is an estimate and is not a guaranteed market value.

---

# 🔮 Future Improvements

Possible future improvements include:

- Use a larger and more recent real-world dataset.
- Add location-based pricing.
- Include vehicle condition.
- Include accident history.
- Include insurance information.
- Include service and maintenance history.
- Add more vehicle specifications.
- Compare multiple machine learning algorithms.
- Improve handling of rare car models.
- Add prediction confidence or prediction intervals.
- Deploy the application online.
- Add a database for storing prediction history.
- Add charts for displaying vehicle price trends.
- Add historical price comparison for similar vehicles.

---

# 👨‍💻 Developer

Qutub Alam

BCA Final Year Project

---

# 📄 License

This project was created for educational and academic purposes.