import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

# Load dataset
data = pd.read_csv("house_prices.csv")  # Make sure your CSV is in the same folder

X = data[["size_sqft", "bedrooms", "location"]]
y = data["price_in_lakhs"]

# Preprocessing for location (categorical)
preprocessor = ColumnTransformer(transformers=[
    ('cat', OneHotEncoder(handle_unknown='ignore'), ['location'])
])

# Create pipeline
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

# Train model
model_pipeline.fit(X, y)

# Save model
joblib.dump(model_pipeline, "house_price_model.pkl")
print("Model trained and saved successfully!")
