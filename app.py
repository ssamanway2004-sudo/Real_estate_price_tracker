from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained pipeline model
model = joblib.load("house_price_model.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        # Get form values
        size = float(request.form.get("size_sqft"))
        bedrooms = int(request.form.get("bedrooms"))
        location = request.form.get("location")

        # ✅ Prepare input as DataFrame
        input_df = pd.DataFrame([[size, bedrooms, location]],
                                columns=["size_sqft", "bedrooms", "location"])

        # Predict using the trained model
        pred = model.predict(input_df)[0]  # prediction in lakhs

        return render_template("result.html", price=pred, size=size,
                               bedrooms=bedrooms, location=location)
    else:
        return render_template("predict.html")

@app.route('/contact')
def contact():
    return render_template('contact.html')

if __name__ == "__main__":
    app.run(debug=True)
