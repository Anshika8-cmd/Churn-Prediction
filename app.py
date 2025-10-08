from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd

# Flask app ko initialize karein
app = Flask(__name__)

# Pehle se banaye hue model pipeline ko load karein
try:
    model = joblib.load('churn_model.joblib')
except FileNotFoundError:
    print("Error: 'churn_model.joblib' file not found.")
    print("Please run 'train_model.py' first to create it.")
    exit()

# Homepage ke liye route
@app.route('/')
def home():
    return render_template('index.html')

# Prediction API ke liye route
@app.route('/predict', methods=['POST'])
def predict():
    # User se data lein
    data = request.get_json()

    # Data ko DataFrame mein convert karein
    input_df = pd.DataFrame([data])

    # Pipeline se prediction karein
    prediction = model.predict(input_df)
    probability = model.predict_proba(input_df)

    # Result ko format karein
    churn_probability = probability[0][1]
    result = 'Yes' if prediction[0] == 1 else 'No'

    # Result ko wapas browser ko bhejein
    return jsonify({
        'churn_prediction': result,
        'churn_probability': f'{churn_probability:.2f}'
    })

# Server ko start karein
if __name__ == '__main__':
    app.run(debug=True)