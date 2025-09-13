from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)
model = joblib.load('linear_model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    input_str = data['input']
    input_values = [float(x.strip()) for x in input_str.split(',')]
    prediction = model.predict([input_values])[0]  # Returns class label
    result = "Positive" if prediction == 1 else "Negative"
    return jsonify({'prediction': result})

if __name__ == '__main__':
    app.run(debug=True)