
from flask import Flask, request, jsonify
import pickle
import numpy as np

# 1. Create Flask application
app = Flask(__name__)

# 2. Load trained machine learning model
with open('classifier.pickle', 'rb') as file:
    local_classifier = pickle.load(file)

# 3. Load scaler
with open('sc.pickle', 'rb') as file:
    local_scaler = pickle.load(file)


# 4. Create API endpoint
@app.route('/model', methods=['POST'])
def hello_world():

    try:
        # Get JSON data from request
        request_data = request.get_json(force=True)

        # Extract input values
        age = float(request_data['age'])
        salary = float(request_data['salary'])

        # Convert input into NumPy 2D array
        input_data = np.array([[age, salary]])

        # Scale input data
        scaled_data = local_scaler.transform(input_data)

        # Make prediction
        prediction = local_classifier.predict(scaled_data)

        # Get prediction probabilities
        probabilities = local_classifier.predict_proba(scaled_data)

        # Extract model name
        model_name = request_data.get('model', 'Classifier')

        # Return prediction
        return jsonify({
            'model': model_name,
            'age': age,
            'salary': salary,
            'prediction': int(prediction[0]),
            'probabilities': probabilities[0].tolist()
        })

    except (KeyError, TypeError, ValueError) as error:
        return jsonify({'error': str(error)}), 400


# 5. Run Flask application
if __name__ == '__main__':
    app.run(
        host='127.0.0.1',
        port=5000,
        debug=False,
        use_reloader=False
    )
