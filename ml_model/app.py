from flask import Flask, request, jsonify, current_app
import pickle
import numpy as np
import statistics
import os
import json
from flask_cors import CORS
import logging

# Configure logging
logging.basicConfig(level=logging.DEBUG)

# Initialize Flask app first
app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Load trained models and data dictionary
def load_models():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    logging.info(f"📂 Loading models from directory: {current_dir}")
    model_files = {
        "rf_model.pkl": "Random Forest model",
        "nb_model.pkl": "Naive Bayes model",
        "svm_model.pkl": "SVM model",
        "data_dict.pkl": "Data dictionary"
    }
    models = {}

    try:
        for file_name, model_name in model_files.items():
            file_path = os.path.join(current_dir, file_name)
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"{model_name} file not found at {file_path}")
            
            with open(file_path, "rb") as f:
                models[file_name.replace(".pkl", "")] = pickle.load(f)
                logging.info(f"✅ {model_name} loaded successfully")
        
        logging.info("✅ All Models and Data Dictionary Loaded Successfully!")
        return models
    except Exception as e:
        logging.error(f"❌ Error loading models: {e}")
        raise

# Global models dictionary
models = {}

# Load models when the application starts
try:
    models = load_models()
    logging.info("✅ Models loaded successfully into global variables")
except Exception as e:
    logging.error(f"❌ Failed to load models: {str(e)}")

@app.route('/')
def home():
    return "Disease Prediction API is Running!"

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Log request details
        logging.info("📌 Request received from: %s", request.remote_addr)
        logging.info("📌 Request headers: %s", dict(request.headers))
        logging.info("📌 Request data: %s", request.get_data(as_text=True))
        
        # Get symptoms from request
        data = request.get_json()
        logging.info("📌 Parsed JSON Data: %s", data)

        if not data:
            logging.error("❌ No JSON data received")
            return jsonify({"error": "No data received. Please enter your symptoms."}), 400
        if "symptoms" not in data:
            logging.error("❌ Missing 'symptoms' field in request")
            return jsonify({"error": "Missing symptoms field. Please enter your symptoms."}), 400
        if not data["symptoms"]:
            logging.error("❌ Empty symptoms string")
            return jsonify({"error": "Please enter some symptoms."}), 400

        # Parse and clean symptoms
        raw_symptoms = data["symptoms"].lower().replace(';', ',').split(',')
        symptoms = [symptom.strip() for symptom in raw_symptoms if symptom.strip()]
        logging.info("📌 Parsed symptoms: %s", symptoms)
        
        # Require at least 3 symptoms for accurate prediction
        if len(symptoms) < 3:
            logging.warning("⚠️ Less than 3 symptoms provided")
            return jsonify({"error": "Please provide at least 3 symptoms for more accurate prediction. Separate symptoms by commas. Example: fever, cough, headache"}), 400

        # Check if symptoms are in our dictionary
        valid_symptoms = []
        unknown_symptoms = []
        for symptom in symptoms:
            if symptom in models['data_dict']["symptom_index"]:
                valid_symptoms.append(symptom)
            else:
                unknown_symptoms.append(symptom)
        
        if unknown_symptoms:
            logging.warning(f"⚠️ Unknown symptoms: {unknown_symptoms}")
            return jsonify({
                "error": f"Some symptoms were not recognized: {', '.join(unknown_symptoms)}. Please check your spelling or choose from known symptoms."
            }), 400

        symptoms = valid_symptoms
        logging.info(f"✅ Valid symptoms: {symptoms}")

        # Create input data with all 0s using loaded data dictionary
        input_data = [0] * len(models['data_dict']["symptom_index"])
        for symptom in symptoms:
            index = models['data_dict']["symptom_index"].get(symptom)  # Safely get index
            if index is not None:
                input_data[index] = 1
                logging.info(f"✅ Symptom '{symptom}' found at index {index}")
            else:
                logging.warning(f"⚠️ Warning: '{symptom}' not found in symptom index!")

        # Convert input to array
        input_data = np.array(input_data).reshape(1, -1)
        logging.info("📌 Input data shape: %s", input_data.shape)

        # Check if models are loaded
        required_models = ['rf_model', 'nb_model', 'svm_model', 'data_dict']
        if not all(model in models for model in required_models):
            logging.error("❌ Models not properly loaded")
            return jsonify({"error": "Models not properly loaded. Please restart the server."}), 500

        try:
            # Generate predictions
            rf_prediction = models['data_dict']["predictions_classes"][models['rf_model'].predict(input_data)[0]]
            nb_prediction = models['data_dict']["predictions_classes"][models['nb_model'].predict(input_data)[0]]
            svm_prediction = models['data_dict']["predictions_classes"][models['svm_model'].predict(input_data)[0]]

            # Final prediction using mode
            final_prediction = statistics.mode([rf_prediction, nb_prediction, svm_prediction])

            predictions = {
                "rf_model_prediction": rf_prediction,
                "naive_bayes_prediction": nb_prediction,
                "svm_model_prediction": svm_prediction,
                "final_prediction": final_prediction
            }

            logging.info("📌 Prediction Response: %s", predictions)
            return jsonify(predictions)
        except Exception as e:
            logging.error("❌ Error making prediction: %s", str(e))
            return jsonify({"error": f"Error making prediction: {str(e)}"}), 500

    except Exception as e:
        logging.error("❌ Error in Prediction: %s", str(e))
        return jsonify({"error": f"Server error: {str(e)}"}), 500

@app.route('/symptoms', methods=['GET'])
def get_symptoms():
    """Get a list of all valid symptoms"""
    try:
        if 'data_dict' not in models:
            return jsonify({"error": "Symptom data not loaded"}), 500
            
        symptoms = list(models['data_dict']["symptom_index"].keys())
        symptoms.sort()  # Sort alphabetically
        return jsonify({"symptoms": symptoms})
    except Exception as e:
        logging.error(f"❌ Error getting symptoms list: {e}")
        return jsonify({"error": "Failed to get symptoms list"}), 500

@app.route('/predict_health', methods=['POST'])
def predict_health():
    """Health prediction based on vital signs (Age, BMI, Blood Pressure, Heart Rate, Blood Sugar, Cholesterol)"""
    try:
        logging.info("📌 Health Prediction Request received from: %s", request.remote_addr)
        data = request.get_json()
        logging.info("📌 Health Data: %s", data)

        if not data:
            logging.error("❌ No JSON data received")
            return jsonify({"error": "No health data received"}), 400

        # Extract health vitals
        required_fields = ["Age", "BMI", "Blood Pressure", "Heart Rate", "Blood Sugar", "Cholesterol"]
        for field in required_fields:
            if field not in data:
                return jsonify({"error": f"Missing field: {field}"}), 400

        age = float(data["Age"])
        bmi = float(data["BMI"])
        bp = float(data["Blood Pressure"])
        heart_rate = float(data["Heart Rate"])
        blood_sugar = float(data["Blood Sugar"])
        cholesterol = float(data["Cholesterol"])

        # Classify health status based on vitals
        if bmi < 25 and bp < 120 and heart_rate < 80 and blood_sugar < 100 and cholesterol < 200:
            health_condition = "Healthy"
        elif bmi < 30 and bp < 140 and heart_rate < 90 and blood_sugar < 130 and cholesterol < 250:
            health_condition = "At Risk"
        else:
            health_condition = "High Risk"

        # Determine specific health risks
        health_risks = []
        if bmi >= 30:
            health_risks.append("Obesity")
        elif 25 <= bmi < 30:
            health_risks.append("Overweight")
        if bp >= 140:
            health_risks.append("Hypertension")
        elif 120 <= bp < 140:
            health_risks.append("Pre-Hypertension")
        if blood_sugar >= 130:
            health_risks.append("Diabetes Risk")
        elif 100 <= blood_sugar < 130:
            health_risks.append("Pre-Diabetes")
        if cholesterol >= 240:
            health_risks.append("High Cholesterol")
        elif 200 <= cholesterol < 240:
            health_risks.append("Borderline High Cholesterol")
        if heart_rate > 100:
            health_risks.append("Elevated Heart Rate")

        risk_message = ", ".join(health_risks) if health_risks else "No significant health risks detected."

        response = {
            "Predicted Health Condition": health_condition,
            "Health Risk": risk_message,
            "BMI": bmi,
            "Blood Pressure": bp,
            "Blood Sugar": blood_sugar,
            "Cholesterol": cholesterol,
            "Heart Rate": heart_rate
        }

        logging.info("📌 Health Prediction Response: %s", response)
        return jsonify(response)

    except ValueError as e:
        logging.error(f"❌ Invalid data type: {e}")
        return jsonify({"error": "Invalid data format. Please provide numeric values."}), 400
    except Exception as e:
        logging.error(f"❌ Error in health prediction: {e}")
        return jsonify({"error": f"Server error: {str(e)}"}), 500

@app.route('/test', methods=['GET'])
def test():
    return jsonify({
        "status": "API is running",
        "models_loaded": all(model in models for model in ['rf_model', 'nb_model', 'svm_model', 'data_dict'])
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
