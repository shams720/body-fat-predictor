from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load trained model
MODEL_PATH = 'models/body_fat_model.pkl'
model = None

def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        print("Model loaded successfully!")
    else:
        print("Model not found. Please train the model first.")

def classify_body_fat(body_fat_percentage, gender='male'):
    """Classify body fat percentage into health categories"""
    if gender.lower() == 'male':
        if body_fat_percentage < 6:
            return "Essential Fat", "danger"
        elif body_fat_percentage < 14:
            return "Athletic", "success"
        elif body_fat_percentage < 18:
            return "Fitness", "info"
        elif body_fat_percentage < 25:
            return "Average", "warning"
        else:
            return "Obese", "danger"
    else:  # female
        if body_fat_percentage < 14:
            return "Essential Fat", "danger"
        elif body_fat_percentage < 21:
            return "Athletic", "success"
        elif body_fat_percentage < 25:
            return "Fitness", "info"
        elif body_fat_percentage < 32:
            return "Average", "warning"
        else:
            return "Obese", "danger"

def get_recommendations(category):
    """Get health recommendations based on body fat category"""
    recommendations = {
        "Essential Fat": [
            "Your body fat is below healthy levels",
            "Consult with a healthcare professional or nutritionist",
            "Consider increasing caloric intake with healthy fats"
        ],
        "Athletic": [
            "Excellent body composition for athletic performance",
            "Maintain current exercise routine and balanced diet",
            "Focus on muscle maintenance and recovery"
        ],
        "Fitness": [
            "Good body fat range for general fitness",
            "Continue regular physical activity (3-5 times per week)",
            "Maintain balanced nutrition with adequate protein"
        ],
        "Average": [
            "Consider improving body composition",
            "Increase physical activity to 4-5 times per week",
            "Focus on strength training and cardiovascular exercise",
            "Monitor portion sizes and reduce processed foods"
        ],
        "Obese": [
            "Consult with a healthcare professional",
            "Start with low-impact exercises (walking, swimming)",
            "Consider working with a nutritionist for meal planning",
            "Set realistic goals for gradual body fat reduction"
        ]
    }
    return recommendations.get(category, ["Consult a healthcare professional"])

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/quick')
def quick_form():
    return render_template('quick_form.html')

@app.route('/accurate')
def accurate_form():
    return render_template('accurate_form.html')

@app.route('/predict/quick', methods=['POST'])
def predict_quick():
    try:
        # Get form data
        age = float(request.form['age'])
        weight = float(request.form['weight'])
        height = float(request.form['height'])
        abdomen = float(request.form['abdomen'])
        
        # Calculate BMI
        height_m = height / 100
        bmi = weight / (height_m ** 2)
        
        # Use average values for unmeasured features
        features = np.array([[age, weight, height, 37.5, 92.5, abdomen, 99.0, 
                             58.0, 38.0, 23.5, 32.0, 28.5, 18.0]])
        
        if model is None:
            load_model()
        
        if model is None:
            return render_template('error.html', message="Model not trained yet. Please run the notebook first.")
        
        # Predict
        body_fat = model.predict(features)[0]
        body_fat = max(0, min(50, body_fat))
        
        category, color = classify_body_fat(body_fat)
        recommendations = get_recommendations(category)
        
        return render_template('results.html', 
                             body_fat=round(body_fat, 2),
                             bmi=round(bmi, 2),
                             category=category,
                             color=color,
                             recommendations=recommendations,
                             mode='quick')
    except Exception as e:
        return render_template('error.html', message=f"Error: {str(e)}")

@app.route('/predict/accurate', methods=['POST'])
def predict_accurate():
    try:
        # Get all measurements
        age = float(request.form['age'])
        weight = float(request.form['weight'])
        height = float(request.form['height'])
        neck = float(request.form['neck'])
        chest = float(request.form['chest'])
        abdomen = float(request.form['abdomen'])
        hip = float(request.form['hip'])
        thigh = float(request.form['thigh'])
        knee = float(request.form['knee'])
        ankle = float(request.form['ankle'])
        biceps = float(request.form['biceps'])
        forearm = float(request.form['forearm'])
        wrist = float(request.form['wrist'])
        
        # Calculate BMI
        height_m = height / 100
        bmi = weight / (height_m ** 2)
        
        # Create feature array
        features = np.array([[age, weight, height, neck, chest, abdomen, hip, 
                             thigh, knee, ankle, biceps, forearm, wrist]])
        
        if model is None:
            load_model()
        
        if model is None:
            return render_template('error.html', message="Model not trained yet. Please run the notebook first.")
        
        # Predict
        body_fat = model.predict(features)[0]
        body_fat = max(0, min(50, body_fat))
        
        category, color = classify_body_fat(body_fat)
        recommendations = get_recommendations(category)
        
        return render_template('results.html', 
                             body_fat=round(body_fat, 2),
                             bmi=round(bmi, 2),
                             category=category,
                             color=color,
                             recommendations=recommendations,
                             mode='accurate')
    except Exception as e:
        return render_template('error.html', message=f"Error: {str(e)}")

@app.route('/insights')
def insights():
    return render_template('insights.html')

if __name__ == '__main__':
    load_model()
    app.run(debug=True, port=5000)
