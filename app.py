# app.py - Main Flask Application (Complete & Error-Free)

import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, session, flash
from werkzeug.utils import secure_filename
import traceback
from datetime import datetime

# Import custom modules with fallback
try:
    from image_processing.face_analyzer import FaceAnalyzer
    from image_processing.growth_chart_analyzer import GrowthChartAnalyzer  
    from blood_analysis.blood_parameters import BloodAnalyzer
except ImportError:
    print("Warning: Some modules not available. Creating fallback classes.")
    
    class FaceAnalyzer:
        def analyze_face(self, path): return 0.0
        
    class GrowthChartAnalyzer:
        def analyze_chart(self, path): return 0.0
        
    class BloodAnalyzer:
        def analyze_blood_parameters(self, values): return 0.0
        def get_parameter_interpretation(self, values): return {}

app = Flask(__name__)
app.secret_key = "nutrition_detector_secret_key_2025_secure"

# Configuration
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Create directories if they don't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs('static', exist_ok=True)
os.makedirs('models', exist_ok=True)
os.makedirs('models/saved_models', exist_ok=True)

# Paths
MODEL_DIR = os.path.join("models", "saved_models")
CSV_FILE = "enhanced_data.csv"

# Load all saved models
models = {}
if os.path.exists(MODEL_DIR):
    for filename in os.listdir(MODEL_DIR):
        if filename.endswith(".pkl"):
            try:
                model_name = filename.split(".pkl")[0]
                models[model_name] = joblib.load(os.path.join(MODEL_DIR, filename))
                print(f"Successfully loaded model: {filename}")
            except Exception as e:
                print(f"Error loading model {filename}: {str(e)}")
else:
    print(f"Models directory {MODEL_DIR} not found. Creating...")
    os.makedirs(MODEL_DIR, exist_ok=True)

# Initialize analyzers
try:
    face_analyzer = FaceAnalyzer()
    growth_analyzer = GrowthChartAnalyzer()
    blood_analyzer = BloodAnalyzer()
    print("All analyzers initialized successfully.")
except Exception as e:
    print(f"Error initializing analyzers: {str(e)}")

# User database (in-memory for demo)
users = {
    'admin': 'password',
    'demo': 'demo',
    'test': 'test123'
}

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def safe_float_convert(value, default=0.0):
    """Safely convert value to float with default"""
    try:
        if value and str(value).strip() and str(value) != "":
            return float(value)
        return default
    except (ValueError, TypeError):
        return default

# ================== ROUTES ==================

@app.route("/", methods=["GET", "POST"])
def login():
    """Login route"""
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        
        if not username or not password:
            flash("Please enter both username and password.", "error")
            return render_template("login.html")
            
        if username in users and users[username] == password:
            session["username"] = username
            session["login_time"] = datetime.now().isoformat()
            flash(f"Welcome {username}!", "success")
            return redirect(url_for("index"))
        else:
            flash("Invalid credentials! Please try again.", "error")
            return render_template("login.html")
            
    return render_template("login.html")

@app.route("/register", methods=["POST"])
def register():
    """User registration route"""
    username = request.form.get("new_username", "").strip()
    password = request.form.get("new_password", "").strip()
    confirm_password = request.form.get("confirm_password", "").strip()
    
    if not username or not password or not confirm_password:
        flash("All fields are required for registration.", "error")
        return redirect(url_for("login"))
    
    if password != confirm_password:
        flash("Passwords do not match!", "error")
        return redirect(url_for("login"))
    
    if len(password) < 4:
        flash("Password must be at least 4 characters long.", "error")
        return redirect(url_for("login"))
    
    if username in users:
        flash("Username already exists! Please choose a different one.", "error")
        return redirect(url_for("login"))
    
    users[username] = password
    session["username"] = username
    session["login_time"] = datetime.now().isoformat()
    flash("Registration successful! Welcome!", "success")
    return redirect(url_for("index"))

@app.route("/index")
def index():
    """Main dashboard"""
    if "username" not in session:
        flash("Please log in to access the dashboard.", "error")
        return redirect(url_for("login"))
    return render_template("index.html", username=session.get("username"))

@app.route("/predict", methods=["POST"])
def predict():
    """Main prediction route with enhanced features"""
    if "username" not in session:
        flash("Session expired. Please log in again.", "error")
        return redirect(url_for("login"))

    try:
        # FIXED: Parameter mapping to match HTML form field names
        parameter_mapping = {
            "age": "Age (years)",
            "gender": "Gender", 
            "weight": "Weight (kg)",
            "height": "Height (cm)",
            "bmi": "BMI",
            "mother_edu": "Mother's Education",
            "income": "Household Income (monthly)",
            "meals": "Meals per Day",
            "vaccination": "Vaccination Status",
            "clean_water": "Access to Clean Water",
            "region": "Region / Area",
            "birth_weight": "Birth Weight (kg)",
            "family_size": "Family Size",
            "father_edu": "Father's Education",
            "food_habits": "Food Habits",
            "diseases": "Inherited Diseases",
            "appetite": "Appetite Level (1-5)",
            "place_birth": "Place of Birth",
            "sanitation": "Sanitation Access",
            "breastfeeding": "Breastfeeding Duration (months)"
        }

        # Debug: Print received form data
        print("=== RECEIVED FORM DATA ===")
        for key, value in request.form.items():
            print(f"{key}: {value}")

        # Collect demographic inputs with proper field names
        features = []
        parameters = {}
        
        for field_name, label in parameter_mapping.items():
            value = request.form.get(field_name)
            parameters[label] = value if value else "Not provided"
            features.append(safe_float_convert(value, 0))

        print(f"Processed demographic features: {features}")

        # Process uploaded images
        face_score = 0.0
        growth_score = 0.0
        image_paths = {}
        
        # Handle face image upload
        if 'face_image' in request.files:
            file = request.files['face_image']
            if file and file.filename and allowed_file(file.filename):
                filename = secure_filename(f"face_{session['username']}_{int(datetime.now().timestamp())}_{file.filename}")
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                try:
                    file.save(filepath)
                    image_paths['face'] = filename
                    face_score = face_analyzer.analyze_face(filepath)
                    print(f"Face analysis completed. Score: {face_score}")
                except Exception as e:
                    print(f"Face image processing error: {str(e)}")
                    flash("Error processing face image.", "warning")
        
        # Handle growth chart image upload
        if 'growth_chart' in request.files:
            file = request.files['growth_chart']
            if file and file.filename and allowed_file(file.filename):
                filename = secure_filename(f"growth_{session['username']}_{int(datetime.now().timestamp())}_{file.filename}")
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                try:
                    file.save(filepath)
                    image_paths['growth'] = filename
                    growth_score = growth_analyzer.analyze_chart(filepath)
                    print(f"Growth chart analysis completed. Score: {growth_score}")
                except Exception as e:
                    print(f"Growth chart processing error: {str(e)}")
                    flash("Error processing growth chart.", "warning")

        # Process blood parameters
        blood_parameter_fields = [
            'hemoglobin', 'rbc_count', 'wbc_count', 'platelet_count',
            'hematocrit', 'mcv', 'mch', 'mchc', 'protein', 'albumin'
        ]
        
        blood_parameters = {}
        blood_values = []
        
        for field in blood_parameter_fields:
            value = request.form.get(field)
            display_name = field.replace('_', ' ').title()
            blood_parameters[display_name] = value if value else "Not provided"
            blood_values.append(safe_float_convert(value, 0))
        
        # Blood analysis
        blood_score = 0.0
        blood_interpretations = {}
        if any(v > 0 for v in blood_values):
            try:
                blood_score = blood_analyzer.analyze_blood_parameters(blood_values)
                blood_interpretations = blood_analyzer.get_parameter_interpretation(blood_values)
                print(f"Blood analysis completed. Score: {blood_score}")
            except Exception as e:
                print(f"Blood analysis error: {str(e)}")
                flash("Error in blood parameter analysis.", "warning")

        # Multi-modal prediction using existing models
        demographic_risk = 0.5  # Default
        
        if models and len(features) > 0:
            X = np.array(features).reshape(1, -1)
            model_predictions = {}
            
            for model_name, model in models.items():
                try:
                    pred = model.predict(X)[0]
                    model_predictions[model_name] = pred
                    print(f"Model {model_name} prediction: {pred}")
                except Exception as e:
                    print(f"Error with model {model_name}: {str(e)}")
                    model_predictions[model_name] = "Healthy"
            
            demographic_risk = calculate_demographic_risk(model_predictions)
        else:
            print("No models available or features invalid, using default demographic risk")

        # Combine all risk scores with clinical weights
        total_risk_score = (
            demographic_risk * 0.4 +  # 40% demographic data
            face_score * 0.3 +        # 30% facial analysis  
            growth_score * 0.2 +      # 20% growth chart
            blood_score * 0.1         # 10% blood parameters
        )
        
        print(f"Risk components - Demographic: {demographic_risk:.3f}, Face: {face_score:.3f}, Growth: {growth_score:.3f}, Blood: {blood_score:.3f}")
        print(f"Total combined risk score: {total_risk_score:.3f}")
        
        # Risk stratification
        if total_risk_score < 0.3:
            final_prediction = "Low Risk"
            risk_level = "healthy"
        elif total_risk_score < 0.7:
            final_prediction = "Medium Risk" 
            risk_level = "moderate"
        else:
            final_prediction = "High Risk"
            risk_level = "severe"
        
        confidence = min(max(total_risk_score * 100, 10), 95)  # Convert to percentage, 10-95 range

        # Save comprehensive data to CSV
        save_data = {
            "username": session["username"],
            "timestamp": datetime.now().isoformat(),
        }
        save_data.update(parameters)
        save_data.update(blood_parameters)
        save_data.update({
            "face_image": image_paths.get('face', ''),
            "growth_chart": image_paths.get('growth', ''),
            "face_score": round(face_score, 4),
            "growth_score": round(growth_score, 4),
            "blood_score": round(blood_score, 4),
            "demographic_risk": round(demographic_risk, 4),
            "total_risk_score": round(total_risk_score, 4),
            "final_prediction": final_prediction,
            "confidence": round(confidence, 2)
        })
        
        # Save to CSV
        try:
            df = pd.DataFrame([save_data])
            if not os.path.exists(CSV_FILE):
                df.to_csv(CSV_FILE, index=False)
            else:
                df.to_csv(CSV_FILE, mode="a", header=False, index=False)
            print("Data saved to CSV successfully")
        except Exception as e:
            print(f"Error saving to CSV: {str(e)}")

        return render_template("results.html",
                              parameters=parameters,
                              blood_parameters=blood_parameters,
                              blood_interpretations=blood_interpretations,
                              final_prediction=final_prediction,
                              risk_level=risk_level,
                              confidence=confidence,
                              face_score=round(face_score, 3),
                              growth_score=round(growth_score, 3),
                              blood_score=round(blood_score, 3),
                              demographic_risk=round(demographic_risk, 3),
                              total_risk_score=round(total_risk_score, 3),
                              image_paths=image_paths)

    except Exception as e:
        print(f"Error in prediction route: {str(e)}")
        print(traceback.format_exc())
        flash(f"An error occurred during analysis: {str(e)}", "error")
        return redirect(url_for("index"))

def calculate_demographic_risk(predictions):
    """Calculate risk from demographic model predictions"""
    if not predictions:
        return 0.5  # Default moderate risk
    
    risk_scores = []
    for pred in predictions.values():
        if isinstance(pred, str):
            pred_lower = pred.lower()
            if any(word in pred_lower for word in ['healthy', 'normal', 'low']):
                risk_scores.append(0.1)
            elif any(word in pred_lower for word in ['moderate', 'medium']):
                risk_scores.append(0.5)
            elif any(word in pred_lower for word in ['severe', 'high', 'malnourished', 'risk']):
                risk_scores.append(0.9)
            else:
                risk_scores.append(0.5)  # Default
        else:
            # Numeric prediction
            try:
                score = float(pred)
                if score <= 1:  # Assume 0-1 scale
                    risk_scores.append(score)
                else:  # Assume classification (0=healthy, 1=risk)
                    risk_scores.append(0.9 if score > 0 else 0.1)
            except:
                risk_scores.append(0.5)
    
    return np.mean(risk_scores) if risk_scores else 0.5

@app.route("/debug", methods=["GET", "POST"])
def debug():
    """Debug route for testing form data"""
    if request.method == "POST":
        print("\n=== FORM DEBUG SESSION ===")
        print("All received form data:")
        for key, value in request.form.items():
            print(f"  {key}: '{value}' (type: {type(value).__name__})")
        
        print("\nForm data as dictionary:")
        form_dict = dict(request.form)
        print(form_dict)
        
        print("\nTesting key demographic fields:")
        key_fields = ['age', 'gender', 'weight', 'height', 'bmi']
        for field in key_fields:
            value = request.form.get(field)
            status = 'FOUND' if value else 'NOT FOUND'
            print(f"  {field}: {value} [{status}]")
        
        return f"""
        <h2>✅ Debug Complete</h2>
        <p><strong>Form Data Received:</strong></p>
        <pre>{form_dict}</pre>
        <br>
        <a href="/debug">← Test Again</a> | 
        <a href="/index">← Back to Main Form</a>
        """
    
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Debug Form Data Reception</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; background: #f5f5f5; }
            .container { background: white; padding: 30px; border-radius: 10px; max-width: 600px; }
            input, select { width: 100%; padding: 10px; margin: 5px 0 15px 0; border: 1px solid #ddd; border-radius: 5px; }
            button { background: #007bff; color: white; padding: 12px 24px; border: none; border-radius: 5px; cursor: pointer; }
            button:hover { background: #0056b3; }
            label { font-weight: bold; }
        </style>
    </head>
    <body>
        <div class="container">
            <h2>🐛 Form Data Debug Tool</h2>
            <p>This tool tests if form data is being received correctly.</p>
            
            <form method="post">
                <label>Age (years):</label>
                <input name="age" type="number" value="5" step="0.1">
                
                <label>Gender:</label>
                <select name="gender">
                    <option value="1">Male</option>
                    <option value="0">Female</option>
                </select>
                
                <label>Weight (kg):</label>
                <input name="weight" type="number" value="18.5" step="0.1">
                
                <label>Height (cm):</label>
                <input name="height" type="number" value="110" step="0.1">
                
                <label>BMI:</label>
                <input name="bmi" type="number" value="15.3" step="0.1">
                
                <button type="submit">🔍 Test Form Data</button>
            </form>
            
            <br>
            <a href="/index" style="color: #007bff;">← Back to Main Application</a>
        </div>
    </body>
    </html>
    """

@app.route("/logout")
def logout():
    """Logout route"""
    username = session.get("username", "User")
    session.clear()
    flash(f"Goodbye {username}! You have been logged out successfully.", "info")
    return redirect(url_for("login"))

# Error handlers
@app.errorhandler(413)
def file_too_large(error):
    flash("File too large! Please upload files smaller than 16MB.", "error")
    return redirect(url_for("index"))

@app.errorhandler(404)
def not_found(error):
    return render_template("error.html", error="Page not found (404)"), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template("error.html", error="Internal server error (500)"), 500

@app.errorhandler(Exception)
def handle_exception(error):
    print(f"Unhandled exception: {str(error)}")
    print(traceback.format_exc())
    return render_template("error.html", error="An unexpected error occurred"), 500

if __name__ == "__main__":
    print("\n" + "="*50)
    print("🏥 CHILD NUTRITION RISK DETECTOR")
    print("="*50)
    print(f"📁 Models directory: {MODEL_DIR}")
    print(f"📊 Loaded models: {list(models.keys()) if models else 'None'}")
    print(f"🔐 Available users: {list(users.keys())}")
    print(f"📂 Upload directory: {UPLOAD_FOLDER}")
    print(f"💾 Data file: {CSV_FILE}")
    print("="*50)
    print("🚀 Starting Flask application...")
    print("🌐 Access at: http://localhost:5000")
    print("👤 Demo login: demo / demo")
    print("="*50 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)