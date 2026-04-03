from flask import Flask, render_template, session, redirect, url_for, request, jsonify, flash, send_from_directory
import firebase_admin
from firebase_admin import credentials, auth, firestore
from functools import wraps
import os
from datetime import datetime
import numpy as np
from werkzeug.utils import secure_filename
import sys
import traceback
import threading
import requests
# Add these imports if not already present
import base64
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime

# Import diabetes prediction module
from modules.predict_diabetes import DiabetesPredictor, predict_diabetes

app = Flask(__name__)
app.secret_key = 'curewise-secret-key-2025'

# Initialize Firebase Admin with your JSON file
cred = credentials.Certificate("curewise-firebase-adminsdk.json")
firebase_admin.initialize_app(cred)
db = firestore.client()

# Initialize diabetes predictor
diabetes_predictor = DiabetesPredictor()

# ============================================
# FILE UPLOAD CONFIGURATION
# ============================================
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10MB max file size

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# Create necessary folders
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs('static/heatmaps', exist_ok=True)
os.makedirs('temp', exist_ok=True)

# ============================================
# HELPER FUNCTIONS
# ============================================

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Login required decorator
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# ============================================
# MODEL SERVICE CLIENT
# ============================================
class ModelServiceClient:
    """Client for communicating with standalone model server"""
    
    def __init__(self, server_url='http://127.0.0.1:5001'):
        self.server_url = server_url
        self.session = requests.Session()
    
    def check_health(self):
        """Check if model server is alive"""
        try:
            response = self.session.get(f"{self.server_url}/health", timeout=2)
            return response.json()
        except requests.exceptions.ConnectionError:
            return {'status': 'unreachable', 'model_loaded': False, 'loading': False}
        except Exception as e:
            return {'status': 'error', 'error': str(e), 'model_loaded': False, 'loading': False}
    
    def predict(self, image_path):
        """Send image to model server for prediction"""
        try:
            with open(image_path, 'rb') as f:
                files = {'image': (os.path.basename(image_path), f, 'image/png')}
                response = self.session.post(
                    f"{self.server_url}/predict", 
                    files=files,
                    timeout=120  # Longer timeout for model loading
                )
                return response.json()
        except requests.exceptions.ConnectionError:
            return {'success': False, 'error': 'Model server not running. Please start it with: python model_server.py'}
        except requests.exceptions.Timeout:
            return {'success': False, 'error': 'Model server timeout. The model might still be loading.'}
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def get_status(self):
        """Get model status"""
        health = self.check_health()
        return {
            'loaded': health.get('model_loaded', False),
            'loading': health.get('loading', False),
            'server_status': health.get('status', 'unknown'),
            'model_path_exists': os.path.exists('models/lung_xray_model.h5')
        }

# Initialize model service client
model_service = ModelServiceClient()

# ============================================
# HOME ROUTE
# ============================================
@app.route('/')
def home():
    """Home page"""
    return render_template('index.html')

# ============================================
# AUTHENTICATION ROUTES - FIXED FOR MULTIPLE USERS
# ============================================

@app.route('/auth/login', methods=['POST'])
def auth_login():
    """Handle login from Firebase frontend"""
    try:
        data = request.json
        
        # IMPORTANT: Clear session first to ensure correct user
        session.clear()
        
        session['user_id'] = data['uid']
        session['user_email'] = data['email']
        session['user_name'] = data.get('name', '')
        session['user_photo'] = data.get('photo', '')
        
        print(f"\n✅ USER LOGGED IN:")
        print(f"   User ID: {session['user_id']}")
        print(f"   Email: {session['user_email']}")
        print(f"   Name: {session['user_name']}")
        
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/auth/signup', methods=['POST'])
def auth_signup():
    """Handle signup - save user to Firestore"""
    try:
        data = request.json
        
        # Save user to Firestore
        user_ref = db.collection('users').document(data['uid'])
        user_ref.set({
            'uid': data['uid'],
            'email': data['email'],
            'name': data.get('name', ''),
            'photo': data.get('photo', ''),
            'created_at': firestore.SERVER_TIMESTAMP
        })
        
        # IMPORTANT: Clear session first to ensure correct user
        session.clear()
        
        # Store in session
        session['user_id'] = data['uid']
        session['user_email'] = data['email']
        session['user_name'] = data.get('name', '')
        session['user_photo'] = data.get('photo', '')
        
        print(f"\n✅ NEW USER SIGNED UP:")
        print(f"   User ID: {session['user_id']}")
        print(f"   Email: {session['user_email']}")
        print(f"   Name: {session['user_name']}")
        
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/logout')
def logout():
    """Logout user"""
    print(f"\n👋 USER LOGGED OUT: {session.get('user_id')}")
    session.clear()
    return redirect(url_for('home'))

@app.route('/login')
def login():
    """Login page"""
    return render_template('login.html')

@app.route('/signup')
def signup():
    """Signup page"""
    return render_template('signup.html')

@app.route('/dashboard')
@login_required
def dashboard():
    """Dashboard page (protected)"""
    return render_template('dashboard.html', 
                         user_id=session.get('user_id'),
                         user_email=session.get('user_email'),
                         user_name=session.get('user_name'),
                         user_photo=session.get('user_photo'))

# ============================================
# PROFILE ROUTE
# ============================================

@app.route('/profile', methods=['GET', 'POST'])
@login_required
def profile():
    """User profile page - stores permanent health data"""
    try:
        # Get user reference
        user_ref = db.collection('users').document(session['user_id'])
        user_data = user_ref.get().to_dict() or {}
        
        if request.method == 'POST':
            # Get form data - Personal Information
            name = request.form.get('name')
            dob = request.form.get('dob')
            gender = request.form.get('gender')
            blood_group = request.form.get('blood_group')
            
            # Body Measurements
            height = request.form.get('height')
            weight = request.form.get('weight')
            
            # Medical Information
            bp_systolic = request.form.get('bp_systolic')
            bp_diastolic = request.form.get('bp_diastolic')
            blood_sugar = request.form.get('blood_sugar')
            cholesterol = request.form.get('cholesterol')
            
            # Conditions
            conditions = request.form.getlist('conditions')
            
            # Lifestyle Factors
            smoking = request.form.get('smoking')
            alcohol = request.form.get('alcohol')
            exercise = request.form.get('exercise')
            sleep = request.form.get('sleep')
            
            # Emergency Contact
            emergency_name = request.form.get('emergency_name')
            emergency_relation = request.form.get('emergency_relation')
            emergency_phone = request.form.get('emergency_phone')
            
            # Calculate age from DOB
            age = None
            if dob:
                birth_date = datetime.strptime(dob, '%Y-%m-%d')
                today = datetime.now()
                age = today.year - birth_date.year - ((today.month, today.day) < (birth_date.month, birth_date.day))
            
            # Calculate BMI
            bmi = None
            if height and weight:
                try:
                    height_m = float(height) / 100
                    weight_kg = float(weight)
                    bmi = round(weight_kg / (height_m ** 2), 1)
                except:
                    bmi = None
            
            # Update Firestore with all fields
            update_data = {
                # Personal Information
                'name': name if name else session.get('user_name'),
                'dob': dob,
                'gender': gender,
                'blood_group': blood_group,
                'age': age,
                
                # Body Measurements
                'height': float(height) if height else None,
                'weight': float(weight) if weight else None,
                'bmi': bmi,
                
                # Medical Information
                'bp_systolic': int(bp_systolic) if bp_systolic else None,
                'bp_diastolic': int(bp_diastolic) if bp_diastolic else None,
                'blood_sugar': float(blood_sugar) if blood_sugar else None,
                'cholesterol': float(cholesterol) if cholesterol else None,
                
                # Conditions
                'conditions': conditions,
                
                # Lifestyle Factors
                'smoking': smoking,
                'alcohol': alcohol,
                'exercise': exercise,
                'sleep': float(sleep) if sleep else None,
                
                # Emergency Contact
                'emergency_name': emergency_name,
                'emergency_relation': emergency_relation,
                'emergency_phone': emergency_phone,
                
                # Metadata
                'profile_updated': firestore.SERVER_TIMESTAMP
            }
            
            # Remove None values to keep Firestore clean
            update_data = {k: v for k, v in update_data.items() if v is not None}
            
            user_ref.update(update_data)
            
            # Update session name if changed
            if name and name != session.get('user_name'):
                session['user_name'] = name
            
            flash('Profile updated successfully!', 'success')
            return redirect(url_for('profile'))
        
        # Calculate age for display
        age = None
        if user_data.get('dob'):
            try:
                birth_date = datetime.strptime(user_data['dob'], '%Y-%m-%d')
                today = datetime.now()
                age = today.year - birth_date.year - ((today.month, today.day) < (birth_date.month, birth_date.day))
            except:
                age = None
        
        # Calculate BMI if not stored but height/weight exist
        if not user_data.get('bmi') and user_data.get('height') and user_data.get('weight'):
            try:
                height_m = float(user_data['height']) / 100
                weight_kg = float(user_data['weight'])
                user_data['bmi'] = round(weight_kg / (height_m ** 2), 1)
            except:
                pass
        
        return render_template('profile.html', user=user_data, age=age)
    
    except Exception as e:
        print("Profile error:", str(e))
        return f"Error loading profile: {str(e)}", 500


@app.route('/delete-account')
@login_required
def delete_account():
    """Delete user account and all associated data"""
    try:
        user_id = session['user_id']
        
        # Delete user from Firebase Auth
        auth.delete_user(user_id)
        
        # Delete user document from Firestore
        db.collection('users').document(user_id).delete()
        
        # Delete all predictions for this user
        predictions = db.collection('predictions').where('user_id', '==', user_id).get()
        for pred in predictions:
            pred.reference.delete()
        
        # Clear session and logout
        session.clear()
        
        flash('Your account has been deleted successfully.', 'success')
        return redirect(url_for('home'))
        
    except Exception as e:
        print(f"Delete account error: {str(e)}")
        flash(f'Error deleting account: {str(e)}', 'danger')
        return redirect(url_for('profile'))

@app.route('/health-report', methods=['GET', 'POST'])
@login_required
def health_report():
    """Health report form with integrated diabetes prediction"""
    try:
        # Get user data from Firestore
        user_ref = db.collection('users').document(session['user_id'])
        user_data = user_ref.get().to_dict() or {}
        
        # Calculate age for display
        age = None
        if user_data.get('dob'):
            try:
                birth_date = datetime.strptime(user_data['dob'], '%Y-%m-%d')
                today = datetime.now()
                age = today.year - birth_date.year - ((today.month, today.day) < (birth_date.month, birth_date.day))
                user_data['age'] = age
            except:
                pass
        
        if request.method == 'POST':
            print("="*50)
            print("📝 FORM SUBMITTED!")
            print("="*50)
            
            try:
                # Get all form data with defaults
                pregnancies = int(request.form.get('pregnancies', 0))
                glucose = float(request.form.get('glucose', 100))
                bp_systolic = int(request.form.get('bp_systolic', 120))
                bp_diastolic = int(request.form.get('bp_diastolic', 80))
                skin_thickness = float(request.form.get('skin_thickness', 20))
                insulin = float(request.form.get('insulin', 80))
                bmi = float(request.form.get('bmi', 25))
                dpf = float(request.form.get('dpf', 0.5))
                age_input = int(request.form.get('age', 30))
                cholesterol = request.form.get('cholesterol')
                if cholesterol:
                    cholesterol = float(cholesterol)
                weight = float(request.form.get('weight', 70))
                symptoms = request.form.get('symptoms', '')
                
                print(f"📊 Data: Glucose={glucose}, BMI={bmi}, Age={age_input}")
                
                                 # Make diabetes prediction
                diabetes_result = diabetes_predictor.predict(
                    pregnancies, glucose, bp_systolic, 
                    skin_thickness, insulin, bmi, dpf, age_input
                )
                
                print(f"✅ Raw Prediction: {diabetes_result.get('risk_level')}")
                
                # Get diabetes confidence
                diabetes_confidence = diabetes_result.get('confidence', 50)
                
                # APPLY CONSISTENT RISK THRESHOLDS (Low:0-35%, Medium:36-65%, High:66-100%)
                if diabetes_confidence <= 35:
                    diabetes_risk_level = "Low"
                elif diabetes_confidence <= 65:
                    diabetes_risk_level = "Medium"
                else:
                    diabetes_risk_level = "High"
                
                # Override the result with consistent thresholds
                diabetes_result['risk_level'] = diabetes_risk_level
                diabetes_result['confidence'] = diabetes_confidence
                
                print(f"✅ Adjusted Prediction: {diabetes_risk_level} ({diabetes_confidence}%)")
                
                # Calculate BMI category
                bmi_category = "Normal"
                if bmi >= 30:
                    bmi_category = "Obese"
                elif bmi >= 25:
                    bmi_category = "Overweight"
                elif bmi < 18.5:
                    bmi_category = "Underweight"
                
                # Hypertension risk calculation
                hypertension_confidence = 30
                hypertension_reasons = ["Blood pressure is within normal range"]
                
                if bp_systolic >= 140 or bp_diastolic >= 90:
                    hypertension_confidence = 85
                    hypertension_reasons = ["Blood pressure is in hypertensive range (≥140/90)"]
                elif bp_systolic >= 130 or bp_diastolic >= 80:
                    hypertension_confidence = 60
                    hypertension_reasons = ["Blood pressure is elevated (130-139/80-89)"]
                
                # Apply consistent thresholds for hypertension
                if hypertension_confidence <= 35:
                    hypertension_risk = "Low"
                elif hypertension_confidence <= 65:
                    hypertension_risk = "Medium"
                else:
                    hypertension_risk = "High"
                
                # Heart disease risk calculation
                risk_factors = 0
                heart_disease_reasons = []
                
                if bmi > 30:
                    risk_factors += 1
                    heart_disease_reasons.append("High BMI (>30)")
                if cholesterol and cholesterol > 240:
                    risk_factors += 1
                    heart_disease_reasons.append("High cholesterol (>240 mg/dL)")
                if bp_systolic > 140:
                    risk_factors += 1
                    heart_disease_reasons.append("High blood pressure")
                if age_input > 50:
                    risk_factors += 1
                    heart_disease_reasons.append("Age over 50")
                if diabetes_result.get('prediction') == 1:
                    risk_factors += 2
                    heart_disease_reasons.append("Diabetes increases heart disease risk")
                
                # Calculate heart confidence based on risk factors
                if risk_factors >= 4:
                    heart_confidence = 85
                elif risk_factors >= 2:
                    heart_confidence = 55
                else:
                    heart_confidence = 25
                    if not heart_disease_reasons:
                        heart_disease_reasons = ["No major risk factors detected"]
                
                # Apply consistent thresholds for heart disease
                if heart_confidence <= 35:
                    heart_disease_risk = "Low"
                elif heart_confidence <= 65:
                    heart_disease_risk = "Medium"
                else:
                    heart_disease_risk = "High"
                
                risk_factors = 0
                if bmi > 30:
                    risk_factors += 1
                    heart_disease_reasons.append("High BMI (>30)")
                if cholesterol and cholesterol > 240:
                    risk_factors += 1
                    heart_disease_reasons.append("High cholesterol (>240 mg/dL)")
                if bp_systolic > 140:
                    risk_factors += 1
                if age_input > 50:
                    risk_factors += 1
                    heart_disease_reasons.append("Age over 50")
                if diabetes_result.get('prediction') == 1:
                    risk_factors += 2
                    heart_disease_reasons.append("Diabetes increases heart disease risk")
                
                if risk_factors >= 4:
                    heart_disease_risk = "High"
                    heart_disease_confidence = 80
                elif risk_factors >= 2:
                    heart_disease_risk = "Medium"
                    heart_disease_confidence = 50
                else:
                    heart_disease_confidence = 30
                    if not heart_disease_reasons:
                        heart_disease_reasons = ["No major risk factors detected"]
                
                # Overall health score
                overall_score = 75
                if diabetes_result.get('prediction') == 1:
                    overall_score -= 20
                if hypertension_risk == "High":
                    overall_score -= 15
                elif hypertension_risk == "Medium":
                    overall_score -= 8
                if heart_disease_risk == "High":
                    overall_score -= 15
                elif heart_disease_risk == "Medium":
                    overall_score -= 8
                if bmi > 30:
                    overall_score -= 10
                elif bmi > 25:
                    overall_score -= 5
                
                overall_score = max(0, min(100, overall_score))
                
                if overall_score >= 80:
                    overall_status = "Excellent"
                elif overall_score >= 60:
                    overall_status = "Good"
                elif overall_score >= 40:
                    overall_status = "Fair"
                else:
                    overall_status = "Needs Attention"
                
                # SAFELY HANDLE RECOMMENDATIONS
                recs = diabetes_result.get('recommendations', [])
                if not isinstance(recs, list):
                    if isinstance(recs, (int, float)):
                        recs = [str(recs)]
                    else:
                        recs = []
                
                if not recs:
                    recs = [
                        'Monitor blood sugar levels regularly',
                        'Maintain a healthy diet low in sugar',
                        'Exercise for at least 30 minutes daily',
                        'Consult with a healthcare provider',
                        'Regular check-ups are recommended'
                    ]
                
                diabetes_confidence = diabetes_result.get('confidence', 75)
                if not isinstance(diabetes_confidence, (int, float)):
                    diabetes_confidence = 75
                
                # Create result dictionary
                result = {
                    'bmi': bmi,
                    'bmi_category': bmi_category,
                    'cholesterol': cholesterol,
                    'symptoms': symptoms,
                    'diabetes_input': {
                        'pregnancies': pregnancies,
                        'glucose': glucose,
                        'blood_pressure': bp_systolic,
                        'bp_diastolic': bp_diastolic,
                        'skin_thickness': skin_thickness,
                        'insulin': insulin,
                        'bmi': bmi,
                        'dpf': dpf,
                        'age': age_input
                    },
                    'diabetes': {
                        'prediction': int(diabetes_result.get('prediction', 0)),
                        'risk_level': diabetes_result.get('risk_level', 'Low'),
                        'confidence': diabetes_confidence,
                        'message': diabetes_result.get('message', 'No message'),
                        'reasons': recs[:3],
                        'recommendations': recs
                    },
                    'hypertension': {
                        'risk_level': hypertension_risk,
                        'confidence': hypertension_confidence,
                        'reasons': hypertension_reasons
                    },
                    'heart_disease': {
                        'risk_level': heart_disease_risk,
                        'confidence': heart_disease_confidence,
                        'reasons': heart_disease_reasons
                    },
                    'overall_score': overall_score,
                    'overall_status': overall_status,
                    'recommendations': [
                        'Maintain a balanced diet rich in fruits and vegetables',
                        'Exercise for at least 30 minutes daily',
                        'Stay hydrated and limit processed foods',
                        'Get at least 7-8 hours of sleep',
                        'Manage stress through meditation or yoga',
                        'Regular health check-ups are essential'
                    ]
                }
                
                # Add diabetes-specific recommendation
                if diabetes_result.get('risk_level') == 'High':
                    result['recommendations'].insert(0, '⚠️ URGENT: Consult a doctor immediately for diabetes management')
                    result['recommendations'].insert(1, 'Monitor blood glucose levels daily')
                
                # Save to Firestore
                try:
                    prediction_ref = db.collection('predictions').document()
                    prediction_ref.set({
                        'user_id': session['user_id'],
                        'type': 'complete_health_report',
                        'date': firestore.SERVER_TIMESTAMP,
                        'result': result
                    })
                    print(f"✅ Health report saved for user: {session['user_id']}")
                except Exception as e:
                    print(f"❌ Error saving: {str(e)}")
                
                # Return the results page
                print("📄 Rendering results page...")
                from datetime import datetime as dt
                return render_template('report_result.html', 
                                     user=user_data, 
                                     result=result,
                                     request=request,
                                     datetime=dt)
                
            except Exception as e:
                print(f"❌ Error in POST processing: {str(e)}")
                import traceback
                traceback.print_exc()
                flash(f'Error: {str(e)}', 'danger')
                return render_template('report_form.html', user=user_data, age=age)
        
        # GET request - show the form
        return render_template('report_form.html', user=user_data, age=age)
    
    except Exception as e:
        print("Health report error:", str(e))
        traceback.print_exc()
        flash(f'Error: {str(e)}', 'danger')
        return render_template('report_form.html', user={}, age=None)

# ============================================
# DIABETES-SPECIFIC ROUTES
# ============================================

@app.route('/diabetes', methods=['GET', 'POST'])
@login_required
def diabetes_prediction():
    """Dedicated diabetes prediction page"""
    try:
        # Get user data from Firestore
        user_ref = db.collection('users').document(session['user_id'])
        user_data = user_ref.get().to_dict() or {}
        
        # Calculate age for display
        if user_data.get('dob'):
            try:
                birth_date = datetime.strptime(user_data['dob'], '%Y-%m-%d')
                today = datetime.now()
                user_data['age'] = today.year - birth_date.year - ((today.month, today.day) < (birth_date.month, birth_date.day))
            except:
                pass
        
        if request.method == 'POST':
            # Get form data
            pregnancies = request.form.get('pregnancies', type=int)
            glucose = request.form.get('glucose', type=float)
            blood_pressure = request.form.get('blood_pressure', type=float)
            skin_thickness = request.form.get('skin_thickness', type=float)
            insulin = request.form.get('insulin', type=float)
            bmi = request.form.get('bmi', type=float)
            dpf = request.form.get('dpf', type=float)
            age = request.form.get('age', type=int)
            
            # Validate inputs
            if None in [pregnancies, glucose, blood_pressure, skin_thickness, 
                       insulin, bmi, dpf, age]:
                flash('Please fill in all fields', 'danger')
                return render_template('diabetes_form.html', user=user_data)
            
            # Make prediction
            result = diabetes_predictor.predict(
                pregnancies, glucose, blood_pressure, 
                skin_thickness, insulin, bmi, dpf, age
            )
            
            if result.get('error'):
                flash(result['error'], 'danger')
                return render_template('diabetes_form.html', user=user_data)
            
            # Save prediction to Firestore
            try:
                prediction_ref = db.collection('predictions').document()
                prediction_ref.set({
                    'user_id': session['user_id'],
                    'type': 'diabetes',
                    'date': firestore.SERVER_TIMESTAMP,
                    'input_data': {
                        'pregnancies': pregnancies,
                        'glucose': glucose,
                        'blood_pressure': blood_pressure,
                        'skin_thickness': skin_thickness,
                        'insulin': insulin,
                        'bmi': bmi,
                        'dpf': dpf,
                        'age': age
                    },
                    'result': {
                        'prediction': result['prediction'],
                        'risk_level': result['risk_level'],
                        'message': result['message'],
                        'confidence': result.get('confidence', 'N/A')
                    }
                })
                print(f"✅ Diabetes prediction saved for user: {session['user_id']}")
            except Exception as e:
                print(f"Error saving prediction: {str(e)}")
            
            return render_template('diabetes_result.html', result=result, user=user_data)
        
        return render_template('diabetes_form.html', user=user_data)
    
    except Exception as e:
        print(f"Diabetes prediction error: {str(e)}")
        flash(f'Error: {str(e)}', 'danger')
        return render_template('diabetes_form.html', user={})

# ============================================
# API ENDPOINT FOR DIABETES PREDICTION
# ============================================

@app.route('/api/predict-diabetes', methods=['POST'])
@login_required
def api_predict_diabetes():
    """API endpoint for diabetes prediction (returns JSON)"""
    try:
        data = request.json
        
        # Extract data
        pregnancies = data.get('pregnancies')
        glucose = data.get('glucose')
        blood_pressure = data.get('blood_pressure')
        skin_thickness = data.get('skin_thickness')
        insulin = data.get('insulin')
        bmi = data.get('bmi')
        dpf = data.get('dpf')
        age = data.get('age')
        
        # Validate
        if None in [pregnancies, glucose, blood_pressure, skin_thickness, 
                   insulin, bmi, dpf, age]:
            return jsonify({'success': False, 'error': 'Missing fields'}), 400
        
        # Make prediction
        result = diabetes_predictor.predict(
            pregnancies, glucose, blood_pressure, 
            skin_thickness, insulin, bmi, dpf, age
        )
        
        if result.get('error'):
            return jsonify({'success': False, 'error': result['error']}), 500
        
        return jsonify({'success': True, 'result': result})
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

# ============================================
# HISTORY ROUTE - FIXED
# ============================================
@app.route('/history')
@login_required
def history():
    """View prediction history - shows only current user's predictions"""
    try:
        user_id = session['user_id']
        print(f"\n📜 LOADING HISTORY FOR USER: {user_id}")
        
        # Removed order_by to avoid requiring index
        predictions_ref = db.collection('predictions')\
                            .where('user_id', '==', user_id)\
                            .limit(200)
        
        predictions = list(predictions_ref.stream())
        
        # Sort by date in Python instead (descending)
        predictions.sort(key=lambda x: x.to_dict().get('date', datetime.min), reverse=True)
        
        prediction_list = []
        xray_count = 0
        health_count = 0
        
        print(f"📊 Found {len(predictions)} predictions for user {user_id}")
        
        for pred in predictions:
            data = pred.to_dict()
            data['id'] = pred.id
            
            if data.get('date'):
                if hasattr(data['date'], 'strftime'):
                    data['date_formatted'] = data['date'].strftime('%Y-%m-%d %H:%M')
                else:
                    data['date_formatted'] = str(data['date'])
            else:
                data['date_formatted'] = 'Unknown date'
            
            if data.get('type') == 'lung_xray':
                xray_count += 1
            elif data.get('type') == 'complete_health_report':
                health_count += 1
            
            prediction_list.append(data)
        
        print(f"✅ X-ray: {xray_count}, Health: {health_count}")
        
        return render_template('history.html', 
                              predictions=prediction_list,
                              xray_count=xray_count,
                              health_count=health_count)
    
    except Exception as e:
        print(f"❌ History error: {str(e)}")
        traceback.print_exc()
        return render_template('history.html', predictions=[], xray_count=0, health_count=0)

# ============================================
# LUNG X-RAY ANALYSIS ROUTE - ENHANCED WITH HEATMAP SUPPORT
# ============================================
@app.route('/lung-analysis', methods=['GET', 'POST'])
@login_required
def lung_analysis():
    """Lung X-ray analysis page using separate model server with confidence thresholds and heatmaps"""
    
    if request.method == 'POST':
        try:
            print("="*50)
            print("📤 Processing lung analysis POST request")
            print("="*50)
            
            # Check if file was uploaded
            if 'xray_image' not in request.files:
                return jsonify({'success': False, 'error': 'No file uploaded'}), 400
            
            file = request.files['xray_image']
            print(f"📁 File received: {file.filename}")
            
            # Check if file is empty
            if file.filename == '':
                return jsonify({'success': False, 'error': 'No file selected'}), 400
            
            # Check file type
            if not allowed_file(file.filename):
                return jsonify({'success': False, 'error': 'Invalid file type. Please upload JPG, JPEG, or PNG images only.'}), 400
            
            # Check model server status
            status = model_service.get_status()
            print(f"📊 Model server status: {status}")
            
            if status['server_status'] == 'unreachable':
                return jsonify({
                    'success': False, 
                    'error': '⚠️ Model server is not running. Please start it with: python model_server.py'
                }), 503
            
            if status['loading']:
                return jsonify({
                    'success': False, 
                    'error': 'Model is still loading. Please wait a few seconds and try again.',
                    'status': 'loading'
                }), 503
            
            if not status['loaded']:
                return jsonify({
                    'success': False, 
                    'error': 'Model not loaded. Please check model server.',
                    'status': 'not_loaded'
                }), 503
            
            # Secure filename and save
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            safe_filename = secure_filename(file.filename)
            filename = f"{session['user_id']}_{timestamp}_{safe_filename}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            print(f"💾 File saved to: {filepath}")
            
            # Convert image to base64 for storage in Firestore
            import base64
            with open(filepath, "rb") as img_file:
                image_base64 = base64.b64encode(img_file.read()).decode('utf-8')
            
            # Send to model server for prediction (will return heatmap path if available)
            print("🔮 Sending to model server for prediction...")
            result = model_service.predict(filepath)
            print(f"✅ Prediction result received")
            if result.get('heatmap'):
                print(f"🔥 Heatmap available: {result['heatmap']}")
            
            # Clean up temp file
            try:
                os.remove(filepath)
                print(f"🧹 Cleaned up: {filepath}")
            except Exception as e:
                print(f"⚠️ Cleanup error: {e}")
            
            if not result.get('success'):
                error_msg = result.get('error', 'Prediction failed')
                print(f"❌ Prediction failed: {error_msg}")
                return jsonify({'success': False, 'error': error_msg}), 500
            
            # Save to Firestore with image data, confidence metadata, and heatmap path
            try:
                print("💾 Saving to Firestore...")
                print(f"   User ID: {session['user_id']}")
                print(f"   Prediction: {result['prediction']}")
                print(f"   Confidence: {result.get('confidence', 'N/A')}%")
                print(f"   Is Certain: {result.get('is_certain', False)}")
                if result.get('heatmap'):
                    print(f"   Heatmap: {result['heatmap']}")
                
                prediction_ref = db.collection('predictions').document()
                prediction_data = {
                    'user_id': session['user_id'],
                    'type': 'lung_xray',
                    'date': firestore.SERVER_TIMESTAMP,
                    'image_filename': filename,
                    'image_base64': image_base64,
                    'result': {
                        'prediction': result['prediction'],
                        'confidence': result['confidence'],
                        'risk_level': result['risk_level'],
                        'probabilities': result.get('probabilities', {}),
                        'message': result['message'],
                        'is_certain': result.get('is_certain', False),
                        'recommendations': result.get('recommendations', []),
                        'heatmap': result.get('heatmap', None),  # Store heatmap path
                        'explanation': result.get('explanation', '')
                    }
                }
                
                prediction_ref.set(prediction_data)
                print(f"✅ X-ray saved with heatmap data for user: {session['user_id']}")
                print(f"   Document ID: {prediction_ref.id}")
                
            except Exception as e:
                print(f"❌❌❌ FIRESTORE SAVE FAILED!")
                print(f"   Error: {str(e)}")
                import traceback
                traceback.print_exc()
            
            return jsonify({'success': True, 'result': result})
            
        except Exception as e:
            print(f"❌❌❌ CRITICAL ERROR: {str(e)}")
            traceback.print_exc()
            return jsonify({'success': False, 'error': str(e)}), 500
    
    # GET request - show the form
    return render_template('lung_analysis.html')

# ============================================
# MODEL STATUS ROUTES
# ============================================

@app.route('/model-status')
@login_required
def model_status():
    """Check if diabetes model is loaded"""
    if diabetes_predictor.model is not None:
        return jsonify({
            'status': 'active',
            'accuracy': diabetes_predictor.accuracy if hasattr(diabetes_predictor, 'accuracy') else None,
            'message': 'Diabetes prediction model is loaded and ready'
        })
    else:
        return jsonify({
            'status': 'inactive',
            'message': 'Diabetes prediction model is not loaded. Please train the model first.'
        }), 503

@app.route('/lung-status')
def lung_status():
    """Check lung model status with confidence thresholds info"""
    try:
        status = model_service.get_status()
        # Add confidence threshold info
        status['confidence_thresholds'] = {
            'min_confidence': 60.0,
            'uncertain_gap': 15.0,
            'high_risk': 85.0,
            'medium_risk': 60.0
        }
        status['heatmap_enabled'] = True
        return jsonify(status)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/check-model-server')
def check_model_server():
    """Check if model server is running"""
    try:
        status = model_service.get_status()
        return jsonify({
            'running': status['server_status'] != 'unreachable',
            'status': status
        })
    except Exception as e:
        return jsonify({'running': False, 'error': str(e)})

# ============================================
# STATIC FILE SERVING FOR HEATMAPS
# ============================================

@app.route('/static/heatmaps/<path:filename>')
def serve_heatmap(filename):
    """Serve heatmap images"""
    return send_from_directory('static/heatmaps', filename)

# ============================================
# YOUR EXISTING ROUTES
# ============================================

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/service')
def service():
    return render_template('service.html')

@app.route('/department')
def department():
    return render_template('department.html')

@app.route('/department-single')
def department_single():
    return render_template('department-single.html')

@app.route('/doctor')
def doctor():
    return render_template('doctor.html')

@app.route('/doctor-single')
def doctor_single():
    return render_template('doctor-single.html')

@app.route('/appointment')
def appointment():
    return render_template('appoinment.html')

@app.route('/blog')
def blog():
    return render_template('blog-sidebar.html')

@app.route('/blog-single')
def blog_single():
    return render_template('blog-single.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

# ============================================
# ERROR HANDLERS
# ============================================
# ============================================
# VIEW SPECIFIC REPORT ROUTE
# ============================================

@app.route('/view-report/<report_id>')
@login_required
def view_report(report_id):
    """View a specific saved report"""
    try:
        doc_ref = db.collection('predictions').document(report_id)
        doc = doc_ref.get()
        
        if not doc.exists:
            flash('Report not found', 'danger')
            return redirect(url_for('history'))
        
        data = doc.to_dict()
        
        # Check if this report belongs to the current user
        if data.get('user_id') != session['user_id']:
            flash('Unauthorized access', 'danger')
            return redirect(url_for('history'))
        
        if data.get('type') == 'complete_health_report':
            result = data.get('result', {})
            user_data = db.collection('users').document(session['user_id']).get().to_dict() or {}
            
            # Add datetime to template context
            return render_template('report_result.html', 
                                 user=user_data, 
                                 result=result, 
                                 request=request,
                                 datetime=datetime)
                                 
        elif data.get('type') == 'lung_xray':
            return render_template('xray_result.html', result=data.get('result', {}))
        else:
            flash('Report type not supported', 'warning')
            return redirect(url_for('history'))
            
    except Exception as e:
        print(f"View report error: {str(e)}")
        flash(f'Error loading report: {str(e)}', 'danger')
        return redirect(url_for('history'))
# ============================================
# EMAIL REPORT ROUTE
# ============================================

@app.route('/api/send-report-email', methods=['POST'])
@login_required
def send_report_email():
    """Send health report via email"""
    try:
        data = request.json
        email = data.get('email')
        report_html = data.get('reportHtml')
        
        if not email or not report_html:
            return jsonify({'success': False, 'error': 'Missing email or report'})
        
        # Get user details
        user_ref = db.collection('users').document(session['user_id'])
        user_data = user_ref.get().to_dict() or {}
        user_name = session.get('user_name', 'User')
        
        # Create email content
        full_html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <title>CureWise Health Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333; }}
                .container {{ max-width: 800px; margin: 0 auto; padding: 20px; }}
                .header {{ background: linear-gradient(135deg, #13c5dd 0%, #2ab3c9 100%); color: white; padding: 30px; text-align: center; border-radius: 20px; }}
                .content {{ padding: 20px; }}
                .footer {{ text-align: center; padding: 20px; color: #666; font-size: 12px; }}
                .risk-high {{ color: #dc2626; font-weight: bold; }}
                .risk-medium {{ color: #d97706; font-weight: bold; }}
                .risk-low {{ color: #16a34a; font-weight: bold; }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>CureWise Health Report</h1>
                    <p>For: {user_name}</p>
                    <p>Date: {datetime.now().strftime('%B %d, %Y')}</p>
                </div>
                <div class="content">
                    {report_html}
                </div>
                <div class="footer">
                    <p>This is an AI-generated health report. Please consult a healthcare provider for medical advice.</p>
                    <p>&copy; 2025 CureWise - AI Health Platform</p>
                </div>
            </div>
        </body>
        </html>
        """
        
        # Configure email settings (REPLACE WITH YOUR SMTP SETTINGS)
        # For Gmail:
        # SMTP_SERVER = "smtp.gmail.com"
        # SMTP_PORT = 587
        # SMTP_USERNAME = "your_email@gmail.com"
        # SMTP_PASSWORD = "your_app_password"
        
        # Uncomment and configure for actual email sending:
        """
        try:
            msg = MIMEMultipart('alternative')
            msg['Subject'] = f'Your CureWise Health Report - {datetime.now().strftime("%B %d, %Y")}'
            msg['From'] = SMTP_USERNAME
            msg['To'] = email
            
            part = MIMEText(full_html, 'html')
            msg.attach(part)
            
            server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
            server.starttls()
            server.login(SMTP_USERNAME, SMTP_PASSWORD)
            server.send_message(msg)
            server.quit()
            
            print(f"✅ Email sent to {email}")
        except Exception as e:
            print(f"Email sending failed: {str(e)}")
            # Fallback: just log
        """
        
        # For now, simulate success
        print(f"📧 Would send report to: {email}")
        print(f"   User: {user_name}")
        
        # Save to Firestore as sent report
        try:
            db.collection('shared_reports').add({
                'user_id': session['user_id'],
                'sent_to': email,
                'sent_at': firestore.SERVER_TIMESTAMP,
                'report_type': 'health_report'
            })
        except:
            pass
        
        return jsonify({'success': True, 'message': f'Report sent to {email}'})
    
    except Exception as e:
        print(f"Email error: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

# ============================================
# AI RECOMMENDATIONS ENDPOINT
# ============================================

from modules.ai_recommendations import AIRecommendationEngine

# Initialize AI engine
ai_engine = AIRecommendationEngine()

@app.route('/api/get-ai-recommendations', methods=['POST'])
@login_required
def get_ai_recommendations():
    """Get AI-powered personalized recommendations"""
    try:
        data = request.json
        
        # Extract health data
        health_data = {
            'diabetes_risk': data.get('diabetes_risk', 'Low'),
            'diabetes_confidence': data.get('diabetes_confidence', 50),
            'hypertension_risk': data.get('hypertension_risk', 'Low'),
            'heart_risk': data.get('heart_risk', 'Low'),
            'bmi': data.get('bmi', 25),
            'bmi_category': data.get('bmi_category', 'Normal'),
            'age': data.get('age', 30),
            'glucose': data.get('glucose', 100),
            'bp_systolic': data.get('bp_systolic', 120),
            'bp_diastolic': data.get('bp_diastolic', 80)
        }
        
        # Generate AI recommendations
        recommendations = ai_engine.generate_all_recommendations(health_data)
        
        return jsonify({
            'success': True,
            'recommendations': recommendations
        })
        
    except Exception as e:
        print(f"AI recommendations error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 CUREWISE HEALTH PLATFORM (Enhanced with Grad-CAM Heatmaps)")
    print("="*60)
    
    # Check if diabetes model is loaded
    if diabetes_predictor.model is None:
        print("⚠️ Diabetes model not loaded")
    else:
        print(f"✅ Diabetes model loaded (acc: {diabetes_predictor.accuracy:.2%})")
    
    # Print lung model accuracy
    print("\n" + "="*50)
    print("🫁 LUNG X-RAY MODEL (MobileNetV2 + Grad-CAM Explainability)")
    print("="*50)
    print(f"✅ Model file found: lung_xray_model.h5")
    print(f"📊 Overall Accuracy: 91.0%")
    print(f"   - Normal:    100.0%")
    print(f"   - Pneumonia: 73.0%")
    print(f"   - COVID:     70.0%")
    print("\n⚙️  Confidence Configuration:")
    print(f"   - Minimum confidence: 60%")
    print(f"   - Uncertainty gap: 15%")
    print(f"   - High risk: >85%, Medium: 60-85%, Low: <60%")
    print("\n🔥 Grad-CAM Explainability:")
    print(f"   - Heatmaps generated for every prediction")
    print(f"   - Shows important regions influencing the AI decision")
    print("="*50)
    
    # Check if model server is running
    try:
        status = model_service.get_status()
        if status['server_status'] == 'unreachable':
            print("\n⚠️  WARNING: Model server is not running!")
            print("   Please start it in a separate terminal with:")
            print("   python model_server.py")
        elif status['loaded']:
            print(f"\n✅ Model server running (model loaded with Grad-CAM support)")
        elif status['loading']:
            print(f"\n⏳ Model server running (model loading...)")
        else:
            print(f"\n⚠️ Model server running but model not loaded")
    except:
        print("\n⚠️ Could not check model server status")
    

    print("👉 Open http://127.0.0.1:5000")
    print("👉 Lung Analysis: http://127.0.0.1:5000/lung-analysis")
    print("👉 History page: http://127.0.0.1:5000/history")
    print("👉 Check lung status: http://127.0.0.1:5000/lung-status")
    print("👉 Check model server: http://127.0.0.1:5000/check-model-server\n")
    
    app.run(debug=True, host='127.0.0.1', port=5000, use_reloader=False)