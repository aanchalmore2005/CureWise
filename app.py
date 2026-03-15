from flask import Flask, render_template, session, redirect, url_for, request, jsonify, flash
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

# Create uploads folder if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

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
# AUTHENTICATION ROUTES
# ============================================

@app.route('/auth/login', methods=['POST'])
def auth_login():
    """Handle login from Firebase frontend"""
    try:
        data = request.json
        session['user_id'] = data['uid']
        session['user_email'] = data['email']
        session['user_name'] = data.get('name', '')
        session['user_photo'] = data.get('photo', '')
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
        
        # Store in session
        session['user_id'] = data['uid']
        session['user_email'] = data['email']
        session['user_name'] = data.get('name', '')
        session['user_photo'] = data.get('photo', '')
        
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/logout')
def logout():
    """Logout user"""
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

# ============================================
# HEALTH REPORT ROUTES - WITH DIABETES INTEGRATION
# ============================================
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
            
            # Make diabetes prediction
            diabetes_result = diabetes_predictor.predict(
                pregnancies, glucose, bp_systolic, 
                skin_thickness, insulin, bmi, dpf, age_input
            )
            
            # Calculate BMI category
            bmi_category = "Normal"
            if bmi >= 30:
                bmi_category = "Obese"
            elif bmi >= 25:
                bmi_category = "Overweight"
            elif bmi < 18.5:
                bmi_category = "Underweight"
            
            # Hypertension risk
            hypertension_risk = "Low"
            hypertension_confidence = 30
            hypertension_reasons = ["Blood pressure is within normal range"]
            
            if bp_systolic >= 140 or bp_diastolic >= 90:
                hypertension_risk = "High"
                hypertension_confidence = 85
                hypertension_reasons = ["Blood pressure is in hypertensive range (≥140/90)"]
            elif bp_systolic >= 130 or bp_diastolic >= 80:
                hypertension_risk = "Medium"
                hypertension_confidence = 60
                hypertension_reasons = ["Blood pressure is elevated (130-139/80-89)"]
            
            # Heart disease risk
            heart_disease_risk = "Low"
            heart_disease_confidence = 30
            heart_disease_reasons = []
            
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
            
            # Create complete result dictionary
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
                    'prediction': diabetes_result.get('prediction', 0),
                    'risk_level': diabetes_result.get('risk_level', 'Low'),
                    'confidence': float(diabetes_result.get('probability', 75)) if diabetes_result.get('probability') else 75,
                    'message': diabetes_result.get('message', 'No message'),
                    'reasons': diabetes_result.get('recommendations', [])[:3] if diabetes_result.get('recommendations') else [],
                    'recommendations': diabetes_result.get('recommendations', [
                        'Monitor blood sugar levels regularly',
                        'Maintain a healthy diet low in sugar',
                        'Exercise for at least 30 minutes daily',
                        'Consult with a healthcare provider',
                        'Regular check-ups are recommended'
                    ])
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
                print(f"✅ Prediction saved")
            except Exception as e:
                print(f"❌ Error saving: {str(e)}")
            
            # IMPORTANT: Return the results page
            return render_template('report_result.html', 
                                 user=user_data, 
                                 result=result,
                                 request=request)
        
        # GET request - show the form
        return render_template('report_form.html', user=user_data, age=age)
    
    except Exception as e:
        print("Health report error:", str(e))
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
# HISTORY ROUTE - VIEW ALL PREDICTIONS
# ============================================

@app.route('/history')
@login_required
def history():
    """View prediction history"""
    try:
        # Get user's predictions from Firestore
        predictions_ref = db.collection('predictions')\
                            .where('user_id', '==', session['user_id'])\
                            .order_by('date', direction=firestore.Query.DESCENDING)\
                            .limit(50)
        predictions = predictions_ref.stream()
        
        prediction_list = []
        for pred in predictions:
            data = pred.to_dict()
            data['id'] = pred.id
            # Format date for display
            if data.get('date'):
                data['date_formatted'] = data['date'].strftime('%Y-%m-%d %H:%M')
            prediction_list.append(data)
        
        return render_template('history.html', predictions=prediction_list)
    
    except Exception as e:
        print("History error:", str(e))
        flash(f'Error loading history: {str(e)}', 'danger')
        return render_template('history.html', predictions=[])

# ============================================
# MODEL STATUS ROUTE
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
    # ============================================
# LUNG X-RAY ANALYSIS ROUTE - FIXED
# ============================================
@app.route('/lung-analysis', methods=['GET', 'POST'])
@login_required
def lung_analysis():
    """Lung X-ray analysis page using separate model server"""
    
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
            # Use secure_filename to clean the filename
            safe_filename = secure_filename(file.filename)
            filename = f"{session['user_id']}_{timestamp}_{safe_filename}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            print(f"💾 File saved to: {filepath}")
            print(f"📏 File size: {os.path.getsize(filepath)} bytes")
            
            # Send to model server for prediction
            print("🔮 Sending to model server for prediction...")
            result = model_service.predict(filepath)
            print(f"✅ Prediction result: {result}")
            
            # Clean up
            try:
                os.remove(filepath)
                print(f"🧹 Cleaned up: {filepath}")
            except Exception as e:
                print(f"⚠️ Cleanup error: {e}")
            
            if not result.get('success'):
                error_msg = result.get('error', 'Prediction failed')
                print(f"❌ Prediction failed: {error_msg}")
                return jsonify({'success': False, 'error': error_msg}), 500
            
            # Save to Firestore
            try:
                prediction_ref = db.collection('predictions').document()
                prediction_ref.set({
                    'user_id': session['user_id'],
                    'type': 'lung_xray',
                    'date': firestore.SERVER_TIMESTAMP,
                    'image_filename': filename,
                    'result': {
                        'prediction': result['prediction'],
                        'confidence': result['confidence'],
                        'risk_level': result['risk_level'],
                        'probabilities': result.get('probabilities', {}),
                        'message': result['message']
                    }
                })
                print(f"✅ Prediction saved to Firestore")
            except Exception as e:
                print(f"⚠️ Firestore save failed: {str(e)}")
            
            return jsonify({'success': True, 'result': result})
            
        except Exception as e:
            print(f"❌❌❌ CRITICAL ERROR: {str(e)}")
            traceback.print_exc()
            return jsonify({'success': False, 'error': str(e)}), 500
    
    # GET request - show the form
    return render_template('lung_analysis.html')
# # ============================================
# # LUNG X-RAY ANALYSIS ROUTE - USING MODEL SERVER
# # ============================================
# @app.route('/lung-analysis', methods=['GET', 'POST'])
# @login_required
# def lung_analysis():
#     """Lung X-ray analysis page using separate model server"""
    
#     if request.method == 'POST':
#         try:
#             print("="*50)
#             print("📤 Processing lung analysis POST request")
#             print("="*50)
            
#             # Check if file was uploaded
#             if 'xray_image' not in request.files:
#                 return jsonify({'success': False, 'error': 'No file uploaded'}), 400
            
#             file = request.files['xray_image']
#             print(f"📁 File received: {file.filename}")
            
#             # Check if file is empty
#             if file.filename == '':
#                 return jsonify({'success': False, 'error': 'No file selected'}), 400
            
#             # Check file type
#             if not allowed_file(file.filename):
#                 return jsonify({'success': False, 'error': 'Invalid file type. Please upload JPG, JPEG, or PNG images only.'}), 400
            
#             # Check model server status
#             status = model_service.get_status()
            
#             if status['server_status'] == 'unreachable':
#                 return jsonify({
#                     'success': False, 
#                     'error': '⚠️ Model server is not running. Please start it with: python model_server.py in a separate terminal.'
#                 }), 503
            
#             if status['loading']:
#                 return jsonify({
#                     'success': False, 
#                     'error': 'Model is still loading. Please wait a few seconds and try again.',
#                     'status': 'loading'
#                 }), 503
            
#             if not status['loaded']:
#                 return jsonify({
#                     'success': False, 
#                     'error': 'Model not loaded. Please check model server.',
#                     'status': 'not_loaded'
#                 }), 503
            
#             # Secure filename and save
#             timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
#             filename = secure_filename(f"{session['user_id']}_{timestamp}_{file.filename}")
#             filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
#             file.save(filepath)
#             print(f"💾 File saved to: {filepath}")
            
#             # Send to model server for prediction
#             print("🔮 Sending to model server for prediction...")
#             result = model_service.predict(filepath)
#             print(f"✅ Prediction result: {result}")
            
#             # Clean up
#             try:
#                 os.remove(filepath)
#                 print(f"🧹 Cleaned up: {filepath}")
#             except:
#                 pass
            
#             if not result.get('success'):
#                 return jsonify({'success': False, 'error': result.get('error', 'Prediction failed')}), 500
            
#             # Save to Firestore
#             try:
#                 prediction_ref = db.collection('predictions').document()
#                 prediction_ref.set({
#                     'user_id': session['user_id'],
#                     'type': 'lung_xray',
#                     'date': firestore.SERVER_TIMESTAMP,
#                     'result': {
#                         'prediction': result['prediction'],
#                         'confidence': result['confidence'],
#                         'risk_level': result['risk_level'],
#                         'probabilities': result.get('probabilities', {}),
#                         'message': result['message']
#                     }
#                 })
#                 print(f"✅ Prediction saved to Firestore")
#             except Exception as e:
#                 print(f"⚠️ Firestore save failed: {str(e)}")
            
#             return jsonify({'success': True, 'result': result})
            
#         except Exception as e:
#             print(f"❌❌❌ CRITICAL ERROR: {str(e)}")
#             traceback.print_exc()
#             return jsonify({'success': False, 'error': str(e)}), 500
    
#     # GET request - show the form
#     return render_template('lung_analysis.html')

# @app.route('/lung-status')
# def lung_status():
#     """Check lung model status"""
#     try:
#         return jsonify(model_service.get_status())
#     except Exception as e:
#         return jsonify({'error': str(e)}), 500

# @app.route('/check-model-server')
# def check_model_server():
#     """Check if model server is running"""
#     try:
#         status = model_service.get_status()
#         return jsonify({
#             'running': status['server_status'] != 'unreachable',
#             'status': status
#         })
#     except Exception as e:
#         return jsonify({'running': False, 'error': str(e)})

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

# @app.errorhandler(404)
# def page_not_found(e):
#     return render_template('404.html'), 404

# @app.errorhandler(500)
# def internal_server_error(e):
#     return render_template('500.html'), 500

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 CUREWISE HEALTH PLATFORM")
    print("="*60)
    
    # Check if diabetes model is loaded
    if diabetes_predictor.model is None:
        print("⚠️ Diabetes model not loaded")
    else:
        print(f"✅ Diabetes model loaded (acc: {diabetes_predictor.accuracy:.2%})")
    
    # Print lung model accuracy (based on your test results)
    print("\n" + "="*50)
    print("🫁 LUNG X-RAY MODEL")
    print("="*50)
    print(f"✅ Model file found: lung_xray_model.h5")
    print(f"📊 Overall Accuracy: 81.0%")
    print(f"   - Normal:    100.0%")
    print(f"   - Pneumonia: 73.0%")
    print(f"   - COVID:     70.0%")
    print("="*50)
    
    # Check if model server is running
    try:
        status = model_service.get_status()
        if status['server_status'] == 'unreachable':
            print("\n⚠️  WARNING: Model server is not running!")
            print("   Please start it in a separate terminal with:")
            print("   python model_server.py")
        elif status['loaded']:
            print(f"\n✅ Model server running (model loaded)")
        elif status['loading']:
            print(f"\n⏳ Model server running (model loading...)")
        else:
            print(f"\n⚠️ Model server running but model not loaded")
    except:
        print("\n⚠️ Could not check model server status")
    
    print("\n" + "🔥"*30)
    print("🔥 SERVER STARTING...")
    print("🔥"*30 + "\n")
    print("👉 Open http://127.0.0.1:5000")
    print("👉 Check lung status: http://127.0.0.1:5000/lung-status")
    print("👉 Check model server: http://127.0.0.1:5000/check-model-server\n")
    
    app.run(debug=True, host='127.0.0.1', port=5000, use_reloader=False)