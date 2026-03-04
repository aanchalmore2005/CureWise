from flask import Flask, render_template, session, redirect, url_for, request, jsonify, flash
import firebase_admin
from firebase_admin import credentials, auth, firestore
from functools import wraps
import os
from datetime import datetime

app = Flask(__name__)
app.secret_key = 'curewise-secret-key-2025'

# Initialize Firebase Admin with your JSON file
cred = credentials.Certificate("curewise-firebase-adminsdk.json")
firebase_admin.initialize_app(cred)
db = firestore.client()

# Login required decorator
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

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
# PROFILE ROUTE - UPDATED WITH ALL FIELDS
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
# HEALTH REPORT ROUTES
# ============================================

@app.route('/health-report', methods=['GET', 'POST'])
@login_required
def health_report():
    """Health report form and analysis"""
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
            # Get current measurements from form
            current_data = {
                'bp_systolic': request.form.get('bp_systolic', type=int),
                'bp_diastolic': request.form.get('bp_diastolic', type=int),
                'blood_sugar': request.form.get('blood_sugar', type=float),
                'cholesterol': request.form.get('cholesterol', type=float),
                'weight': request.form.get('weight', type=float),
                'symptoms': request.form.get('symptoms', '')
            }
            
            # Import and run prediction
            from modules.health_predictor import analyze_health_report
            result = analyze_health_report(user_data, current_data)
            
            # Save prediction to Firestore
            prediction_ref = db.collection('predictions').document()
            prediction_ref.set({
                'user_id': session['user_id'],
                'type': 'health_report',
                'date': firestore.SERVER_TIMESTAMP,
                'input_data': current_data,
                'result': result,
                'profile_data': {
                    'age': user_data.get('age'),
                    'height': user_data.get('height'),
                    'conditions': user_data.get('conditions', [])
                }
            })
            
            return render_template('report_result.html', 
                                 user=user_data, 
                                 result=result,
                                 request=request)
        
        return render_template('report_form.html', user=user_data, age=age)
    
    except Exception as e:
        print("Health report error:", str(e))
        return f"Error: {str(e)}", 500

@app.route('/history')
@login_required
def history():
    """View prediction history"""
    try:
        # Get user's predictions from Firestore
        predictions_ref = db.collection('predictions').where('user_id', '==', session['user_id']).order_by('date', direction=firestore.Query.DESCENDING)
        predictions = predictions_ref.stream()
        
        prediction_list = []
        for pred in predictions:
            data = pred.to_dict()
            data['id'] = pred.id
            prediction_list.append(data)
        
        return render_template('history.html', predictions=prediction_list)
    
    except Exception as e:
        print("History error:", str(e))
        return f"Error: {str(e)}", 500

# ============================================
# YOUR EXISTING ROUTES
# ============================================

@app.route('/')
def home():
    return render_template('index.html')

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

if __name__ == '__main__':
    app.run(debug=True)