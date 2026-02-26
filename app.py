from flask import Flask, render_template, session, redirect, url_for, request, jsonify
import firebase_admin
from firebase_admin import credentials, auth, firestore
from functools import wraps
import os

app = Flask(__name__)
app.secret_key = 'curewise-secret-key-2025'  # You can change this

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
# AUTHENTICATION ROUTES (NEW)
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

@app.route('/profile')
@login_required
def profile():
    """Profile page (protected)"""
    # Get user data from Firestore
    user_ref = db.collection('users').document(session['user_id'])
    user_data = user_ref.get().to_dict() if user_ref.get().exists else {}
    return render_template('profile.html', user=user_data)

# ============================================
# YOUR EXISTING ROUTES (KEPT EXACTLY AS IS)
# ============================================

# Home
@app.route('/')
def home():
    return render_template('index.html')

# About
@app.route('/about')
def about():
    return render_template('about.html')

# Services
@app.route('/service')
def service():
    return render_template('service.html')

# Department
@app.route('/department')
def department():
    return render_template('department.html')

@app.route('/department-single')
def department_single():
    return render_template('department-single.html')

# Doctor
@app.route('/doctor')
def doctor():
    return render_template('doctor.html')

@app.route('/doctor-single')
def doctor_single():
    return render_template('doctor-single.html')

# Appointment
@app.route('/appointment')
def appointment():
    return render_template('appoinment.html')  # keep spelling as your file

# Blog
@app.route('/blog')
def blog():
    return render_template('blog-sidebar.html')

@app.route('/blog-single')
def blog_single():
    return render_template('blog-single.html')

# Contact
@app.route('/contact')
def contact():
    return render_template('contact.html')


if __name__ == '__main__':
    app.run(debug=True)