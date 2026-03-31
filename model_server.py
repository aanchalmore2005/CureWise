"""
Standalone Model Server - Runs in separate process
Enhanced with confidence-based prediction thresholds
"""
from flask import Flask, request, jsonify
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import threading
import time
import sys

# Disable TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

app = Flask(__name__)

# Global model
model = None
model_loaded = False
loading = False
class_names = ['Normal', 'Pneumonia', 'COVID']
img_size = 224

# ============================================
# CONFIDENCE THRESHOLD CONFIGURATION
# ============================================
MIN_CONFIDENCE = 60.0  # Minimum confidence to make a definitive prediction
UNCERTAIN_THRESHOLD = 15.0  # If top two probabilities differ by less than this, mark as uncertain
HIGH_RISK_THRESHOLD = 85.0
MEDIUM_RISK_THRESHOLD = 60.0

def load_model():
    """Load the model"""
    global model, model_loaded, loading
    loading = True
    try:
        model_path = 'models/lung_xray_model.h5'
        print(f"📦 Loading model from {model_path}...")
        model = tf.keras.models.load_model(model_path, compile=False)
        model.compile()
        
        # Warm-up
        dummy = np.zeros((1, img_size, img_size, 3))
        _ = model.predict(dummy, verbose=0)
        
        model_loaded = True
        print("✅ Model loaded successfully")
    except Exception as e:
        print(f"❌ Model loading failed: {e}")
    finally:
        loading = False

def preprocess_image(img_path):
    """Preprocess image for prediction"""
    try:
        img = image.load_img(img_path, target_size=(img_size, img_size))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0
        return img_array
    except Exception as e:
        print(f"❌ Preprocessing error: {e}")
        return None

def make_smart_prediction(predictions):
    """
    Enhanced prediction logic with confidence thresholds
    Returns: (predicted_class, confidence, risk_level, is_certain, probabilities)
    """
    # Get sorted indices
    sorted_indices = np.argsort(predictions)[::-1]
    top1_prob = predictions[sorted_indices[0]] * 100
    top2_prob = predictions[sorted_indices[1]] * 100
    
    top1_class = class_names[sorted_indices[0]]
    top2_class = class_names[sorted_indices[1]]
    
    # Calculate probability gap
    prob_gap = top1_prob - top2_prob
    
    # Build probabilities dict
    probabilities = {}
    for i, class_name in enumerate(class_names):
        probabilities[class_name] = float(predictions[i]) * 100
    
    # ============================================
    # SMART DECISION LOGIC
    # ============================================
    
    # Case 1: Very high confidence - definitive prediction
    if top1_prob >= MIN_CONFIDENCE and prob_gap >= UNCERTAIN_THRESHOLD:
        predicted_class = top1_class
        confidence = top1_prob
        is_certain = True
        
        # Risk level based on confidence
        if confidence >= HIGH_RISK_THRESHOLD:
            risk_level = "High"
        elif confidence >= MEDIUM_RISK_THRESHOLD:
            risk_level = "Medium"
        else:
            risk_level = "Low"
    
    # Case 2: Low confidence but clear gap - still uncertain
    elif top1_prob < MIN_CONFIDENCE and prob_gap >= UNCERTAIN_THRESHOLD:
        predicted_class = "Uncertain"
        confidence = top1_prob
        is_certain = False
        risk_level = "Requires Review"
    
    # Case 3: Small gap between top predictions - model is confused
    elif prob_gap < UNCERTAIN_THRESHOLD:
        # Model is uncertain between two classes
        if top1_class == "COVID" or top2_class == "COVID":
            # If COVID is in top 2, be extra cautious
            predicted_class = "Suspicious - Needs Medical Review"
            risk_level = "High"
        else:
            predicted_class = "Uncertain - Further Analysis Required"
            risk_level = "Medium"
        confidence = top1_prob
        is_certain = False
    
    # Case 4: Very low confidence across all classes
    elif top1_prob < 50:
        predicted_class = "Low Quality / Insufficient Data"
        confidence = top1_prob
        is_certain = False
        risk_level = "Requires Retake"
    
    else:
        # Fallback: safe prediction with warning
        predicted_class = top1_class + " (Low Confidence)"
        confidence = top1_prob
        is_certain = False
        risk_level = "Low"
    
    return predicted_class, confidence, risk_level, is_certain, probabilities

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'alive',
        'model_loaded': model_loaded,
        'loading': loading
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Enhanced prediction endpoint with confidence thresholds"""
    global model, model_loaded
    
    if not model_loaded:
        if loading:
            return jsonify({'success': False, 'error': 'Model is loading'}), 503
        else:
            # Try to load
            threading.Thread(target=load_model).start()
            return jsonify({'success': False, 'error': 'Model loading started'}), 202
    
    if 'image' not in request.files:
        return jsonify({'success': False, 'error': 'No image uploaded'}), 400
    
    file = request.files['image']
    
    # Create temp directory if it doesn't exist
    temp_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'temp')
    os.makedirs(temp_dir, exist_ok=True)
    
    # Save temporarily with safe filename
    from werkzeug.utils import secure_filename
    safe_filename = secure_filename(file.filename)
    temp_path = os.path.join(temp_dir, safe_filename)
    file.save(temp_path)
    print(f"💾 Saved temp file to: {temp_path}")
    
    try:
        # Preprocess
        processed_img = preprocess_image(temp_path)
        if processed_img is None:
            return jsonify({'success': False, 'error': 'Failed to preprocess image'}), 400
        
        # Predict
        predictions = model.predict(processed_img, verbose=0)[0]
        
        # Use smart prediction logic
        predicted_class, confidence, risk_level, is_certain, probabilities = make_smart_prediction(predictions)
        
        # Generate appropriate recommendations based on certainty
        recommendations = generate_recommendations(predicted_class, confidence, is_certain)
        
        # Prepare message
        if is_certain:
            message = f"Detected: {predicted_class} with {confidence:.1f}% confidence"
        elif predicted_class == "Uncertain - Further Analysis Required":
            message = f"⚠️ The model is uncertain between {class_names[np.argsort(predictions)[-1]]} and {class_names[np.argsort(predictions)[-2]]}. Please consult a healthcare provider."
        elif predicted_class == "Suspicious - Needs Medical Review":
            message = f"⚠️ COVID-19 suspected but low confidence ({confidence:.1f}%). Immediate medical review recommended."
        else:
            message = f"⚠️ Low confidence prediction ({confidence:.1f}%). Please ensure proper X-ray quality and consider re-analysis."
        
        return jsonify({
            'success': True,
            'prediction': predicted_class,
            'confidence': round(confidence, 2),
            'risk_level': risk_level,
            'probabilities': probabilities,
            'recommendations': recommendations,
            'is_certain': is_certain,
            'message': message
        })
        
    except Exception as e:
        print(f"❌ Prediction error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500
    finally:
        # Clean up
        try:
            os.remove(temp_path)
            print(f"🧹 Cleaned up temp file: {temp_path}")
        except Exception as e:
            print(f"⚠️ Cleanup error: {e}")

def generate_recommendations(prediction, confidence, is_certain):
    """Generate appropriate recommendations based on prediction certainty"""
    
    # For uncertain predictions
    if not is_certain:
        return [
            "⚠️ The AI model is uncertain about this X-ray image",
            "Please ensure the X-ray is of good quality (clear, properly positioned)",
            "Consider repeating the X-ray with better quality",
            "🚨 Consult a radiologist or healthcare provider for confirmation",
            "Do not rely solely on this AI prediction for diagnosis"
        ]
    
    # For certain predictions
    if "Normal" in prediction or prediction == "Normal":
        return [
            "✅ Your X-ray appears normal based on AI analysis",
            "Continue maintaining a healthy lifestyle",
            "Regular exercise and balanced diet recommended",
            "Annual check-ups advised for preventive care"
        ]
    elif "Pneumonia" in prediction:
        recs = [
            "⚠️ Consult a healthcare provider immediately",
            "Antibiotics may be prescribed for bacterial pneumonia",
            "Get plenty of rest and stay hydrated",
            "Monitor your temperature and breathing",
            "Seek emergency care if you experience difficulty breathing"
        ]
        if confidence > 85:
            recs.insert(0, "🚨 HIGH CONFIDENCE: Immediate medical attention recommended")
        return recs
    elif "COVID" in prediction or "Suspicious" in prediction:
        return [
            "🚨 URGENT: Isolate immediately and contact healthcare provider",
            "Get tested for COVID-19 as soon as possible",
            "Monitor oxygen levels using a pulse oximeter",
            "Watch for emergency signs: difficulty breathing, persistent chest pain",
            "Do not delay seeking medical care"
        ]
    elif "Uncertain" in prediction:
        return [
            "⚠️ AI analysis is uncertain - manual review required",
            "Consult a radiologist for proper interpretation",
            "Ensure X-ray quality is optimal",
            "Consider repeating the scan if quality is poor"
        ]
    else:
        return [
            "Consult with a healthcare provider for proper diagnosis",
            "Share this AI analysis with your doctor",
            "Regular health monitoring is recommended"
        ]

if __name__ == '__main__':
    # Start loading in background
    threading.Thread(target=load_model).start()
    print("=" * 60)
    print("🚀 LUNG X-RAY MODEL SERVER (Enhanced with Confidence Thresholds)")
    print("=" * 60)
    print(f"⚙️  Configuration:")
    print(f"   - Minimum confidence: {MIN_CONFIDENCE}%")
    print(f"   - Uncertainty threshold: {UNCERTAIN_THRESHOLD}% gap")
    print(f"   - Risk thresholds: High > {HIGH_RISK_THRESHOLD}%, Medium > {MEDIUM_RISK_THRESHOLD}%")
    print("=" * 60)
    app.run(host='127.0.0.1', port=5001, debug=False, use_reloader=False)