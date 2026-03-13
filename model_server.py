"""
Standalone Model Server - Runs in separate process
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
    """Prediction endpoint"""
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
        
        # Get results
        predicted_idx = np.argmax(predictions)
        predicted_class = class_names[predicted_idx]
        confidence = float(predictions[predicted_idx]) * 100
        
        # Probabilities
        probabilities = {}
        for i, class_name in enumerate(class_names):
            probabilities[class_name] = float(predictions[i]) * 100
        
        # Risk level
        risk_level = "Low"
        if predicted_class == "Pneumonia":
            risk_level = "Medium"
            if confidence > 80:
                risk_level = "High"
        elif predicted_class == "COVID":
            risk_level = "High"
        
        # Recommendations
        recommendations = generate_recommendations(predicted_class, confidence)
        
        return jsonify({
            'success': True,
            'prediction': predicted_class,
            'confidence': round(confidence, 2),
            'risk_level': risk_level,
            'probabilities': probabilities,
            'recommendations': recommendations,
            'message': f"Detected: {predicted_class} with {confidence:.1f}% confidence"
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
# @app.route('/predict', methods=['POST'])
# def predict():
#     """Prediction endpoint"""
#     global model, model_loaded
    
#     if not model_loaded:
#         if loading:
#             return jsonify({'success': False, 'error': 'Model is loading'}), 503
#         else:
#             # Try to load
#             threading.Thread(target=load_model).start()
#             return jsonify({'success': False, 'error': 'Model loading started'}), 202
    
#     if 'image' not in request.files:
#         return jsonify({'success': False, 'error': 'No image uploaded'}), 400
    
#     file = request.files['image']
    
#     # Save temporarily
#     temp_path = f"/tmp/{file.filename}"
#     file.save(temp_path)
    
#     try:
#         # Preprocess
#         processed_img = preprocess_image(temp_path)
#         if processed_img is None:
#             return jsonify({'success': False, 'error': 'Failed to preprocess image'}), 400
        
#         # Predict
#         predictions = model.predict(processed_img, verbose=0)[0]
        
#         # Get results
#         predicted_idx = np.argmax(predictions)
#         predicted_class = class_names[predicted_idx]
#         confidence = float(predictions[predicted_idx]) * 100
        
#         # Probabilities
#         probabilities = {}
#         for i, class_name in enumerate(class_names):
#             probabilities[class_name] = float(predictions[i]) * 100
        
#         # Risk level
#         risk_level = "Low"
#         if predicted_class == "Pneumonia":
#             risk_level = "Medium"
#             if confidence > 80:
#                 risk_level = "High"
#         elif predicted_class == "COVID":
#             risk_level = "High"
        
#         # Recommendations
#         recommendations = generate_recommendations(predicted_class, confidence)
        
#         return jsonify({
#             'success': True,
#             'prediction': predicted_class,
#             'confidence': round(confidence, 2),
#             'risk_level': risk_level,
#             'probabilities': probabilities,
#             'recommendations': recommendations,
#             'message': f"Detected: {predicted_class} with {confidence:.1f}% confidence"
#         })
        
#     except Exception as e:
#         return jsonify({'success': False, 'error': str(e)}), 500
#     finally:
#         # Clean up
#         try:
#             os.remove(temp_path)
#         except:
#             pass

def generate_recommendations(prediction, confidence):
    """Generate recommendations"""
    if prediction == "Normal":
        return [
            "Your X-ray appears normal. Continue maintaining good health.",
            "Regular exercise and balanced diet recommended.",
            "Annual check-ups are advised for preventive care."
        ]
    elif prediction == "Pneumonia":
        recs = [
            "⚠️ Consult a healthcare provider immediately.",
            "Antibiotics may be prescribed for bacterial pneumonia.",
            "Get plenty of rest and stay hydrated.",
            "Monitor your temperature and symptoms."
        ]
        if confidence > 80:
            recs.insert(0, "🚨 URGENT: High confidence pneumonia detection - seek medical attention immediately!")
        return recs
    elif prediction == "COVID":
        return [
            "🚨 URGENT: Isolate immediately and contact healthcare provider.",
            "Get tested for COVID-19 as soon as possible.",
            "Monitor oxygen levels using a pulse oximeter.",
            "Watch for emergency signs: difficulty breathing, persistent chest pain."
        ]
    return []

if __name__ == '__main__':
    # Start loading in background
    threading.Thread(target=load_model).start()
    print("🚀 Model server starting on port 5001...")
    app.run(host='127.0.0.1', port=5001, debug=False, use_reloader=False)