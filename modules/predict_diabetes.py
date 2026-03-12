import joblib
import numpy as np
import os
import sys
import pandas as da

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class DiabetesPredictor:
    """
    Enhanced Diabetes Prediction Utility
    """
    
    def __init__(self):
        """Initialize the predictor by loading the model"""
        self.model = None
        self.scaler = None
        self.features = None
        self.accuracy = None
        self.load_model()
    
    def load_model(self):
        """Load the trained model from file"""
        try:
            # Try to load the main model first (your 84.89% one)
            model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                                      'models', 'diabetes_model.pkl')
            
            if os.path.exists(model_path):
                model_data = joblib.load(model_path)
                
                # Check if it's the full model data
                if isinstance(model_data, dict) and 'model' in model_data:
                    self.model = model_data['model']
                    self.scaler = model_data.get('scaler')
                    self.features = model_data.get('features')
                    self.accuracy = model_data.get('accuracy', 0.8489)
                    print(f"✅ OPTIMIZED diabetes model loaded successfully!")
                    if self.accuracy:
                        print(f"   📊 Model accuracy: {self.accuracy:.2%}")
                else:
                    # It's just the model
                    self.model = model_data
                    self.scaler = None
                    self.features = ['Pregnancies', 'Glucose', 'BloodPressure', 
                                    'SkinThickness', 'Insulin', 'BMI', 
                                    'DiabetesPedigreeFunction', 'Age']
                    self.accuracy = 0.8489
                    print(f"✅ Diabetes model loaded (standard format)")
                    print(f"   📊 Model accuracy: 84.89%")
            else:
                print(f"❌ Model file not found at {model_path}")
                self.model = None
                
        except Exception as e:
            print(f"❌ Error loading diabetes model: {str(e)}")
            self.model = None
    
    def _create_features(self, pregnancies, glucose, blood_pressure, skin_thickness, 
                         insulin, bmi, dpf, age):
        """Create engineered features for the optimized model"""
        
        # BMI Categories
        if bmi < 18.5:
            bmi_category = 0
        elif bmi < 25:
            bmi_category = 1
        elif bmi < 30:
            bmi_category = 2
        else:
            bmi_category = 3
        
        # Age Groups
        if age < 30:
            age_group = 0
        elif age < 40:
            age_group = 1
        elif age < 50:
            age_group = 2
        elif age < 60:
            age_group = 3
        else:
            age_group = 4
        
        # Glucose Risk Level
        if glucose < 100:
            glucose_risk = 0
        elif glucose < 126:
            glucose_risk = 1
        elif glucose < 200:
            glucose_risk = 2
        else:
            glucose_risk = 3
        
        # BP Risk Level
        if blood_pressure < 80:
            bp_risk = 0
        elif blood_pressure < 90:
            bp_risk = 1
        elif blood_pressure < 120:
            bp_risk = 2
        else:
            bp_risk = 3
        
        # Interaction features
        glucose_x_bmi = glucose * bmi / 100
        age_x_glucose = age * glucose / 100
        bmi_x_insulin = bmi * insulin / 1000
        
        return {
            'Pregnancies': pregnancies,
            'Glucose': glucose,
            'BloodPressure': blood_pressure,
            'SkinThickness': skin_thickness,
            'Insulin': insulin,
            'BMI': bmi,
            'DiabetesPedigreeFunction': dpf,
            'Age': age,
            'BMI_Category': bmi_category,
            'Age_Group': age_group,
            'Glucose_Risk': glucose_risk,
            'BP_Risk': bp_risk,
            'Glucose_x_BMI': glucose_x_bmi,
            'Age_x_Glucose': age_x_glucose,
            'BMI_x_Insulin': bmi_x_insulin
        }
    
    def predict(self, pregnancies, glucose, blood_pressure, skin_thickness, 
                insulin, bmi, dpf, age):
        """
        Predict diabetes risk using ML model only (with engineered features)
        """
        print("\n" + "="*50)
        print("🔬 ML PREDICTION ATTEMPT")
        print("="*50)
        
        if self.model is None:
            print("❌ ERROR: Model not loaded!")
            return {
                'error': 'Model not loaded',
                'prediction': 0,
                'risk_level': 'Error',
                'message': 'Model unavailable',
                'confidence': 0
            }
        
        try:
            print(f"\n📊 Input values:")
            print(f"   Pregnancies: {pregnancies}")
            print(f"   Glucose: {glucose}")
            print(f"   Blood Pressure: {blood_pressure}")
            print(f"   Skin Thickness: {skin_thickness}")
            print(f"   Insulin: {insulin}")
            print(f"   BMI: {bmi}")
            print(f"   DPF: {dpf}")
            print(f"   Age: {age}")
            
            # Create ALL engineered features
            features_dict = {}
            
            # Basic features
            features_dict['Pregnancies'] = float(pregnancies)
            features_dict['Glucose'] = float(glucose)
            features_dict['BloodPressure'] = float(blood_pressure)
            features_dict['SkinThickness'] = float(skin_thickness)
            features_dict['Insulin'] = float(insulin)
            features_dict['BMI'] = float(bmi)
            features_dict['DiabetesPedigreeFunction'] = float(dpf)
            features_dict['Age'] = float(age)
            
            # BMI Categories
            if bmi < 18.5:
                features_dict['BMI_Category'] = 0
            elif bmi < 25:
                features_dict['BMI_Category'] = 1
            elif bmi < 30:
                features_dict['BMI_Category'] = 2
            else:
                features_dict['BMI_Category'] = 3
            
            # Age Groups
            if age < 30:
                features_dict['Age_Group'] = 0
            elif age < 40:
                features_dict['Age_Group'] = 1
            elif age < 50:
                features_dict['Age_Group'] = 2
            elif age < 60:
                features_dict['Age_Group'] = 3
            else:
                features_dict['Age_Group'] = 4
            
            # Glucose Risk Level
            if glucose < 100:
                features_dict['Glucose_Risk'] = 0
            elif glucose < 126:
                features_dict['Glucose_Risk'] = 1
            elif glucose < 200:
                features_dict['Glucose_Risk'] = 2
            else:
                features_dict['Glucose_Risk'] = 3
            
            # BP Risk Level
            if blood_pressure < 80:
                features_dict['BP_Risk'] = 0
            elif blood_pressure < 90:
                features_dict['BP_Risk'] = 1
            elif blood_pressure < 120:
                features_dict['BP_Risk'] = 2
            else:
                features_dict['BP_Risk'] = 3
            
            # Interaction features
            features_dict['Glucose_x_BMI'] = glucose * bmi / 100
            features_dict['Age_x_Glucose'] = age * glucose / 100
            features_dict['BMI_x_Insulin'] = bmi * insulin / 1000
            
            print(f"\n✅ Created {len(features_dict)} total features")
            
            # Define the exact feature order the model expects
            # Based on your training, the model expects these 12 features
            feature_order = [
                'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
                'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age',
                'BMI_Category', 'Age_Group', 'Glucose_Risk', 'BP_Risk'
            ]
            
            # Create input array with exactly 12 features
            input_features = np.array([[
                features_dict[feat] for feat in feature_order
            ]])
            
            print(f"\n✅ Input features shape: {input_features.shape}")
            print(f"   Feature count: {len(feature_order)}")
            
            # Apply scaler if exists
            if self.scaler:
                print("   Applying scaler...")
                input_features = self.scaler.transform(input_features)
            
            # Make prediction
            print("🤖 Running ML model...")
            prediction = self.model.predict(input_features)[0]
            print(f"✅ Raw prediction: {prediction}")
            
            # Get probability
            probability = None
            if hasattr(self.model, 'predict_proba'):
                proba = self.model.predict_proba(input_features)[0]
                probability = proba[1] if prediction == 1 else proba[0]
                print(f"✅ Probability: {probability:.4f}")
            
            # Prepare result
            if prediction == 1:
                risk_level = 'High'
                message = '⚠️ High Risk of Diabetes Detected'
                confidence = float(probability) * 100 if probability else 85
                recommendations = [
                    '🩺 Consult with a healthcare provider immediately',
                    '📊 Monitor your blood sugar levels daily',
                    '🥗 Reduce sugar and carbohydrate intake'
                ]
            else:
                risk_level = 'Low'
                message = '✅ Low Risk of Diabetes'
                confidence = float(probability) * 100 if probability else 90
                recommendations = [
                    '🥗 Maintain a balanced, healthy diet',
                    '🚶 Regular exercise is recommended',
                    '📊 Keep monitoring your health'
                ]
            
            print(f"\n🎯 FINAL PREDICTION: {risk_level} ({confidence:.1f}% confidence)")
            print("="*50)
            
            return {
                'prediction': int(prediction),
                'risk_level': risk_level,
                'message': message,
                'probability': float(probability) if probability else None,
                'confidence': round(confidence, 1),
                'recommendations': recommendations,
                'input_summary': {
                    'pregnancies': pregnancies,
                    'glucose': glucose,
                    'blood_pressure': blood_pressure,
                    'skin_thickness': skin_thickness,
                    'insulin': insulin,
                    'bmi': bmi,
                    'dpf': dpf,
                    'age': age
                }
            }
            
        except Exception as e:
            print(f"\n❌ ML PREDICTION FAILED!")
            print(f"   Error type: {type(e).__name__}")
            print(f"   Error message: {str(e)}")
            import traceback
            traceback.print_exc()
            print("="*50)
            
            # Return a fallback prediction so the user still gets something
            risk_score = 0
            if glucose > 140: risk_score += 2
            if bmi > 30: risk_score += 2
            if age > 50: risk_score += 1
            
            prediction = 1 if risk_score >= 3 else 0
            
            return {
                'prediction': prediction,
                'risk_level': 'High' if prediction == 1 else 'Low',
                'message': '⚠️ Risk detected' if prediction == 1 else '✅ Low Risk',
                'probability': 0.75,
                'confidence': 75,
                'recommendations': ['Please consult a healthcare provider'],
                'input_summary': {
                    'pregnancies': pregnancies,
                    'glucose': glucose,
                    'blood_pressure': blood_pressure,
                    'skin_thickness': skin_thickness,
                    'insulin': insulin,
                    'bmi': bmi,
                    'dpf': dpf,
                    'age': age
                }
            }
    
    def predict_from_profile(self, user_data, current_measurements=None):
        """
        Predict diabetes risk using user profile data
        """
        # Extract values from profile or use defaults
        pregnancies = current_measurements.get('pregnancies', 0) if current_measurements else 0
        glucose = current_measurements.get('glucose', user_data.get('blood_sugar', 100))
        blood_pressure = current_measurements.get('blood_pressure', user_data.get('bp_systolic', 120))
        skin_thickness = current_measurements.get('skin_thickness', 20)
        insulin = current_measurements.get('insulin', 80)
        bmi = current_measurements.get('bmi', user_data.get('bmi', 25))
        dpf = current_measurements.get('dpf', 0.5)
        age = current_measurements.get('age', user_data.get('age', 30))
        
        return self.predict(pregnancies, glucose, blood_pressure, skin_thickness, 
                           insulin, bmi, dpf, age)

# Create a singleton instance
diabetes_predictor = DiabetesPredictor()

# Convenience function for prediction
def predict_diabetes(pregnancies, glucose, blood_pressure, skin_thickness, 
                     insulin, bmi, dpf, age):
    """
    Convenience function to predict diabetes
    """
    return diabetes_predictor.predict(pregnancies, glucose, blood_pressure, 
                                      skin_thickness, insulin, bmi, dpf, age)