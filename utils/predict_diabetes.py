import joblib
import numpy as np
import os
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class DiabetesPredictor:
    """
    Diabetes Prediction Utility
    """
    
    def __init__(self):
        """Initialize the predictor by loading the model"""
        self.model = None
        self.features = None
        self.accuracy = None
        self.load_model()
    
    def load_model(self):
        """Load the trained model from file"""
        try:
            # Try to load the full model data first
            model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                                      'models', 'diabetes_model.pkl')
            
            if os.path.exists(model_path):
                model_data = joblib.load(model_path)
                
                # Check if it's the full model data or just the model
                if isinstance(model_data, dict) and 'model' in model_data:
                    self.model = model_data['model']
                    self.features = model_data.get('features')
                    self.accuracy = model_data.get('accuracy')
                else:
                    # It's just the model
                    self.model = model_data
                    self.features = ['Pregnancies', 'Glucose', 'BloodPressure', 
                                    'SkinThickness', 'Insulin', 'BMI', 
                                    'DiabetesPedigreeFunction', 'Age']
            else:
                # Try the simple model
                simple_model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                                                'models', 'diabetes_model_simple.pkl')
                if os.path.exists(simple_model_path):
                    self.model = joblib.load(simple_model_path)
                    self.features = ['Pregnancies', 'Glucose', 'BloodPressure', 
                                    'SkinThickness', 'Insulin', 'BMI', 
                                    'DiabetesPedigreeFunction', 'Age']
                else:
                    raise FileNotFoundError("Model file not found")
            
            print(f"✅ Diabetes model loaded successfully!")
            if self.accuracy:
                print(f"   Model accuracy: {self.accuracy:.2%}")
            
        except Exception as e:
            print(f"❌ Error loading diabetes model: {str(e)}")
            self.model = None
    
    def predict(self, pregnancies, glucose, blood_pressure, skin_thickness, 
                insulin, bmi, dpf, age):
        """
        Predict diabetes risk based on input parameters
        
        Args:
            pregnancies: Number of pregnancies
            glucose: Glucose level
            blood_pressure: Blood pressure value
            skin_thickness: Skin thickness value
            insulin: Insulin level
            bmi: Body Mass Index
            dpf: Diabetes Pedigree Function
            age: Age of the person
        
        Returns:
            dict: Prediction result with risk assessment
        """
        if self.model is None:
            return {
                'error': 'Model not loaded. Please train the model first.',
                'prediction': None,
                'risk_level': 'Unknown',
                'message': 'Model unavailable'
            }
        
        try:
            # Prepare input array
            input_features = np.array([[
                float(pregnancies),
                float(glucose),
                float(blood_pressure),
                float(skin_thickness),
                float(insulin),
                float(bmi),
                float(dpf),
                float(age)
            ]])
            
            # Make prediction
            prediction = self.model.predict(input_features)[0]
            
            # Get prediction probability if available
            probability = None
            if hasattr(self.model, 'predict_proba'):
                proba = self.model.predict_proba(input_features)[0]
                probability = proba[1] if prediction == 1 else proba[0]
            
            # Determine risk level
            if prediction == 1:
                risk_level = 'High'
                message = 'High Risk of Diabetes'
                color = 'red'
                icon = '⚠️'
                recommendations = [
                    'Consult with a healthcare provider immediately',
                    'Monitor your blood sugar regularly',
                    'Consider lifestyle modifications',
                    'Follow up for proper diabetes management'
                ]
            else:
                risk_level = 'Low'
                message = 'Low Risk of Diabetes'
                color = 'green'
                icon = '✅'
                recommendations = [
                    'Maintain a healthy lifestyle',
                    'Regular exercise is recommended',
                    'Keep monitoring your health',
                    'Annual check-ups are advisable'
                ]
            
            # Add specific recommendations based on values
            detailed_recommendations = []
            
            if bmi > 30:
                detailed_recommendations.append('Your BMI indicates obesity - consider weight management')
            elif bmi > 25:
                detailed_recommendations.append('Your BMI indicates overweight - healthy diet recommended')
            
            if glucose > 140:
                detailed_recommendations.append('High glucose levels - monitor carbohydrate intake')
            
            if blood_pressure > 80:
                detailed_recommendations.append('Blood pressure is elevated - reduce sodium intake')
            
            if age > 45:
                detailed_recommendations.append('Age is a risk factor - regular screening recommended')
            
            # Combine recommendations
            all_recommendations = recommendations + detailed_recommendations
            
            return {
                'prediction': int(prediction),
                'risk_level': risk_level,
                'message': message,
                'color': color,
                'icon': icon,
                'probability': float(probability) if probability is not None else None,
                'confidence': f"{probability*100:.1f}%" if probability is not None else "N/A",
                'recommendations': all_recommendations[:5],  # Limit to 5 recommendations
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
            return {
                'error': f'Prediction error: {str(e)}',
                'prediction': None,
                'risk_level': 'Error',
                'message': 'An error occurred during prediction'
            }
    
    def predict_from_profile(self, user_data, current_measurements=None):
        """
        Predict diabetes risk using user profile data
        
        Args:
            user_data: Dictionary containing user profile data
            current_measurements: Optional current measurements
        
        Returns:
            dict: Prediction result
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