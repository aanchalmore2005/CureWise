# modules/health_predictor.py

def calculate_bmi(weight, height):
    """Calculate BMI from weight (kg) and height (cm)"""
    if not weight or not height:
        return None
    height_m = height / 100
    return round(weight / (height_m ** 2), 1)

def get_bmi_category(bmi):
    """Get BMI category"""
    if not bmi:
        return "Unknown"
    if bmi < 18.5:
        return "Underweight"
    elif bmi < 25:
        return "Normal"
    elif bmi < 30:
        return "Overweight"
    else:
        return "Obese"

def predict_diabetes_risk(age, bmi, blood_sugar, family_history=False):
    """Predict diabetes risk based on factors"""
    risk_score = 0
    reasons = []
    
    # Age factor
    if age > 45:
        risk_score += 30
        reasons.append("Age > 45 increases diabetes risk")
    elif age > 35:
        risk_score += 15
        reasons.append("Age > 35 is a moderate risk factor")
    
    # BMI factor
    if bmi:
        if bmi > 30:
            risk_score += 30
            reasons.append("BMI > 30 (Obese) significantly increases risk")
        elif bmi > 25:
            risk_score += 15
            reasons.append("BMI > 25 (Overweight) increases risk")
    
    # Blood sugar factor
    if blood_sugar:
        if blood_sugar > 126:
            risk_score += 40
            reasons.append("Fasting blood sugar > 126 mg/dL indicates diabetes")
        elif blood_sugar > 100:
            risk_score += 20
            reasons.append("Fasting blood sugar > 100 mg/dL indicates prediabetes")
    
    # Family history
    if family_history:
        risk_score += 20
        reasons.append("Family history of diabetes increases risk")
    
    # Determine risk level
    if risk_score >= 70:
        level = "High"
    elif risk_score >= 40:
        level = "Medium"
    else:
        level = "Low"
    
    return {
        "risk_level": level,
        "risk_score": risk_score,
        "confidence": min(risk_score + 30, 95),
        "reasons": reasons
    }

def predict_hypertension_risk(age, bmi, bp_systolic, bp_diastolic, smoker=False):
    """Predict hypertension risk based on factors"""
    risk_score = 0
    reasons = []
    
    # Age factor
    if age > 60:
        risk_score += 25
        reasons.append("Age > 60 significantly increases hypertension risk")
    elif age > 40:
        risk_score += 15
        reasons.append("Age > 40 increases hypertension risk")
    
    # BMI factor
    if bmi:
        if bmi > 30:
            risk_score += 20
            reasons.append("Obesity is a major risk factor for hypertension")
        elif bmi > 25:
            risk_score += 10
            reasons.append("Overweight increases hypertension risk")
    
    # Blood pressure readings
    if bp_systolic and bp_diastolic:
        if bp_systolic >= 140 or bp_diastolic >= 90:
            risk_score += 40
            reasons.append("Current BP readings indicate hypertension")
        elif bp_systolic >= 130 or bp_diastolic >= 80:
            risk_score += 20
            reasons.append("Current BP readings indicate elevated BP")
    
    # Smoking
    if smoker:
        risk_score += 15
        reasons.append("Smoking increases hypertension risk")
    
    # Determine risk level
    if risk_score >= 70:
        level = "High"
    elif risk_score >= 40:
        level = "Medium"
    else:
        level = "Low"
    
    return {
        "risk_level": level,
        "risk_score": risk_score,
        "confidence": min(risk_score + 30, 95),
        "reasons": reasons
    }

def predict_heart_disease_risk(age, bmi, bp_systolic, cholesterol, smoker=False, diabetes=False):
    """Predict heart disease risk based on factors"""
    risk_score = 0
    reasons = []
    
    # Age factor
    if age > 50:
        risk_score += 20
        reasons.append("Age > 50 increases heart disease risk")
    elif age > 40:
        risk_score += 10
        reasons.append("Age > 40 is a moderate risk factor")
    
    # BMI factor
    if bmi:
        if bmi > 30:
            risk_score += 15
            reasons.append("Obesity increases heart disease risk")
        elif bmi > 25:
            risk_score += 8
            reasons.append("Overweight increases heart disease risk")
    
    # Blood pressure
    if bp_systolic and bp_systolic >= 140:
        risk_score += 15
        reasons.append("High blood pressure increases heart disease risk")
    
    # Cholesterol
    if cholesterol:
        if cholesterol > 240:
            risk_score += 20
            reasons.append("High cholesterol (>240) significantly increases risk")
        elif cholesterol > 200:
            risk_score += 10
            reasons.append("Borderline high cholesterol increases risk")
    
    # Diabetes
    if diabetes:
        risk_score += 15
        reasons.append("Diabetes increases heart disease risk")
    
    # Smoking
    if smoker:
        risk_score += 15
        reasons.append("Smoking significantly increases heart disease risk")
    
    # Determine risk level
    if risk_score >= 70:
        level = "High"
    elif risk_score >= 40:
        level = "Medium"
    else:
        level = "Low"
    
    return {
        "risk_level": level,
        "risk_score": risk_score,
        "confidence": min(risk_score + 30, 95),
        "reasons": reasons
    }

def analyze_health_report(user_data, current_data):
    """
    Main function to analyze health report
    user_data: from profile (age, height, conditions, etc.)
    current_data: from form (bp, blood_sugar, weight, symptoms)
    """
    # Calculate BMI using profile height and current weight
    bmi = calculate_bmi(current_data.get('weight'), user_data.get('height'))
    
    # Check conditions
    conditions = user_data.get('conditions', [])
    has_diabetes = 'diabetes' in conditions
    has_hypertension = 'hypertension' in conditions
    
    # Get smoking status
    smoker = user_data.get('smoking') == 'current'
    
    # Run predictions
    diabetes_risk = predict_diabetes_risk(
        age=user_data.get('age'),
        bmi=bmi,
        blood_sugar=current_data.get('blood_sugar'),
        family_history=has_diabetes
    )
    
    hypertension_risk = predict_hypertension_risk(
        age=user_data.get('age'),
        bmi=bmi,
        bp_systolic=current_data.get('bp_systolic'),
        bp_diastolic=current_data.get('bp_diastolic'),
        smoker=smoker
    )
    
    heart_risk = predict_heart_disease_risk(
        age=user_data.get('age'),
        bmi=bmi,
        bp_systolic=current_data.get('bp_systolic'),
        cholesterol=current_data.get('cholesterol'),
        smoker=smoker,
        diabetes=has_diabetes
    )
    
    return {
        'bmi': bmi,
        'bmi_category': get_bmi_category(bmi),
        'diabetes': diabetes_risk,
        'hypertension': hypertension_risk,
        'heart_disease': heart_risk,
        'recommendations': generate_recommendations(diabetes_risk, hypertension_risk, heart_risk)
    }

def generate_recommendations(diabetes, hypertension, heart):
    """Generate health recommendations based on risks"""
    recommendations = []
    
    if diabetes['risk_level'] == 'High':
        recommendations.append("Consult a doctor for diabetes screening")
        recommendations.append("Monitor blood sugar regularly")
        recommendations.append("Reduce sugar and carbohydrate intake")
    elif diabetes['risk_level'] == 'Medium':
        recommendations.append("Consider getting your blood sugar checked")
        recommendations.append("Maintain a healthy diet with limited sugars")
    
    if hypertension['risk_level'] == 'High':
        recommendations.append("Monitor blood pressure daily")
        recommendations.append("Reduce sodium intake")
        recommendations.append("Exercise regularly")
    elif hypertension['risk_level'] == 'Medium':
        recommendations.append("Check blood pressure weekly")
        recommendations.append("Limit salt and processed foods")
    
    if heart['risk_level'] == 'High':
        recommendations.append("Consult a cardiologist")
        recommendations.append("Start regular cardiovascular exercise")
        recommendations.append("Consider cholesterol-lowering diet")
    elif heart['risk_level'] == 'Medium':
        recommendations.append("Incorporate more heart-healthy foods")
        recommendations.append("Aim for 30 minutes of exercise daily")
    
    if not recommendations:
        recommendations.append("Your health metrics look good! Maintain healthy habits.")
    
    return recommendations