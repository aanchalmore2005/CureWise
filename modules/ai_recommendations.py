# modules/ai_recommendations.py
"""
AI-Powered Recommendation Engine
Generates personalized diet, exercise, and lifestyle recommendations
based on health predictions
"""

class AIRecommendationEngine:
    """Intelligent recommendation engine - no API key needed, uses smart algorithms"""
    
    def __init__(self):
        pass
    
    def generate_all_recommendations(self, health_data):
        """Generate complete set of AI-powered recommendations"""
        
        return {
            'diet_plan': self._generate_diet_plan(health_data),
            'exercise_plan': self._generate_exercise_plan(health_data),
            'lifestyle_tips': self._generate_lifestyle_tips(health_data),
            'priority_actions': self._generate_priority_actions(health_data),
            'weekly_goals': self._generate_weekly_goals(health_data)
        }
    
    def _generate_diet_plan(self, data):
        """Generate personalized diet recommendations"""
        diabetes_risk = data.get('diabetes_risk', 'Low')
        bmi = data.get('bmi', 25)
        glucose = data.get('glucose', 100)
        hypertension_risk = data.get('hypertension_risk', 'Low')
        
        recommendations = []
        
        # Diabetes-specific diet advice
        if diabetes_risk == 'High':
            recommendations.append({
                'type': 'critical',
                'title': '🩸 Blood Sugar Control',
                'advice': 'Follow a low-glycemic index diet. Avoid white rice, white bread, and sugary drinks completely.',
                'foods_to_eat': ['Leafy greens (spinach, kale)', 'Whole grains (quinoa, oats, brown rice)', 'Lean proteins (chicken, fish, tofu)', 'Legumes (lentils, chickpeas)', 'Berries (strawberries, blueberries)'],
                'foods_to_avoid': ['Sugary drinks and sodas', 'White bread and pasta', 'Pastries and sweets', 'Processed snacks', 'White rice'],
                'meal_timing': 'Eat small, frequent meals every 3-4 hours to maintain stable blood sugar'
            })
        elif diabetes_risk == 'Medium':
            recommendations.append({
                'type': 'warning',
                'title': '📊 Pre-diabetes Management',
                'advice': 'Reduce sugar intake and increase fiber. Consider reducing portion sizes.',
                'foods_to_eat': ['High-fiber vegetables', 'Whole grains', 'Lean proteins', 'Nuts and seeds'],
                'foods_to_avoid': ['Sugary beverages', 'Refined carbohydrates', 'Processed foods'],
                'meal_timing': '3 balanced meals with healthy snacks if needed'
            })
        else:
            recommendations.append({
                'type': 'good',
                'title': '✅ Maintain Healthy Diet',
                'advice': 'Continue with balanced nutrition. Your current diet is working well.',
                'foods_to_eat': ['Colorful vegetables', 'Whole fruits', 'Whole grains', 'Lean proteins'],
                'foods_to_avoid': ['Limit processed foods', 'Moderate sugar intake'],
                'meal_timing': 'Regular meal schedule with portion control'
            })
        
        # BMI-specific advice
        if bmi > 30:
            recommendations.append({
                'type': 'critical',
                'title': '⚖️ Weight Management Priority',
                'advice': f'Your BMI is {bmi:.1f} (Obese). Weight loss of 5-10% would significantly improve health.',
                'calorie_target': 'Aim for 500-750 calorie deficit per day',
                'meal_strategy': 'Use smaller plates, eat slowly, stop when 80% full'
            })
        elif bmi > 25:
            recommendations.append({
                'type': 'warning',
                'title': '📏 Healthy Weight Goal',
                'advice': f'Your BMI is {bmi:.1f} (Overweight). Even modest weight loss helps.',
                'calorie_target': 'Aim for 300-500 calorie deficit per day',
                'meal_strategy': 'Focus on portion control and increasing vegetables'
            })
        
        # Hypertension-specific diet
        if hypertension_risk == 'High':
            recommendations.append({
                'type': 'critical',
                'title': '❤️ DASH Diet for Blood Pressure',
                'advice': 'Follow the DASH diet (Dietary Approaches to Stop Hypertension)',
                'foods_to_eat': ['Potassium-rich foods (bananas, sweet potatoes, spinach)', 'Low-sodium options', 'Calcium-rich foods'],
                'foods_to_avoid': ['High-sodium foods', 'Processed meats', 'Canned soups', 'Pickled foods'],
                'sodium_limit': 'Keep sodium under 1500mg per day'
            })
        
        return recommendations
    
    def _generate_exercise_plan(self, data):
        """Generate personalized exercise recommendations"""
        heart_risk = data.get('heart_risk', 'Low')
        hypertension_risk = data.get('hypertension_risk', 'Low')
        diabetes_risk = data.get('diabetes_risk', 'Low')
        bmi = data.get('bmi', 25)
        age = data.get('age', 30)
        
        recommendations = []
        
        # Heart/BP specific
        if heart_risk == 'High' or hypertension_risk == 'High':
            recommendations.append({
                'phase': 'Week 1-2: Starting Phase',
                'activity': 'Slow walking',
                'duration': '10-15 minutes',
                'frequency': '3 times daily',
                'caution': '⚠️ Get doctor approval before starting'
            })
            recommendations.append({
                'phase': 'Week 3-4: Building Phase',
                'activity': 'Brisk walking + light stretching',
                'duration': '20-25 minutes',
                'frequency': 'Once daily',
                'caution': 'Monitor BP before and after exercise'
            })
            recommendations.append({
                'phase': 'Month 2+: Maintenance',
                'activity': 'Walking, swimming, or cycling',
                'duration': '30-40 minutes',
                'frequency': '5 days/week',
                'caution': 'Keep intensity moderate'
            })
        elif diabetes_risk == 'High':
            recommendations.append({
                'phase': 'Best for Blood Sugar',
                'activity': 'Brisk walking, jogging, or cycling',
                'duration': '30-45 minutes',
                'frequency': '5-6 days/week',
                'timing': 'Best 1-2 hours after meals'
            })
            recommendations.append({
                'phase': 'Strength Training',
                'activity': 'Bodyweight exercises, resistance bands',
                'duration': '20 minutes',
                'frequency': '2-3 times/week',
                'benefit': 'Improves insulin sensitivity'
            })
        elif bmi > 30:
            recommendations.append({
                'phase': 'Low-Impact Cardio',
                'activity': 'Swimming, water aerobics, stationary bike',
                'duration': '20-30 minutes',
                'frequency': '4-5 days/week',
                'benefit': 'Protects joints while burning calories'
            })
            recommendations.append({
                'phase': 'Gradual Progression',
                'activity': 'Increase duration and intensity slowly',
                'duration': 'Work up to 45 minutes',
                'frequency': '5 days/week',
                'benefit': 'Sustainable weight loss'
            })
        else:
            recommendations.append({
                'phase': 'Cardio Fitness',
                'activity': 'Brisk walking, jogging, or cycling',
                'duration': '30-45 minutes',
                'frequency': '5 days/week',
                'benefit': 'Heart health and endurance'
            })
            recommendations.append({
                'phase': 'Strength Training',
                'activity': 'Resistance training or weight lifting',
                'duration': '20-30 minutes',
                'frequency': '2-3 times/week',
                'benefit': 'Muscle maintenance and metabolism'
            })
        
        # Age-specific
        if age > 50:
            recommendations.append({
                'phase': 'Mobility Focus',
                'activity': 'Yoga, Tai Chi, or stretching',
                'duration': '15-20 minutes',
                'frequency': 'Daily',
                'benefit': 'Balance and flexibility'
            })
        
        return recommendations
    
    def _generate_lifestyle_tips(self, data):
        """Generate lifestyle and wellness tips"""
        diabetes_risk = data.get('diabetes_risk', 'Low')
        hypertension_risk = data.get('hypertension_risk', 'Low')
        
        tips = [
            "😴 Sleep 7-8 hours nightly - poor sleep affects blood sugar and blood pressure",
            "💧 Drink 8-10 glasses of water daily - dehydration can spike blood sugar",
            "🧘 Practice 10 minutes of deep breathing or meditation daily for stress reduction"
        ]
        
        if diabetes_risk != 'Low':
            tips.append("📊 Consider getting a glucometer to track blood sugar patterns")
            tips.append("📝 Keep a food diary to identify what affects your blood sugar")
        
        if hypertension_risk != 'Low':
            tips.append("🩸 Monitor blood pressure at home and keep a log for your doctor")
            tips.append("🧂 Read food labels - hidden sodium is everywhere!")
        
        tips.append("👨‍⚕️ Schedule regular check-ups every 6 months based on your risk levels")
        
        return tips
    
    def _generate_priority_actions(self, data):
        """Generate top priority actions based on highest risk"""
        risks = {
            'Diabetes': data.get('diabetes_risk', 'Low'),
            'Hypertension': data.get('hypertension_risk', 'Low'),
            'Heart Disease': data.get('heart_risk', 'Low')
        }
        
        # Find highest risk
        highest_risk = max(risks, key=lambda x: {'High': 3, 'Medium': 2, 'Low': 1}[risks[x]])
        risk_level = risks[highest_risk]
        
        actions = []
        
        if risk_level == 'High':
            actions.append(f"🔴 HIGH PRIORITY: Schedule a doctor's appointment for {highest_risk} screening")
            actions.append(f"📋 Begin daily monitoring of {'blood sugar' if highest_risk == 'Diabetes' else 'blood pressure'}")
            if highest_risk == 'Diabetes':
                actions.append("🥗 Start a low-glycemic diet immediately")
            elif highest_risk == 'Hypertension':
                actions.append("🧂 Reduce sodium intake to under 1500mg daily")
            else:
                actions.append("🏃 Start with light walking 10-15 minutes daily")
        elif risk_level == 'Medium':
            actions.append(f"🟡 MEDIUM PRIORITY: Schedule check-up within 3 months")
            actions.append("📊 Track your health metrics weekly")
            actions.append("🍎 Focus on diet and exercise improvements")
        else:
            actions.append(f"🟢 LOW PRIORITY: Maintain healthy habits")
            actions.append("✅ Annual check-up recommended")
            actions.append("🎯 Set personal wellness goals")
        
        # BMI action
        bmi = data.get('bmi', 25)
        if bmi > 30:
            actions.append("⚖️ Weight management is your top priority - consult a nutritionist")
        elif bmi > 25:
            actions.append("📏 Focus on portion control and increasing physical activity")
        
        return actions[:5]  # Return top 5 actions
    
    def _generate_weekly_goals(self, data):
        """Generate achievable weekly goals"""
        diabetes_risk = data.get('diabetes_risk', 'Low')
        bmi = data.get('bmi', 25)
        
        goals = []
        
        if diabetes_risk == 'High':
            goals.append("📉 Reduce sugar intake by 50% this week")
            goals.append("🚶 Walk 10,000 steps daily")
            goals.append("🥗 Eat vegetables with every meal")
        elif diabetes_risk == 'Medium':
            goals.append("🍎 Replace one sugary drink with water daily")
            goals.append("🚶 Walk 8,000 steps daily")
            goals.append("🍚 Replace white rice with brown rice/quinoa")
        else:
            goals.append("🥬 Eat 5 servings of vegetables daily")
            goals.append("💧 Drink 8 glasses of water daily")
            goals.append("😴 Get 7+ hours of sleep nightly")
        
        if bmi > 30:
            goals.append("⚖️ Lose 0.5-1 kg this week (safe sustainable rate)")
            goals.append("🍽️ Practice portion control at every meal")
        
        goals.append("📝 Track your progress in a health journal")
        
        return goals