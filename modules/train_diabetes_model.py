import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os
import sys

# Add parent directory to path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def train_diabetes_model():
    """
    Train a Random Forest model for diabetes prediction
    """
    print("=" * 50)
    print("Training Diabetes Prediction Model")
    print("=" * 50)
    
    # 1. Load the dataset
    dataset_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                                'datasets', 'diabetes.csv')
    
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset not found at {dataset_path}")
        print("Please download the dataset from Kaggle and place it in the datasets folder.")
        return False
    
    data = pd.read_csv(dataset_path)
    print(f"\n✅ Dataset loaded successfully!")
    print(f"   Shape: {data.shape}")
    print(f"   Columns: {list(data.columns)}")
    
    # 2. Check for missing values
    print("\n📊 Missing values in dataset:")
    print(data.isnull().sum())
    
    # Handle zero values in certain columns (they might represent missing data)
    # For medical data, zeros in these columns are often invalid
    zero_columns = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    for col in zero_columns:
        zeros = (data[col] == 0).sum()
        if zeros > 0:
            print(f"   {col}: {zeros} zeros ({(zeros/len(data))*100:.1f}%)")
    
    # Replace zeros with median for certain columns (common practice)
    data_clean = data.copy()
    for col in ['Glucose', 'BloodPressure', 'BMI']:
        data_clean[col] = data_clean[col].replace(0, data_clean[col].median())
    
    # For SkinThickness and Insulin, zeros might be valid, but we'll replace with median
    # as many zeros could indicate missing data
    for col in ['SkinThickness', 'Insulin']:
        data_clean[col] = data_clean[col].replace(0, data_clean[col].median())
    
    print("\n✅ Data preprocessing completed")
    
    # 3. Prepare features and target
    # Note: We're keeping 'Pregnancies' as it's a valid feature
    X = data_clean.drop('Outcome', axis=1)
    y = data_clean['Outcome']
    
    print(f"\n📊 Features: {list(X.columns)}")
    print(f"📊 Target: Outcome (0 = Non-Diabetic, 1 = Diabetic)")
    print(f"   Class distribution:\n{y.value_counts()}")
    
    # 4. Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n📊 Data split:")
    print(f"   Training set: {X_train.shape[0]} samples")
    print(f"   Testing set: {X_test.shape[0]} samples")
    
    # 5. Train the model (using Random Forest for better accuracy)
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    
    print("\n🔄 Training Random Forest model...")
    model.fit(X_train, y_train)
    
    # 6. Evaluate the model
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n✅ Model training completed!")
    print(f"   Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Non-Diabetic', 'Diabetic']))
    
    print("\n📊 Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"   True Negatives: {cm[0,0]}")
    print(f"   False Positives: {cm[0,1]}")
    print(f"   False Negatives: {cm[1,0]}")
    print(f"   True Positives: {cm[1,1]}")
    
    # 7. Feature importance
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\n📊 Feature Importance:")
    for idx, row in feature_importance.iterrows():
        print(f"   {row['feature']}: {row['importance']:.4f}")
    
    # 8. Save the model
    model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                              'models', 'diabetes_model.pkl')
    
    # Save both model and feature names
    model_data = {
        'model': model,
        'features': list(X.columns),
        'accuracy': accuracy,
        'feature_importance': feature_importance.to_dict('records')
    }
    
    joblib.dump(model_data, model_path)
    print(f"\n💾 Model saved to: {model_path}")
    
    # Also save just the model for backward compatibility
    model_simple_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                                     'models', 'diabetes_model_simple.pkl')
    joblib.dump(model, model_simple_path)
    print(f"💾 Simple model saved to: {model_simple_path}")
    
    return True

if __name__ == "__main__":
    train_diabetes_model()