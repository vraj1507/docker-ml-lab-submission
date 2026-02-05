# Docker ML Lab - Iris Classification
# Author: Vraj Patel
# Date: February 3, 2026

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
from datetime import datetime

def main():
    """Train a Random Forest classifier on the Iris dataset"""
    
    print("="*60)
    print(f"🚀 Starting ML Model Training at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)
    
    # Load the famous Iris dataset
    print("\n📊 Loading Iris dataset...")
    iris = load_iris()
    X, y = iris.data, iris.target
    print(f"   Dataset loaded: {len(X)} samples, {X.shape[1]} features")
    
    # Split data: 80% training, 20% testing
    print("\n✂️  Splitting data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=50
    )
    print(f"   Training samples: {len(X_train)}")
    print(f"   Testing samples: {len(X_test)}")
    
    # Train the Random Forest model
    print("\n🌲 Training Random Forest classifier...")
    model = RandomForestClassifier(n_estimators=150, random_state=50)
    model.fit(X_train, y_train)
    print("   Model training completed!")
    
    # Evaluate the model
    print("\n📈 Evaluating model performance...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"   ✨ Model Accuracy: {accuracy:.2%}")
    
    # Save the trained model
    model_filename = 'vraj_iris_model.pkl'
    print(f"\n💾 Saving model to {model_filename}...")
    joblib.dump(model, model_filename)
    print("   Model saved successfully!")
    
    print("\n" + "="*60)
    print(f"✅ Model training completed successfully at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)

if __name__ == '__main__':
    main()
