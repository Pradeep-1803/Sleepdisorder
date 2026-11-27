"""Test the full model prediction."""
import numpy as np
from pathlib import Path
from app.preprocessor import preprocess_input, SleepAssessmentInput
from app.dsern_model import DSERNEnsemble

# Test input
test_input = SleepAssessmentInput(
    gender="Male",
    age=35,
    occupation="Engineer",
    sleep_duration=6.5,
    quality_of_sleep=7,
    physical_activity_level=3,
    stress_level=4,
    bmi_category="Normal",
    heart_rate=70,
    daily_steps=5000,
    blood_pressure="120/80"
)

print("Input validated successfully")

# Preprocess
features = preprocess_input(test_input)
print(f"\nPreprocessed features shape: {features.shape}")
print(f"Preprocessed features: {features}")

# Load model and predict
print("\nLoading ensemble model...")
model_dir = Path(__file__).parent / "app" / "model_artifacts"
print(f"Model dir: {model_dir}")
print(f"Model dir exists: {model_dir.exists()}")
print(f"Files: {list(model_dir.glob('*'))}")

ensemble = DSERNEnsemble(model_dir)
print(f"\nLoaded {len(ensemble.models)} models")

# Predict
print("\nRunning prediction...")
prediction, probs, confidence = ensemble.predict(features)
print(f"Prediction: {prediction}")
print(f"Probabilities: {probs}")
print(f"Confidence: {confidence}%")

print("\nPrediction completed successfully!")
