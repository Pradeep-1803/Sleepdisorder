"""Debug test that imports from the same location as the API."""
import sys
from pathlib import Path

# Add the app directory to the path like main.py does
sys.path.insert(0, str(Path(__file__).parent / "app"))

# Now import like main.py does
from preprocessor import (
    SleepAssessmentInput,
    preprocess_input,
    get_input_features_dict,
    get_selected_features_dict,
    CLASS_NAMES
)
from dsern_model import DSERNEnsemble
import numpy as np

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
print(f"Input: {test_input}")

# Preprocess
features = preprocess_input(test_input)
print(f"\nPreprocessed features shape: {features.shape}")
print(f"Preprocessed features: {features}")

# Load model and predict
print("\nLoading ensemble model...")
model_dir = Path(__file__).parent / "app" / "model_artifacts"
print(f"Model dir: {model_dir}")

ensemble = DSERNEnsemble(model_dir)
print(f"\nLoaded {len(ensemble.models)} models")

# Predict
print("\nRunning prediction...")
prediction, probs, confidence = ensemble.predict(features)
print(f"Prediction: {prediction}")
print(f"Probabilities: {probs}")
print(f"Confidence: {confidence}%")

print("\nPrediction completed successfully!")
