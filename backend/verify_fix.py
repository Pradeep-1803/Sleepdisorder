"""Verify that the model now produces varied predictions for different inputs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "app"))

from preprocessor import SleepAssessmentInput, preprocess_input
from dsern_model import DSERNEnsemble, get_risk_level

model_dir = Path(__file__).parent / "app" / "model_artifacts"
ensemble = DSERNEnsemble(model_dir)

test_cases = [
    {"label": "Healthy person",        "gender": "Male",   "age": 28, "occupation": "Doctor",    "sleep_duration": 8.0, "quality_of_sleep": 9, "physical_activity_level": 60, "stress_level": 2, "bmi_category": "Normal",     "heart_rate": 65, "daily_steps": 10000, "blood_pressure": "110/70"},
    {"label": "Insomnia profile",      "gender": "Female", "age": 45, "occupation": "Lawyer",    "sleep_duration": 4.5, "quality_of_sleep": 3, "physical_activity_level": 10, "stress_level": 9, "bmi_category": "Normal",     "heart_rate": 80, "daily_steps": 3000,  "blood_pressure": "130/85"},
    {"label": "Sleep apnea profile",   "gender": "Male",   "age": 55, "occupation": "Manager",   "sleep_duration": 6.0, "quality_of_sleep": 5, "physical_activity_level": 15, "stress_level": 7, "bmi_category": "Obese",      "heart_rate": 90, "daily_steps": 2000,  "blood_pressure": "150/95"},
    {"label": "Default form values",   "gender": "Male",   "age": 30, "occupation": "Software Engineer", "sleep_duration": 7.0, "quality_of_sleep": 7, "physical_activity_level": 30, "stress_level": 5, "bmi_category": "Normal", "heart_rate": 70, "daily_steps": 5000,  "blood_pressure": "120/80"},
]

print("=" * 70)
print("VERIFICATION: Testing varied inputs for varied predictions")
print("=" * 70)

predictions_seen = set()
for tc in test_cases:
    label = tc.pop("label")
    inp = SleepAssessmentInput(**tc)
    features = preprocess_input(inp)
    pred, probs, conf = ensemble.predict(features)
    risk = get_risk_level(conf, pred)
    predictions_seen.add(pred)
    
    print(f"\n{label}:")
    print(f"  Prediction: {pred}")
    print(f"  Confidence: {conf:.1f}%")
    print(f"  Risk Level: {risk}")
    print(f"  Probabilities: Insomnia={probs['Insomnia']:.3f}, None={probs['None']:.3f}, Sleep Apnea={probs['Sleep Apnea']:.3f}")

print(f"\n{'=' * 70}")
print(f"Unique predictions seen: {predictions_seen}")
if len(predictions_seen) > 1:
    print("SUCCESS: Model produces varied predictions!")
else:
    print("WARNING: Model still predicts only one class")
print("=" * 70)
