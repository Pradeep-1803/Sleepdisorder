"""Test preprocessing pipeline to find the bug."""
import numpy as np
from app.preprocessor import (
    SleepAssessmentInput,
    engineer_features,
    scale_features,
    select_features,
    preprocess_input
)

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

# Test feature engineering
features = engineer_features(
    gender=test_input.gender,
    age=test_input.age,
    occupation=test_input.occupation,
    sleep_duration=test_input.sleep_duration,
    quality_of_sleep=test_input.quality_of_sleep,
    physical_activity_level=test_input.physical_activity_level,
    stress_level=test_input.stress_level,
    bmi_category=test_input.bmi_category,
    heart_rate=test_input.heart_rate,
    daily_steps=test_input.daily_steps,
    blood_pressure=test_input.blood_pressure
)

print(f"\nEngineered features shape: {features.shape}")
print(f"Engineered features: {features}")

# Test scaling
scaled = scale_features(features)
print(f"\nScaled features shape: {scaled.shape}")
print(f"Scaled features: {scaled}")

# Test selection
selected = select_features(scaled)
print(f"\nSelected features shape: {selected.shape}")
print(f"Selected features: {selected}")

# Test full pipeline
result = preprocess_input(test_input)
print(f"\nFinal result shape: {result.shape}")
print(f"Final result: {result}")

print("\nAll preprocessing steps completed successfully!")
