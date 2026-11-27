"""
Preprocessing Pipeline for DSERN v2 Sleep Disorder Prediction

This module handles:
1. Raw input validation and parsing
2. Feature engineering (11 raw → 23 total features)
3. Feature scaling using saved StandardScaler parameters
4. MI-based feature selection (23 → 16 features)
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from pydantic import BaseModel, field_validator


# ============================================================================
# ENCODING MAPPINGS
# ============================================================================

GENDER_ENCODING: Dict[str, float] = {
    "Male": 1.0,
    "Female": 0.0
}

BMI_ENCODING: Dict[str, float] = {
    "Normal": 0.0,
    "Overweight": 1.0,
    "Obese": 2.0
}

# Occupation encoding based on EXACT preprocessed training data
OCCUPATION_ENCODING: Dict[str, float] = {
    "Accountant": 0.098930,
    "Doctor": 0.189840,
    "Engineer": 0.168449,
    "Lawyer": 0.125668,
    "Manager": 0.002674,
    "Nurse": 0.195187,
    "Sales Representative": 0.005348,
    "Salesperson": 0.005348,     # mapped to same as Sales Representative
    "Software Engineer": 0.010695,
    "Teacher": 0.106952,
    "Scientist": 0.010695,       # Extracted from training
    "Other": 0.091000            # Mean fallback
}

CLASS_NAMES: List[str] = ["Insomnia", "None", "Sleep Apnea"]

# MI-selected feature indices (0-based in 23-feature array)
# These 16 indices were selected via Mutual Information in the original model
MI_SELECTED_INDICES: List[int] = [
    1,   # Age
    2,   # Occupation
    3,   # Sleep Duration
    7,   # BMI Category
    9,   # Daily Steps
    10,  # BP_Systolic
    11,  # BP_Diastolic
    12,  # Sleep_Quality_Duration
    14,  # Sleep_Efficiency_Score
    15,  # Cardio_Load
    17,  # Activity_Stress_Ratio
    18,  # Steps_per_Age
    19,  # BMI_BP_Product
    20,  # Sleep_Risk_Index
    21,  # Metabolic_Fitness
    22   # Total_Sleep_Wellness
]

# Original 23 feature names
FEATURE_NAMES: List[str] = [
    "Gender",
    "Age",
    "Occupation",
    "Sleep Duration",
    "Quality of Sleep",
    "Physical Activity Level",
    "Stress Level",
    "BMI Category",
    "Heart Rate",
    "Daily Steps",
    "BP_Systolic",
    "BP_Diastolic",
    "Sleep_Quality_Duration",
    "Stress_Quality_Diff",
    "Sleep_Efficiency_Score",
    "Cardio_Load",
    "BP_Pulse_Pressure",
    "Activity_Stress_Ratio",
    "Steps_per_Age",
    "BMI_BP_Product",
    "Sleep_Risk_Index",
    "Metabolic_Fitness",
    "Total_Sleep_Wellness"
]

# Scaling parameters from metadata (computed during training)
SCALER_MEAN: List[float] = [
    0.5053475935828877,
    42.18449197860963,
    0.1471160161919035,
    7.132085540077903,
    7.31283422459893,
    59.17112299465241,
    5.385026737967914,
    0.44919786096256686,
    70.16577540106952,
    6816.844919786096,
    128.55347593582889,
    84.64973262032086,
    52.99465236051835,
    -1.927807486631016,
    1.2937760059049423,
    90.29454493395147,
    43.903743315508024,
    12.312102094691067,
    168.06657015958572,
    60.88770053475936,
    0.9149732686937811,
    3346791420.2427664,
    6.449251373183919
]

SCALER_STD: List[float] = [
    0.4999714024250509,
    8.661530606217877,
    0.0471147627564501,
    0.7945923094192128,
    1.1953546401942918,
    20.802936349731223,
    1.772152494715317,
    0.5485390400856609,
    4.1301428563339595,
    1615.7512424734216,
    7.737752178345149,
    6.153368490410394,
    13.913559576145728,
    2.894329141993001,
    0.5603385054247514,
    8.779635804829534,
    2.256621130975574,
    5.940089873068114,
    51.62501633686751,
    74.78659985032314,
    1.482424820158526,
    3291502192.3818727,
    1.1966287261689799
]


# ============================================================================
# INPUT VALIDATION
# ============================================================================

class SleepAssessmentInput(BaseModel):
    """Validated input for sleep assessment prediction."""
    
    gender: str
    age: int
    occupation: str
    sleep_duration: float
    quality_of_sleep: int
    physical_activity_level: int
    stress_level: int
    bmi_category: str
    heart_rate: int
    daily_steps: int
    blood_pressure: str  # Format: "systolic/diastolic"
    
    @field_validator('age')
    @classmethod
    def validate_age(cls, v: int) -> int:
        if not 18 <= v <= 80:
            raise ValueError('Age must be between 18 and 80')
        return v
    
    @field_validator('sleep_duration')
    @classmethod
    def validate_sleep_duration(cls, v: float) -> float:
        if not 1.0 <= v <= 12.0:
            raise ValueError('Sleep duration must be between 1.0 and 12.0 hours')
        return v
    
    @field_validator('quality_of_sleep', 'stress_level')
    @classmethod
    def validate_rating(cls, v: int) -> int:
        if not 1 <= v <= 10:
            raise ValueError('Rating must be between 1 and 10')
        return v
    
    @field_validator('physical_activity_level')
    @classmethod
    def validate_activity(cls, v: int) -> int:
        if not 0 <= v <= 180:
            raise ValueError('Physical activity must be between 0 and 180 minutes')
        return v
    
    @field_validator('heart_rate')
    @classmethod
    def validate_heart_rate(cls, v: int) -> int:
        if not 40 <= v <= 140:
            raise ValueError('Heart rate must be between 40 and 140 bpm')
        return v
    
    @field_validator('daily_steps')
    @classmethod
    def validate_daily_steps(cls, v: int) -> int:
        if not 0 <= v <= 30000:
            raise ValueError('Daily steps must be between 0 and 30000')
        return v
    
    @field_validator('blood_pressure')
    @classmethod
    def validate_blood_pressure(cls, v: str) -> str:
        # Accept categorical blood pressure values
        bp_categories = {
            'normal': (120, 80),
            'elevated': (130, 85),
            'high': (140, 90),
            'very high': (160, 100)
        }
        
        v_lower = v.lower().strip()
        if v_lower in bp_categories:
            return v  # Will be converted to numeric during preprocessing
        
        # Also accept numeric format
        parts = v.split('/')
        if len(parts) != 2:
            raise ValueError('Blood pressure must be in format "systolic/diastolic" or "Normal/Elevated/High"')
        try:
            systolic = int(parts[0])
            diastolic = int(parts[1])
            if not (60 <= systolic <= 200 and 40 <= diastolic <= 130):
                raise ValueError('Invalid blood pressure values')
        except ValueError:
            raise ValueError('Blood pressure must contain valid integers')
        return v
    
    @field_validator('gender')
    @classmethod
    def validate_gender(cls, v: str) -> str:
        if v not in GENDER_ENCODING:
            raise ValueError(f'Gender must be one of: {list(GENDER_ENCODING.keys())}')
        return v
    
    @field_validator('bmi_category')
    @classmethod
    def validate_bmi_category(cls, v: str) -> str:
        if v not in BMI_ENCODING:
            raise ValueError(f'BMI category must be one of: {list(BMI_ENCODING.keys())}')
        return v
    
    @field_validator('occupation')
    @classmethod
    def validate_occupation(cls, v: str) -> str:
        # Normalize occupation
        normalized = v.strip()
        
        # Map common variations
        occupation_map = {
            "software developer": "Software Engineer",
            "software dev": "Software Engineer",
            "dev": "Software Engineer",
            "sales": "Sales Representative",
            "accountant": "Accountant",
            "doctor": "Doctor",
            "physician": "Doctor",
            "engineer": "Engineer",
            "lawyer": "Lawyer",
            "manager": "Manager",
            "nurse": "Nurse",
            "teacher": "Teacher",
            "technician": "Technician",
            "tech": "Technician"
        }
        
        if normalized.lower() in occupation_map:
            normalized = occupation_map[normalized.lower()]
        
        if normalized not in OCCUPATION_ENCODING:
            normalized = "Other"
        
        return normalized


# ============================================================================
# FEATURE ENGINEERING
# ============================================================================

def parse_blood_pressure(bp: str) -> Tuple[int, int]:
    """Parse blood pressure string to systolic and diastolic values."""
    # Blood pressure categories mapping
    bp_categories = {
        'normal': (120, 80),
        'elevated': (130, 85),
        'high': (140, 90),
        'very high': (160, 100)
    }
    
    bp_lower = bp.lower().strip()
    if bp_lower in bp_categories:
        return bp_categories[bp_lower]
    
    # Numeric format
    parts = bp.split('/')
    return int(parts[0]), int(parts[1])


def engineer_features(
    gender: str,
    age: int,
    occupation: str,
    sleep_duration: float,
    quality_of_sleep: int,
    physical_activity_level: int,
    stress_level: int,
    bmi_category: str,
    heart_rate: int,
    daily_steps: int,
    blood_pressure: str
) -> np.ndarray:
    """
    Engineer all 23 features from raw input.
    
    Returns:
        np.ndarray: 23-dimensional feature vector (unscaled)
    """
    # Parse blood pressure
    bp_systolic, bp_diastolic = parse_blood_pressure(blood_pressure)
    
    # Encode categorical variables
    gender_enc = GENDER_ENCODING[gender]
    occupation_enc = OCCUPATION_ENCODING.get(occupation, OCCUPATION_ENCODING["Other"])
    bmi_enc = BMI_ENCODING[bmi_category]
    
    # Build 23-feature array in order
    features = np.zeros(23, dtype=np.float32)
    
    # Original 11 features
    features[0] = gender_enc          # Gender
    features[1] = float(age)          # Age
    features[2] = occupation_enc      # Occupation
    features[3] = sleep_duration     # Sleep Duration
    features[4] = float(quality_of_sleep)  # Quality of Sleep
    features[5] = float(physical_activity_level)  # Physical Activity Level
    features[6] = float(stress_level)  # Stress Level
    features[7] = bmi_enc             # BMI Category
    features[8] = float(heart_rate)   # Heart Rate
    features[9] = float(daily_steps)   # Daily Steps
    features[10] = float(bp_systolic)  # BP_Systolic
    features[11] = float(bp_diastolic)  # BP_Diastolic
    
    # Engineered features (12-22)
    features[12] = quality_of_sleep * sleep_duration  # Sleep_Quality_Duration
    features[13] = stress_level - quality_of_sleep    # Stress_Quality_Diff
    features[14] = sleep_duration / 8.0               # Sleep_Efficiency_Score
    features[15] = heart_rate * (physical_activity_level / 60)  # Cardio_Load
    features[16] = bp_systolic - bp_diastolic          # BP_Pulse_Pressure
    features[17] = physical_activity_level / (stress_level + 1)  # Activity_Stress_Ratio
    features[18] = daily_steps / age                   # Steps_per_Age
    features[19] = bmi_enc * bp_systolic               # BMI_BP_Product
    
    # Sleep Risk Index (composite)
    features[20] = (
        (10 - quality_of_sleep) * 0.3 +
        stress_level * 0.25 +
        (bmi_enc + 1) * 0.2 +
        max(0, (bp_systolic - 120) / 20) * 0.25
    )
    
    # Metabolic Fitness
    features[21] = (
        max(0, 8 - abs(sleep_duration - 7)) * 0.35 +
        (quality_of_sleep / 10) * 0.3 +
        (physical_activity_level / 60) * 0.2 +
        (1 - bmi_enc / 2) * 0.15
    )
    
    # Total Sleep Wellness
    features[22] = (
        features[14] * 0.3 +  # Sleep_Efficiency_Score
        (quality_of_sleep / 10) * 0.3 +
        (1 - stress_level / 10) * 0.2 +
        (daily_steps / 8000) * 0.2
    )
    
    return features


def scale_features(features: np.ndarray) -> np.ndarray:
    """
    Apply StandardScaler transformation to ALL features.
    
    During training, StandardScaler was fit on all 23 features including
    categorical ones (Gender, Occupation, BMI). We must replicate this
    exactly to match the distribution the model was trained on.
    
    Args:
        features: 23-dimensional unscaled feature vector
        
    Returns:
        np.ndarray: 23-dimensional scaled feature vector
    """
    mean = np.array(SCALER_MEAN, dtype=np.float32)
    std = np.array(SCALER_STD, dtype=np.float32)
    
    # Avoid division by zero
    std = np.where(std == 0, 1.0, std)
    
    # Scale ALL features to match training pipeline
    scaled = (features - mean) / std
    
    return scaled


def select_features(features: np.ndarray) -> np.ndarray:
    """
    Select MI-top 16 features from 23 scaled features.
    These indices correspond to the original training pipeline.
    
    Args:
        features: 23-dimensional scaled feature vector
        
    Returns:
        np.ndarray: 16-dimensional selected feature vector
    """
    # MI-selected indices from original training metadata (these index into the 23 features)
    mi_indices = [1, 2, 3, 7, 9, 10, 11, 12, 14, 15, 17, 18, 19, 20, 21, 22]
    
    # Filter to only valid indices
    mi_indices = [i for i in mi_indices if 0 <= i < len(features)]
    
    # Select the MI-selected features
    selected = features[mi_indices].astype(np.float32)
    
    return selected


def preprocess_input(input_data: SleepAssessmentInput) -> np.ndarray:
    """
    Complete preprocessing pipeline: validation → engineering → scaling → selection.
    
    Args:
        input_data: Validated sleep assessment input
        
    Returns:
        np.ndarray: 16-dimensional model-ready feature vector
    """
    # Engineer features (23 dims)
    features = engineer_features(
        gender=input_data.gender,
        age=input_data.age,
        occupation=input_data.occupation,
        sleep_duration=input_data.sleep_duration,
        quality_of_sleep=input_data.quality_of_sleep,
        physical_activity_level=input_data.physical_activity_level,
        stress_level=input_data.stress_level,
        bmi_category=input_data.bmi_category,
        heart_rate=input_data.heart_rate,
        daily_steps=input_data.daily_steps,
        blood_pressure=input_data.blood_pressure
    )
    
    # Scale features (23 dims)
    scaled = scale_features(features)
    
    # Select MI-top features (16 dims)
    selected = select_features(scaled)
    
    return selected


def get_input_features_dict(input_data: SleepAssessmentInput) -> Dict:
    """Get dictionary of raw input features for display."""
    return {
        "gender": input_data.gender,
        "age": input_data.age,
        "occupation": input_data.occupation,
        "sleep_duration": input_data.sleep_duration,
        "quality_of_sleep": input_data.quality_of_sleep,
        "physical_activity_level": input_data.physical_activity_level,
        "stress_level": input_data.stress_level,
        "bmi_category": input_data.bmi_category,
        "heart_rate": input_data.heart_rate,
        "daily_steps": input_data.daily_steps,
        "blood_pressure": input_data.blood_pressure
    }


def get_selected_features_dict(features: np.ndarray) -> Dict:
    """Get dictionary of selected features for display."""
    selected_names = [
        "Age", "Occupation", "Sleep Duration", "BMI Category", "Daily Steps",
        "BP_Systolic", "BP_Diastolic", "Sleep_Quality_Duration",
        "Sleep_Efficiency_Score", "Cardio_Load", "Activity_Stress_Ratio",
        "Steps_per_Age", "BMI_BP_Product", "Sleep_Risk_Index",
        "Metabolic_Fitness", "Total_Sleep_Wellness"
    ]
    
    return {name: float(val) for name, val in zip(selected_names, features[:len(selected_names)])}
