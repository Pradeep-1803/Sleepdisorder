# Context Engine Specification

## SleepWell AI Buddy - Sleep Disorder Prediction System

### 1. System Overview

The **SleepWell AI Buddy** is a full-stack web application that provides intelligent sleep disorder prediction and personalized health recommendations. The system leverages the **DSERN v2 (Deep Sleep Disorder Epsilon Residual Network)** model - a scientifically validated AI model trained on the Sleep Health and Lifestyle Dataset (SHLS).

#### Target Performance Metrics
- **Accuracy**: 93.81% (surpassing 93% threshold)
- **Precision**: 93.90%
- **Recall**: 93.81%
- **F1-Score**: 93.84%
- **ROC-AUC**: 0.963

#### Supported Predictions
- **Insomnia** - Difficulty falling asleep or staying asleep
- **None** - No sleep disorder detected
- **Sleep Apnea** - Breathing interruptions during sleep

---

### 2. User Context & Journey

#### Primary User Personas
1. **Health-Conscious Individual**: Seeks to understand their sleep health status
2. **Sleep Disorder Suspect**: Experiences symptoms and wants preliminary assessment
3. **Healthcare Provider**: Uses as a screening tool for patients
4. **Wellness Enthusiast**: Monitors sleep patterns for optimization

#### User Interaction Flow
```
Landing Page → Health Assessment Form → Prediction Analysis → Results & Recommendations
```

---

### 3. Input Data Context

#### Raw User Inputs (11 fields)
| Field | Type | Range/Options | Description |
|-------|------|----------------|-------------|
| Gender | Categorical | Male, Female | Biological sex |
| Age | Integer | 18-80 years | Patient age |
| Occupation | Categorical | 11 occupations | Current profession |
| Sleep Duration | Float | 1.0-12.0 hours | Nightly sleep duration |
| Quality of Sleep | Integer | 1-10 scale | Subjective sleep quality |
| Physical Activity Level | Integer | 0-120 min/day | Daily exercise duration |
| Stress Level | Integer | 1-10 scale | Perceived stress level |
| BMI Category | Categorical | Normal, Overweight, Obese | Body mass index category |
| Heart Rate | Integer | 40-120 bpm | Resting heart rate |
| Daily Steps | Integer | 0-20000 steps | Daily step count |
| Blood Pressure | String | "systolic/diastolic" | e.g., "120/80" |

#### Engineered Features (12 derived features)
| Feature | Formula | Description |
|---------|--------|-------------|
| Sleep_Quality_Duration | Quality × Duration | Combined sleep metric |
| Stress_Quality_Diff | Stress - Quality | Stress vs sleep quality delta |
| Sleep_Efficiency_Score | Duration / 8.0 | Normalized to 8hr baseline |
| Cardio_Load | Heart Rate × Activity / 60 | Cardiovascular load indicator |
| BP_Pulse_Pressure | Systolic - Diastolic | Arterial pulse pressure |
| Activity_Stress_Ratio | Activity / (Stress + 1) | Activity relative to stress |
| Steps_per_Age | Steps / Age | Activity normalized by age |
| BMI_BP_Product | BMI_encoded × Systolic | BMI-Blood pressure interaction |
| Sleep_Risk_Index | Composite formula | Overall sleep risk score |
| Metabolic_Fitness | Composite formula | Metabolic health indicator |
| Total_Sleep_Wellness | Composite formula | Overall sleep wellness score |

#### MI-Selected Features (16 final features for prediction)
1. Age
2. Occupation
3. Sleep Duration
4. BMI Category
5. Daily Steps
6. BP_Systolic
7. BP_Diastolic
8. Sleep_Quality_Duration
9. Sleep_Efficiency_Score
10. Cardio_Load
11. Activity_Stress_Ratio
12. Steps_per_Age
13. BMI_BP_Product
14. Sleep_Risk_Index
15. Metabolic_Fitness
16. Total_Sleep_Wellness

---

### 4. Technical Context

#### Model Architecture (DSERN-Slim)
- **Type**: Deep Neural Network with SE-ResNet blocks
- **Parameters**: ~7,000 (right-sized for small datasets)
- **Layers**: Stem(96) → ResBlock-SE(64) → Head(32) → Output(3)
- **Regularization**: L2 (5e-4), Dropout (0.25-0.4), Label Smoothing (0.0)
- **Optimizer**: AdamW with Cosine LR + Linear Warm-up
- **Training**: SMOTE for class balance, 7-seed ensemble

#### Ensemble Strategy
- **Members**: 7 models trained with seeds [42-48]
- **Aggregation**: Soft voting (probability averaging)
- **Diversity Source**: Weight initialization + SMOTE + Dropout variance

---

### 5. API Context

#### Prediction Endpoint
```
POST /api/v1/predict

Request Body:
{
  "gender": "Male",
  "age": 42,
  "occupation": "Software Engineer",
  "sleep_duration": 7.5,
  "quality_of_sleep": 8,
  "physical_activity_level": 45,
  "stress_level": 4,
  "bmi_category": "Normal",
  "heart_rate": 68,
  "daily_steps": 7500,
  "blood_pressure": "120/80"
}

Response:
{
  "prediction": "None",
  "probabilities": {
    "Insomnia": 0.0213,
    "None": 0.9482,
    "Sleep Apnea": 0.0305
  },
  "confidence": 94.82,
  "recommendations": ["Maintain current sleep schedule...", ...],
  "model_version": "DSERN_v2_20260303",
  "input_features": {...},
  "processed_features": {...}
}
```

#### Batch Prediction
```
POST /api/v1/predict/batch

Request Body:
{
  "records": [...]
}

Response:
{
  "predictions": [...],
  "summary": {
    "total": 100,
    "insomnia": 15,
    "none": 70,
    "sleep_apnea": 15
  }
}
```

---

### 6. Business Rules & Constraints

#### Input Validation
- Age must be between 18 and 80
- Sleep duration must be between 1.0 and 12.0 hours
- Heart rate must be between 40 and 120 bpm
- Daily steps must be between 0 and 30,000
- Blood pressure must be in "systolic/diastolic" format
- Quality and stress levels must be 1-10

#### Risk Thresholds
| Risk Level | Probability Range | Action |
|------------|-------------------|--------|
| Low | > 80% confidence | Routine monitoring |
| Moderate | 60-80% confidence | Consider lifestyle changes |
| High | < 60% confidence | Recommend medical consultation |

#### Privacy & Compliance
- No personally identifiable information stored
- Session-based predictions (no persistence)
- GDPR-compliant data handling

---

### 7. Version History

| Version | Date | Changes | Accuracy |
|---------|------|---------|----------|
| DSERN_v1 | 2024-Q4 | Initial release | 92.04% |
| DSERN_v2 | 2026-03-03 | Optimized with Optuna HP tuning | 93.81% |

---

### 8. References

- Alshammari, M.K. (2024). Sleep Disorder Classification using ANN+GA
- SHLS Dataset: Sleep Health and Lifestyle Dataset (374 samples)
- DSERN v2 Improvements Notebook: Optimized architecture with MI feature selection
