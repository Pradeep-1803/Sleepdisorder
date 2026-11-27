# Intention Engineering Specification

## SleepWell AI Buddy - Sleep Disorder Prediction System

### Document Version: 1.0
### Date: 2026-03-09
### Status: Production Ready

---

## 1. Executive Summary

This document outlines the engineering approach for building a production-grade sleep disorder prediction system. The system implements the DSERN v2 (Deep Sleep Epsilon Residual Network) model as a web-accessible service, enabling real-time sleep disorder assessment for end-users.

**Primary Goal**: Deliver accurate (≥93%), reliable, and interpretable sleep disorder predictions through a user-friendly web interface.

---

## 2. System Architecture

### 2.1 High-Level Design

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                            CLIENT LAYER (React)                              │
│  ┌─────────────────┐  ┌──────────────────┐  ┌──────────────────────────┐  │
│  │  Landing Page   │  │ Assessment Form  │  │  Results & Recommendations│  │
│  └─────────────────┘  └──────────────────┘  └──────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼ HTTPS
┌─────────────────────────────────────────────────────────────────────────────┐
│                            API GATEWAY (FastAPI)                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                        /api/v1/predict                                │   │
│  │                        /api/v1/health                                 │   │
│  │                        /api/v1/model/info                             │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                    ┌─────────────────┼─────────────────┐
                    ▼                 ▼                 ▼
        ┌──────────────────┐  ┌────────────────┐  ┌─────────────────┐
        │  Preprocessing   │  │ DSERN v2 Model │  │  Recommendation│
        │    Pipeline      │  │   Ensemble     │  │     Engine     │
        └──────────────────┘  └────────────────┘  └─────────────────┘
```

### 2.2 Component Responsibilities

| Component | Responsibility | Technology |
|-----------|---------------|------------|
| Frontend | User interaction, form validation, result display | React 18, TypeScript |
| API Gateway | Request routing, validation, response formatting | FastAPI (Python 3.11) |
| Preprocessor | Feature engineering, scaling, feature selection | NumPy, Scikit-learn |
| Model Engine | TensorFlow model loading, inference, ensemble | TensorFlow 2.x |
| Recommender | Clinical recommendation generation | Rule-based engine |

---

## 3. Data Flow Specification

### 3.1 Input Processing Pipeline

```
User Input (11 raw fields)
         │
         ▼
┌──────────────────────────────────────────────────────────┐
│              RAW INPUT VALIDATION                         │
│  - Type checking                                          │
│  - Range validation                                       │
│  - Format validation (BP string)                          │
└──────────────────────────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────────────────────────┐
│              FEATURE ENGINEERING                          │
│  - Gender encoding (Male=1, Female=0)                    │
│  - Occupation encoding (LabelEncoder)                    │
│  - BMI encoding (Normal=0, Overweight=1, Obese=2)        │
│  - BP parsing (systolic/diastolic extraction)            │
│  - 12 engineered features computation                     │
└──────────────────────────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────────────────────────┐
│              SCALING (StandardScaler from training)       │
│  - 23 features scaled using stored mean/std             │
└──────────────────────────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────────────────────────┐
│              FEATURE SELECTION (MI-Top 16)               │
│  - Select 16 most informative features                   │
└──────────────────────────────────────────────────────────┘
         │
         ▼
Model-Ready Input (16 features)
```

### 3.2 Model Inference Pipeline

```
Scaled Features (16 dims)
         │
         ▼
┌──────────────────────────────────────────────────────────┐
│              7-MEMBER ENSEMBLE PREDICTION                  │
│  - Load 7 model weights (seeds 42-48)                   │
│  - Run forward pass on each model                        │
│  - Average softmax probabilities                        │
└──────────────────────────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────────────────────────┐
│              PROBABILITY AGGREGATION                     │
│  - Average across 7 ensemble members                    │
│  - Normalize to sum to 1.0                              │
└──────────────────────────────────────────────────────────┘
         │
         ▼
Prediction + Confidence + Per-Class Probabilities
```

---

## 4. Engineering Requirements

### 4.1 Backend Engineering

#### API Specifications
- **Framework**: FastAPI 0.109+
- **Port**: 8000 (development), 443 (production)
- **CORS**: Enabled for frontend origin
- **Rate Limiting**: 100 requests/minute per IP

#### Model Loading
- **Strategy**: Lazy loading on startup
- **Format**: TensorFlow Keras .h5 weights
- **Memory**: ~50MB GPU/CPU memory
- **Warm-up**: 3 dummy predictions on startup

#### Error Handling
```python
class PredictionError(Exception):
    """Base exception for prediction errors"""
    pass

class InputValidationError(PredictionError):
    """Invalid input data"""
    pass

class ModelLoadError(PredictionError):
    """Model loading failed"""
    pass

class InferenceError(PredictionError):
    """Prediction execution failed"""
    pass
```

### 4.2 Frontend Engineering

#### Tech Stack
- **Framework**: React 18.2+
- **Language**: TypeScript 5.0+
- **Build Tool**: Vite 5.0+
- **HTTP Client**: Axios
- **Styling**: Tailwind CSS 3.4+
- **Charts**: Recharts

#### Form Validation
- Real-time field validation
- Cross-field validation (BP format)
- Prevent submission until all valid
- Clear error messages per field

---

## 5. Feature Engineering Formulas

### 5.1 Engineered Features

```python
# Derived from 11 raw inputs to 12 engineered features

# Sleep Quality Duration
sleep_quality_duration = quality_of_sleep * sleep_duration

# Stress Quality Difference  
stress_quality_diff = stress_level - quality_of_sleep

# Sleep Efficiency Score
sleep_efficiency_score = sleep_duration / 8.0

# Cardiovascular Load
cardio_load = heart_rate * (physical_activity_level / 60)

# Blood Pressure Pulse Pressure
bp_pulse_pressure = bp_systolic - bp_diastolic

# Activity Stress Ratio
activity_stress_ratio = physical_activity_level / (stress_level + 1)

# Steps per Age
steps_per_age = daily_steps / age

# BMI BP Product
# BMI encoded: Normal=0, Overweight=1, Obese=2
bmi_bp_product = bmi_encoded * bp_systolic

# Sleep Risk Index (normalized composite)
sleep_risk_index = (
    (10 - quality_of_sleep) * 0.3 +
    stress_level * 0.25 +
    (bmi_encoded + 1) * 0.2 +
    (bp_systolic - 120) / 20 * 0.25
)

# Metabolic Fitness
metabolic_fitness = (
    (8 - abs(sleep_duration - 7)) * 0.35 +
    (quality_of_sleep / 10) * 0.3 +
    (physical_activity_level / 60) * 0.2 +
    (1 - bmi_encoded / 2) * 0.15
)

# Total Sleep Wellness
total_sleep_wellness = (
    sleep_efficiency_score * 0.3 +
    (quality_of_sleep / 10) * 0.3 +
    (1 - stress_level / 10) * 0.2 +
    (daily_steps / 8000) * 0.2
)
```

### 5.2 MI-Selected Features (16)

Based on Mutual Information analysis, these 16 features are most predictive:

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

## 6. Recommendation Engine Rules

### 6.1 Condition-Based Recommendations

#### Insomnia Recommendations
```
IF prediction == "Insomnia":
    - Limit caffeine after 2 PM
    - Maintain consistent sleep schedule
    - Avoid screens 1 hour before bed
    - Consider relaxation techniques
    - Limit daytime naps to 20 minutes
    - Create optimal sleep environment
```

#### Sleep Apnea Recommendations
```
IF prediction == "Sleep Apnea":
    - Consult sleep specialist immediately
    - Avoid alcohol before bed
    - Sleep on your side
    - Maintain healthy weight
    - Consider CPAP evaluation
    - Monitor oxygen levels during sleep
```

#### No Disorder Recommendations
```
IF prediction == "None":
    - Continue healthy habits
    - Maintain sleep schedule
    - Regular exercise routine
    - Balanced diet
    - Regular health check-ups
```

### 6.2 Risk-Based Actions

| Confidence | Risk Level | Action |
|------------|------------|--------|
| ≥ 90% | Very High | Strong prediction, recommend confirmation |
| 70-90% | High | Moderate confidence, lifestyle changes advised |
| 50-70% | Medium | Consider professional consultation |
| < 50% | Low | High uncertainty, medical review recommended |

---

## 7. Deployment Specification

### 7.1 Docker Configuration

#### Backend Container
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/ ./backend/
COPY model_artifacts/ ./model_artifacts/
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

#### Frontend Container
```dockerfile
FROM node:20-alpine
WORKDIR /app
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build
EXPOSE 3000
CMD ["npm", "run", "preview"]
```

### 7.2 Environment Variables

```env
# Backend
MODEL_PATH=/app/model_artifacts
TENSORFLOW_LOG_LEVEL=2
API_HOST=0.0.0.0
API_PORT=8000

# Frontend  
VITE_API_URL=http://localhost:8000
```

---

## 8. Testing Requirements

### 8.1 Unit Tests
- Feature engineering functions
- Input validation
- Recommendation rules

### 8.2 Integration Tests
- API endpoint testing
- End-to-end prediction flow
- Error handling

### 8.3 Model Validation
- Load all 7 ensemble models
- Verify prediction consistency
- Check probability distributions

---

## 9. Acceptance Criteria

| Criterion | Target | Validation Method |
|-----------|--------|------------------|
| Prediction Accuracy | ≥93% | Holdout test set |
| API Response Time | <500ms | Load testing |
| Frontend Load Time | <3s | Performance audit |
| Input Validation | 100% coverage | Test suite |
| Model Loading | <5s startup | Cold start test |

---

## 10. Appendix: Model Hyperparameters

```json
{
  "units_stem": 96,
  "units_res": 64,
  "head_units": 32,
  "drop_stem": 0.25,
  "drop_res": 0.4,
  "drop_head": 0.2,
  "lr": 0.001558786081540042,
  "wd": 2.4546882572819256e-05,
  "label_smoothing": 0.0,
  "batch_size": 32
}
```

---

**Document Prepared By**: SleepWell AI Engineering Team  
**Last Updated**: 2026-03-09  
**Classification**: Internal Use
