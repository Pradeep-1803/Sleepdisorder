# Engineering Partners & Dependencies

## SleepWell AI Buddy - Technical Ecosystem

### Document Version: 1.0
### Date: 2026-03-09

---

## 1. Technology Stack

### 1.1 Backend Technologies

| Technology | Version | Purpose | License |
|------------|---------|---------|---------|
| Python | 3.11+ | Runtime | PSF |
| FastAPI | 0.109+ | Web Framework | MIT |
| TensorFlow | 2.15+ | ML Framework | Apache 2.0 |
| NumPy | 1.26+ | Numerical Computing | BSD |
| Scikit-learn | 1.4+ | Preprocessing | BSD |
| Pydantic | 2.5+ | Data Validation | MIT |
| Uvicorn | 0.27+ | ASGI Server | BSD |

### 1.2 Frontend Technologies

| Technology | Version | Purpose | License |
|------------|---------|---------|---------|
| React | 18.2+ | UI Framework | MIT |
| TypeScript | 5.0+ | Type Safety | Apache 2.0 |
| Vite | 5.0+ | Build Tool | MIT |
| Tailwind CSS | 3.4+ | Styling | MIT |
| Axios | 1.6+ | HTTP Client | MIT |
| Recharts | 2.10+ | Charts | MIT |

### 1.3 DevOps & Infrastructure

| Technology | Purpose | Deployment |
|------------|---------|------------|
| Docker | Containerization | Local/Cloud |
| Docker Compose | Orchestration | Local Development |
| Nginx | Reverse Proxy | Production |

---

## 2. Partner Integrations

### 2.1 Machine Learning Partners

#### TensorFlow Community
- **Role**: Core ML framework
- **Contribution**: Neural network training and inference
- **Website**: tensorflow.org

#### Scikit-learn
- **Role**: Preprocessing and feature selection
- **Contribution**: StandardScaler, LabelEncoder, SelectKBest
- **Website**: scikit-learn.org

### 2.2 Cloud Infrastructure Partners

#### Google Cloud Platform (Optional)
- **Services**: Cloud Run, AI Platform
- **Use Case**: Production deployment

#### Render (Optional)
- **Services**: Web services hosting
- **Use Case**: Free tier deployment

---

## 3. Data Pipeline Dependencies

### 3.1 Training Pipeline (Not Required for Production)

The DSERN v2 model was trained using:
- Jupyter notebooks (Google Colab)
- Optuna for hyperparameter optimization
- SMOTE for class balancing
- RepeatedStratifiedKFold for cross-validation

### 3.2 Inference Pipeline

```
Raw User Input
     │
     ▼ [Pydantic Validation]
Validated Request
     │
     ▼ [FastAPI Route]
Preprocessing Service
     │
     ▼ [Feature Engineering]
Scaled Features
     │
     ▼ [TensorFlow]
Ensemble Prediction
     │
     ▼ [Post-processing]
API Response
```

---

## 4. Third-Party Libraries

### 4.1 Backend Dependencies

```txt
# requirements.txt
fastapi==0.109.0
uvicorn[standard]==0.27.0
tensorflow==2.15.0
numpy==1.26.3
scikit-learn==1.4.0
pydantic==2.5.3
pydantic-settings==2.1.0
python-multipart==0.0.6
joblib==1.3.2
```

### 4.2 Frontend Dependencies

```json
// package.json
{
  "dependencies": {
    "react": "^18.2.0",
    "react-dom": "^18.2.0",
    "axios": "^1.6.5",
    "recharts": "^2.10.4",
    "lucide-react": "^0.309.0"
  },
  "devDependencies": {
    "@types/react": "^18.2.47",
    "@types/react-dom": "^18.2.18",
    "@vitejs/plugin-react": "^4.2.1",
    "autoprefixer": "^10.4.16",
    "postcss": "^8.4.33",
    "tailwindcss": "^3.4.1",
    "typescript": "^5.3.3",
    "vite": "^5.0.11"
  }
}
```

---

## 5. Asset Dependencies

### 5.1 Model Artifacts

| File | Location | Description |
|------|----------|-------------|
| best_seed_042.weights.h5 | model_artifacts/ | Ensemble member 1 |
| best_seed_043.weights.h5 | model_artifacts/ | Ensemble member 2 |
| best_seed_044.weights.h5 | model_artifacts/ | Ensemble member 3 |
| best_seed_045.weights.h5 | model_artifacts/ | Ensemble member 4 |
| best_seed_046.weights.h5 | model_artifacts/ | Ensemble member 5 |
| best_seed_047.weights.h5 | model_artifacts/ | Ensemble member 6 |
| best_seed_048.weights.h5 | model_artifacts/ | Ensemble member 7 |
| metadata.json | model_artifacts/ | Feature names, scaler params |
| optuna_best.json | model_artifacts/ | Model hyperparameters |

### 5.2 Static Assets

| Asset | Type | Purpose |
|-------|------|---------|
| logo.svg | SVG | Application logo |
| favicon.ico | ICO | Browser favicon |
| og-image.png | PNG | Social sharing image |

---

## 6. API Contracts

### 6.1 Internal Services

```yaml
# OpenAPI 3.0 Specification
paths:
  /api/v1/predict:
    post:
      summary: Predict sleep disorder
      requestBody:
        required: true
        content:
          application/json:
            schema:
              $ref: '#/components/schemas/PredictionRequest'
      responses:
        '200':
          description: Prediction result
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/PredictionResponse'
```

### 6.2 Schema Definitions

```typescript
// Frontend Types (mirrors backend)
interface PredictionRequest {
  gender: 'Male' | 'Female';
  age: number;
  occupation: string;
  sleep_duration: number;
  quality_of_sleep: number;
  physical_activity_level: number;
  stress_level: number;
  bmi_category: 'Normal' | 'Overweight' | 'Obese';
  heart_rate: number;
  daily_steps: number;
  blood_pressure: string; // "systolic/diastolic"
}

interface PredictionResponse {
  prediction: 'Insomnia' | 'None' | 'Sleep Apnea';
  probabilities: {
    Insomnia: number;
    None: number;
    'Sleep Apnea': number;
  };
  confidence: number;
  recommendations: string[];
  model_version: string;
}
```

---

## 7. Development Partners

### 7.1 Code Quality Tools

| Tool | Purpose | Configuration |
|------|---------|----------------|
| ESLint | JS/TS linting | .eslintrc.json |
| Prettier | Code formatting | .prettierrc |
| Black | Python formatting | pyproject.toml |
| mypy | Type checking | mypy.ini |

### 7.2 Testing Partners

| Tool | Purpose | Coverage Target |
|------|---------|-----------------|
| Jest | Unit testing | 80% |
| Pytest | Backend tests | 80% |
| Playwright | E2E testing | Critical paths |

---

## 8. External Resources

### 8.1 Documentation References

- [FastAPI Documentation](https://fastapi.tiangolo.com)
- [TensorFlow Keras Guide](https://keras.io/guides/)
- [React Documentation](https://react.dev)
- [Tailwind CSS](https://tailwindcss.com/docs)

### 8.2 Research References

- **DSERN Paper**: Deep Sleep Disorder Epsilon Residual Network
- **SHLS Dataset**: Sleep Health and Lifestyle Dataset
- **Baseline Study**: Alshammari (2024) - ANN+GA Classification

---

## 9. Version Compatibility Matrix

| Component | Python | Node | TensorFlow |
|-----------|--------|------|------------|
| Backend | 3.11+ | N/A | 2.15+ |
| Frontend | N/A | 20+ | N/A |
| Development | 3.11 | 20 | 2.15 |

---

## 10. Support & Maintenance

### 10.1 Issue Tracking
- GitHub Issues for bug reports
- Internal ticketing for enhancements

### 10.2 Dependencies Schedule Update
- Monthly security updates
- Quarterly major version reviews

---

**Document Maintainer**: SleepWell Engineering Team  
**Next Review Date**: 2026-06-09
