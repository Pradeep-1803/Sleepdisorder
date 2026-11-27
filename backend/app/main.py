"""
SleepWell AI Buddy - Backend API

FastAPI application for sleep disorder prediction using DSERN v2 model.

Endpoints:
- GET /api/v1/health - Health check
- GET /api/v1/model/info - Model information
- POST /api/v1/predict - Make prediction
- POST /api/v1/predict/batch - Batch predictions
"""

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

# Import our modules
from preprocessor import (
    SleepAssessmentInput,
    preprocess_input,
    get_input_features_dict,
    get_selected_features_dict,
    CLASS_NAMES
)
from dsern_model import (
    DSERNEnsemble,
    generate_recommendations,
    get_risk_level,
    get_model_info
)


# ============================================================================
# APP LIFECYCLE
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan - startup and shutdown."""
    # Startup
    logger.info("Starting SleepWell AI Buddy API...")
    
    # Initialize ensemble model
    model_dir = Path(os.environ.get('MODEL_PATH', Path(__file__).parent / "model_artifacts"))
    app.state.ensemble = DSERNEnsemble(model_dir)
    
    # Warmup
    try:
        app.state.ensemble.warmup()
    except Exception as e:
        logger.warning(f"Warmup failed: {e}")
    
    logger.info("API ready for predictions")
    
    yield
    
    # Shutdown
    logger.info("Shutting down SleepWell AI Buddy API...")


# ============================================================================
# FASTAPI APP
# ============================================================================

app = FastAPI(
    title="SleepWell AI Buddy API",
    description="Sleep Disorder Prediction using DSERN v2 Model",
    version="1.0.0",
    lifespan=lifespan
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# Pydantic Schemas
# ============================================================================

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    """Request schema for sleep disorder prediction."""
    gender: str = Field(..., description="Gender: Male or Female")
    age: int = Field(..., ge=18, le=80, description="Age in years")
    occupation: str = Field(..., description="Occupation")
    sleep_duration: float = Field(..., ge=1.0, le=12.0, description="Sleep duration in hours")
    quality_of_sleep: int = Field(..., ge=1, le=10, description="Sleep quality rating")
    physical_activity_level: int = Field(..., ge=0, le=180, description="Daily activity in minutes")
    stress_level: int = Field(..., ge=1, le=10, description="Stress level rating")
    bmi_category: str = Field(..., description="BMI category: Normal, Overweight, or Obese")
    heart_rate: int = Field(..., ge=40, le=140, description="Resting heart rate in bpm")
    daily_steps: int = Field(..., ge=0, le=30000, description="Daily step count")
    blood_pressure: str = Field(..., description="Blood pressure as 'systolic/diastolic'")


class PredictionResponse(BaseModel):
    """Response schema for sleep disorder prediction."""
    prediction: str = Field(..., description="Predicted sleep disorder class")
    probabilities: Dict[str, float] = Field(..., description="Class probabilities")
    confidence: float = Field(..., description="Prediction confidence percentage")
    risk_level: str = Field(..., description="Risk level based on confidence")
    recommendations: List[str] = Field(..., description="Clinical recommendations")
    model_version: str = Field(..., description="Model version identifier")
    input_features: Dict = Field(..., description="Raw input features")
    processed_features: Dict = Field(..., description="Selected model features")


class BatchPredictionRequest(BaseModel):
    """Request schema for batch predictions."""
    records: List[PredictionRequest] = Field(..., description="List of prediction requests")


class BatchPredictionResponse(BaseModel):
    """Response schema for batch predictions."""
    predictions: List[PredictionResponse] = Field(..., description="List of predictions")
    summary: Dict[str, int] = Field(..., description="Prediction summary")


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    ensemble_size: int


class ModelInfoResponse(BaseModel):
    """Model information response."""
    model_name: str
    model_version: str
    ensemble_size: int
    ensemble_seeds: List[int]
    input_dim: int
    num_classes: int
    class_names: List[str]
    training_accuracy: float
    training_precision: float
    training_recall: float
    training_f1: float
    training_roc_auc: float
    description: str


# ============================================================================
# ROUTES
# ============================================================================

@app.get("/", tags=["Root"])
async def root():
    """Root endpoint - welcome message."""
    return {
        "message": "Welcome to SleepWell AI Buddy API",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": {
            "health": "/api/v1/health",
            "model_info": "/api/v1/model/info",
            "predict": "/api/v1/predict",
            "predict_batch": "/api/v1/predict/batch"
        }
    }


@app.get(
    "/api/v1/health",
    response_model=HealthResponse,
    tags=["Health"]
)
async def health_check():
    """Health check endpoint."""
    ensemble_loaded = hasattr(app.state, 'ensemble') and app.state.ensemble is not None
    
    return HealthResponse(
        status="healthy" if ensemble_loaded else "degraded",
        model_loaded=ensemble_loaded,
        ensemble_size=len(app.state.ensemble.SEEDS) if ensemble_loaded else 0
    )


@app.get(
    "/api/v1/model/info",
    response_model=ModelInfoResponse,
    tags=["Model"]
)
async def model_info():
    """Get model information."""
    return get_model_info()


@app.post(
    "/api/v1/predict",
    response_model=PredictionResponse,
    tags=["Prediction"],
    summary="Predict sleep disorder",
    description="Make a single sleep disorder prediction based on user inputs"
)
async def predict_sleep_disorder(request: PredictionRequest):
    """
    Predict sleep disorder based on sleep assessment inputs.
    
    The model uses 16 MI-selected features to predict one of three classes:
    - Insomnia
    - None (no sleep disorder)
    - Sleep Apnea
    """
    try:
        # Validate and preprocess input
        print("DEBUG: Creating SleepAssessmentInput...")
        validated_input = SleepAssessmentInput(
            gender=request.gender,
            age=request.age,
            occupation=request.occupation,
            sleep_duration=request.sleep_duration,
            quality_of_sleep=request.quality_of_sleep,
            physical_activity_level=request.physical_activity_level,
            stress_level=request.stress_level,
            bmi_category=request.bmi_category,
            heart_rate=request.heart_rate,
            daily_steps=request.daily_steps,
            blood_pressure=request.blood_pressure
        )
        print(f"DEBUG: Input validated: {validated_input}")
        
        # Preprocess (feature engineering + scaling + selection)
        print("DEBUG: Calling preprocess_input...")
        features = preprocess_input(validated_input)
        print(f"DEBUG: Preprocessed features shape: {features.shape}")
        print(f"DEBUG: Preprocessed features: {features}")
        
        # Get prediction from ensemble
        print("DEBUG: Calling ensemble.predict...")
        prediction, probabilities, confidence = app.state.ensemble.predict(features)
        print(f"DEBUG: Prediction: {prediction}")
        
        # Get risk level
        risk_level = get_risk_level(confidence, prediction)
        
        # Generate recommendations
        recommendations = generate_recommendations(
            prediction=prediction,
            confidence=confidence,
            input_data=request.model_dump()
        )
        
        # Get feature dictionaries for display
        input_features = get_input_features_dict(validated_input)
        processed_features = get_selected_features_dict(features)
        
        return PredictionResponse(
            prediction=prediction,
            probabilities=probabilities,
            confidence=confidence,
            risk_level=risk_level,
            recommendations=recommendations,
            model_version="DSERN_v2_20260303",
            input_features=input_features,
            processed_features=processed_features
        )
        
    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post(
    "/api/v1/predict/batch",
    response_model=BatchPredictionResponse,
    tags=["Prediction"],
    summary="Batch predictions",
    description="Make multiple sleep disorder predictions in a single request"
)
async def batch_predict_sleep_disorder(request: BatchPredictionRequest):
    """Make multiple predictions in a single request."""
    try:
        predictions = []
        summary = {"total": len(request.records), "insomnia": 0, "none": 0, "sleep_apnea": 0}
        
        for record in request.records:
            # Validate and preprocess
            validated_input = SleepAssessmentInput(
                gender=record.gender,
                age=record.age,
                occupation=record.occupation,
                sleep_duration=record.sleep_duration,
                quality_of_sleep=record.quality_of_sleep,
                physical_activity_level=record.physical_activity_level,
                stress_level=record.stress_level,
                bmi_category=record.bmi_category,
                heart_rate=record.heart_rate,
                daily_steps=record.daily_steps,
                blood_pressure=record.blood_pressure
            )
            
            # Preprocess and predict
            features = preprocess_input(validated_input)
            prediction, probabilities, confidence = app.state.ensemble.predict(features)
            
            # Generate recommendations
            risk_level = get_risk_level(confidence, prediction)
            recommendations = generate_recommendations(
                prediction=prediction,
                confidence=confidence,
                input_data=record.model_dump()
            )
            
            # Build response
            pred_response = PredictionResponse(
                prediction=prediction,
                probabilities=probabilities,
                confidence=confidence,
                risk_level=risk_level,
                recommendations=recommendations,
                model_version="DSERN_v2_20260303",
                input_features=get_input_features_dict(validated_input),
                processed_features=get_selected_features_dict(features)
            )
            predictions.append(pred_response)
            
            # Update summary
            summary[prediction.lower().replace(" ", "_")] += 1
        
        return BatchPredictionResponse(
            predictions=predictions,
            summary=summary
        )
        
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {str(e)}"
        )


# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error"}
    )


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "main:app",
        host=os.environ.get("API_HOST", "0.0.0.0"),
        port=int(os.environ.get("API_PORT", "8000")),
        reload=True
    )
