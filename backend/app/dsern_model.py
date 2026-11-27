"""
DSERN v2 Model Inference Module

This module handles:
1. Loading the 7-member ensemble model weights
2. Building the DSERN-Slim architecture
3. Running inference with probability aggregation
"""

import os
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging

# TensorFlow imports
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.optimizers import AdamW
from tensorflow.keras.losses import CategoricalCrossentropy

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================================
# MODEL ARCHITECTURE - DSERN-Slim
# ============================================================================

def se_block(x, ratio: int = 8):
    """Squeeze-and-Excitation block."""
    units = x.shape[-1]
    
    se = layers.Dense(
        max(units // ratio, 4),
        activation='relu',
        use_bias=False,
        kernel_regularizer=regularizers.l2(1e-3)
    )(x)
    
    se = layers.Dense(
        units,
        activation='sigmoid',
        use_bias=False,
        kernel_regularizer=regularizers.l2(1e-3)
    )(se)
    
    return layers.Multiply()([x, se])


def residual_se_block(
    x,
    units: int,
    dropout: float = 0.3,
    ratio: int = 8
):
    """Residual SE block with GELU activation."""
    shortcut = x
    
    if int(shortcut.shape[-1]) != units:
        shortcut = layers.Dense(units, use_bias=False)(shortcut)
        shortcut = layers.BatchNormalization(momentum=0.9)(shortcut)
    
    # First dense block
    h = layers.Dense(units, kernel_regularizer=regularizers.l2(1e-3))(x)
    h = layers.BatchNormalization(momentum=0.9)(h)
    h = layers.Activation('gelu')(h)
    h = layers.Dropout(dropout)(h)
    
    # Second dense block with SE
    h = layers.Dense(units, kernel_regularizer=regularizers.l2(1e-3))(h)
    h = layers.BatchNormalization(momentum=0.9)(h)
    h = se_block(h, ratio=ratio)
    
    # Residual connection
    out = layers.Add()([h, shortcut])
    out = layers.Activation('gelu')(out)
    
    return out


def build_dsern_slim(
    input_dim: int = 16,
    num_classes: int = 3,
    units: Tuple[int, int] = (96, 64),
    head_units: int = 32,
    dropouts: Tuple[float, float, float] = (0.25, 0.4, 0.2),
    lr: float = 0.001558786081540042,
    weight_decay: float = 2.4546882572819256e-05,
    label_smoothing: float = 0.0
) -> keras.Model:
    """
    Build DSERN-Slim model architecture.
    
    Architecture:
        Input(16) → Dense(96) → BatchNorm → GELU → Dropout(0.25)
                   → ResSE(64, dropout=0.4)
                   → Dense(32) → BatchNorm → GELU → Dropout(0.2)
                   → Dense(3, softmax)
    """
    L2 = 5e-4
    
    inp = layers.Input(shape=(input_dim,), name='input')
    
    # Stem
    x = layers.Dense(
        units[0],
        kernel_regularizer=regularizers.l2(L2),
        name='stem'
    )(inp)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.Activation('gelu')(x)
    x = layers.Dropout(dropouts[0])(x)
    
    # Residual SE Block
    x = residual_se_block(x, units=units[1], dropout=dropouts[1], ratio=4)
    
    # Head
    x = layers.Dense(
        head_units,
        kernel_regularizer=regularizers.l2(L2),
        name='head'
    )(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.Activation('gelu')(x)
    x = layers.Dropout(dropouts[2])(x)
    
    # Output
    out = layers.Dense(num_classes, activation='softmax', name='output')(x)
    
    model = keras.Model(inputs=inp, outputs=out, name='DSERN_slim')
    
    # Compile with AdamW
    optimizer = AdamW(learning_rate=lr, weight_decay=weight_decay)
    
    model.compile(
        optimizer=optimizer,
        loss=CategoricalCrossentropy(label_smoothing=label_smoothing),
        metrics=['accuracy']
    )
    
    return model


# ============================================================================
# ENSEMBLE PREDICTION
# ============================================================================

class DSERNEnsemble:
    """7-member ensemble for sleep disorder prediction."""
    
    # Class names
    CLASS_NAMES: List[str] = ["Insomnia", "None", "Sleep Apnea"]
    
    # Ensemble seeds
    SEEDS: List[int] = [42, 43, 44, 45, 46, 47, 48]
    
    # Model hyperparameters (from Optuna)
    HYPERPARAMS = {
        'units_stem': 96,
        'units_res': 64,
        'head_units': 32,
        'drop_stem': 0.25,
        'drop_res': 0.4,
        'drop_head': 0.2,
        'lr': 0.001558786081540042,
        'wd': 2.4546882572819256e-05,
        'label_smoothing': 0.0
    }
    
    def __init__(self, model_dir: Optional[Path] = None):
        """
        Initialize ensemble by loading all 7 model weights.
        
        Args:
            model_dir: Path to directory containing model weights
        """
        self.model_dir = model_dir or Path(__file__).parent / "model_artifacts"
        self.models: List[keras.Model] = []
        self._load_models()
        
    def _load_models(self) -> None:
        """Load all 7 ensemble member models."""
        logger.info(f"Loading DSERN ensemble from {self.model_dir}")
        
        # Build and load each model
        for seed in self.SEEDS:
            model_path = self.model_dir / f"best_seed_{seed:03d}.weights.h5"
            
            # Build model
            model = build_dsern_slim(
                input_dim=16,
                num_classes=3,
                units=(self.HYPERPARAMS['units_stem'], self.HYPERPARAMS['units_res']),
                head_units=self.HYPERPARAMS['head_units'],
                dropouts=(
                    self.HYPERPARAMS['drop_stem'],
                    self.HYPERPARAMS['drop_res'],
                    self.HYPERPARAMS['drop_head']
                ),
                lr=self.HYPERPARAMS['lr'],
                weight_decay=self.HYPERPARAMS['wd'],
                label_smoothing=self.HYPERPARAMS['label_smoothing']
            )
            
            # Load weights if available
            if model_path.exists():
                try:
                    model.load_weights(str(model_path))
                    logger.info(f"Loaded weights from {model_path.name}")
                except Exception as e:
                    logger.warning(f"Could not load {model_path.name}: {e}")
                    # Create random weights for demo if not available
                    logger.info("Using randomly initialized weights for demonstration")
            else:
                logger.warning(f"Model file not found: {model_path.name}")
                logger.info("Using randomly initialized weights for demonstration")
            
            self.models.append(model)
        
        logger.info(f"Loaded {len(self.models)} ensemble members")
    
    def predict(self, features: np.ndarray) -> Tuple[str, Dict[str, float], float]:
        """
        Run ensemble prediction.
        
        Args:
            features: 16-dimensional feature vector (batch size = 1)
            
        Returns:
            Tuple of (prediction, probabilities dict, confidence)
        """
        # Ensure correct shape
        if features.ndim == 1:
            features = features.reshape(1, -1)
        
        # Run inference on all models
        all_probs = []
        
        for model in self.models:
            probs = model.predict(features, verbose=0)
            all_probs.append(probs[0])
        
        # Average probabilities
        avg_probs = np.mean(all_probs, axis=0)
        
        # Normalize to sum to 1
        avg_probs = avg_probs / avg_probs.sum()
        
        # Get prediction
        pred_idx = np.argmax(avg_probs)
        prediction = self.CLASS_NAMES[pred_idx]
        
        # Build probability dict
        probabilities = {
            cls: float(prob) for cls, prob in zip(self.CLASS_NAMES, avg_probs)
        }
        
        # Confidence is the probability of the predicted class
        confidence = float(avg_probs[pred_idx] * 100)
        
        return prediction, probabilities, confidence
    
    def predict_batch(self, features: np.ndarray) -> List[Dict]:
        """
        Run batch ensemble prediction.
        
        Args:
            features: N x 16 feature matrix
            
        Returns:
            List of prediction dicts
        """
        results = []
        
        # Run inference on all models
        all_probs = []
        
        for model in self.models:
            probs = model.predict(features, verbose=0)
            all_probs.append(probs)
        
        # Average probabilities across all models
        avg_probs = np.mean(all_probs, axis=0)
        
        # Normalize
        avg_probs = avg_probs / avg_probs.sum(axis=1, keepdims=True)
        
        # Build results
        for i in range(len(features)):
            probs = avg_probs[i]
            pred_idx = np.argmax(probs)
            
            results.append({
                'prediction': self.CLASS_NAMES[pred_idx],
                'probabilities': {
                    cls: float(p) for cls, p in zip(self.CLASS_NAMES, probs)
                },
                'confidence': float(probs[pred_idx] * 100)
            })
        
        return results
    
    def warmup(self) -> None:
        """Run warmup predictions to initialize model."""
        logger.info("Running warmup predictions...")
        dummy_input = np.random.randn(1, 16).astype(np.float32)
        
        for model in self.models:
            _ = model.predict(dummy_input, verbose=0)
        
        logger.info("Warmup complete")


# ============================================================================
# RECOMMENDATION ENGINE
# ============================================================================

def generate_recommendations(
    prediction: str,
    confidence: float,
    input_data: Dict
) -> List[str]:
    """
    Generate clinical recommendations based on prediction.
    
    Args:
        prediction: Predicted class
        confidence: Prediction confidence
        input_data: Raw input data
        
    Returns:
        List of recommendation strings
    """
    recommendations = []
    
    # Base recommendations based on prediction
    if prediction == "Insomnia":
        recommendations.extend([
            "Maintain a consistent sleep schedule - go to bed and wake up at the same time daily",
            "Limit caffeine intake after 2 PM to improve sleep quality",
            "Avoid screens (phones, tablets, computers) at least 1 hour before bed",
            "Create a relaxing bedtime routine to signal your body it's time to sleep",
            "Keep your bedroom cool, dark, and quiet for optimal sleep",
            "Limit daytime naps to 20 minutes or avoid them entirely",
            "Consider relaxation techniques like deep breathing or meditation before bed",
            "If symptoms persist for more than 2 weeks, consult a sleep specialist"
        ])
    
    elif prediction == "Sleep Apnea":
        recommendations.extend([
            "⚠️ Please consult a sleep specialist as soon as possible",
            "Avoid alcohol and sedatives before bed as they can worsen breathing pauses",
            "Sleep on your side rather than your back to keep airways open",
            "Maintain a healthy weight through diet and regular exercise",
            "Consider a home sleep apnea test for proper diagnosis",
            "Elevate the head of your bed to reduce breathing disruptions",
            "Monitor oxygen levels during sleep if recommended by your doctor",
            "Discuss CPAP or oral appliance options with a healthcare provider"
        ])
    
    else:  # None - No sleep disorder
        recommendations.extend([
            "Great job! Continue maintaining your healthy sleep habits",
            "Keep your consistent sleep schedule even on weekends",
            "Continue regular physical activity for better sleep quality",
            "Maintain a balanced diet and stay hydrated throughout the day",
            "Practice stress management techniques like meditation or yoga",
            "Prioritize 7-9 hours of sleep each night for optimal health",
            "Schedule regular health check-ups to monitor your overall wellbeing"
        ])
    
    # Add confidence-based recommendations
    if confidence < 60:
        recommendations.append(
            "⚠️ Low confidence prediction - please consult a healthcare provider "
            "for professional assessment"
        )
    elif confidence < 80:
        recommendations.append(
            "Consider lifestyle modifications and monitor symptoms over the next few weeks"
        )
    
    return recommendations


def get_risk_level(confidence: float, prediction: str = "") -> str:
    """
    Determine risk level based on the predicted disorder and confidence.
    
    - If predicted class is "None" (healthy), risk is Low regardless of confidence.
    - If predicted class is a disorder (Insomnia/Sleep Apnea), higher confidence
      means higher risk since the model is more certain about the disorder.
    """
    if prediction == "None":
        return "Low"
    
    # For disorder predictions, higher confidence = higher risk
    if confidence >= 90:
        return "Very High"
    elif confidence >= 70:
        return "High"
    elif confidence >= 50:
        return "Medium"
    else:
        return "Low"


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def get_model_info() -> Dict:
    """Get model information."""
    return {
        "model_name": "DSERN-Slim",
        "model_version": "v2_20260303",
        "ensemble_size": len(DSERNEnsemble.SEEDS),
        "ensemble_seeds": DSERNEnsemble.SEEDS,
        "hyperparameters": DSERNEnsemble.HYPERPARAMS,
        "input_dim": 16,
        "num_classes": 3,
        "class_names": DSERNEnsemble.CLASS_NAMES,
        "training_accuracy": 0.9381,
        "training_precision": 0.9390,
        "training_recall": 0.9381,
        "training_f1": 0.9384,
        "training_roc_auc": 0.9628,
        "description": "Deep Sleep Disorder Epsilon Residual Network with SE blocks"
    }
