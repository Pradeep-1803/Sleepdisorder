export interface PredictionRequest {
  gender: string;
  age: number;
  occupation: string;
  sleep_duration: number;
  quality_of_sleep: number;
  physical_activity_level: number;
  stress_level: number;
  bmi_category: string;
  heart_rate: number;
  daily_steps: number;
  blood_pressure: string;
}

export interface PredictionResponse {
  prediction: string;
  probabilities: {
    Insomnia: number;
    None: number;
    'Sleep Apnea': number;
  };
  confidence: number;
  risk_level: string;
  recommendations: string[];
  model_version: string;
  input_features: Record<string, unknown>;
  processed_features: Record<string, unknown>;
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  ensemble_size: number;
}

export interface ModelInfo {
  model_name: string;
  model_version: string;
  ensemble_size: number;
  ensemble_seeds: number[];
  input_dim: number;
  num_classes: number;
  class_names: string[];
  training_accuracy: number;
  training_precision: number;
  training_recall: number;
  training_f1: number;
  training_roc_auc: number;
  description: string;
}
