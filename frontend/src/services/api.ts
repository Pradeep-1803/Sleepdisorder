import axios from 'axios';
import { PredictionRequest, PredictionResponse, HealthResponse, ModelInfo } from '../types/api';

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';

const api = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
});

export const predictSleepDisorder = async (data: PredictionRequest): Promise<PredictionResponse> => {
  const response = await api.post<PredictionResponse>('/api/v1/predict', data);
  return response.data;
};

export const checkHealth = async (): Promise<HealthResponse> => {
  const response = await api.get<HealthResponse>('/api/v1/health');
  return response.data;
};

export const getModelInfo = async (): Promise<ModelInfo> => {
  const response = await api.get<ModelInfo>('/api/v1/model/info');
  return response.data;
};

export default api;
