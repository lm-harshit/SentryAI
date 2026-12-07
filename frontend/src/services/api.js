
import axios from 'axios';

const API = axios.create({
  baseURL: 'http://127.0.0.1:8000',
  headers: {
    'Content-Type': 'application/json',
  },
});

export const checkBackend = () => API.get('/');

export const predictDrive = (telemetry) =>
  API.post('/predict', telemetry);

export const getPredictions = (limit = 10) =>
  API.get('/predictions', {
    params: { limit },
  });

export default API;

