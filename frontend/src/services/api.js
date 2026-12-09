
import axios from 'axios';

const API = axios.create({
  baseURL: import.meta.env.VITE_SENTRYAI_V2_API_URL || 'http://127.0.0.1:8001',
  headers: {
    'Content-Type': 'application/json',
  },
});

export const checkBackend = () => API.get('/');

export const predictDrive = async (telemetry) => {
  const { data } = await checkBackend();
  if (data.app_id !== 'sentryai-v2') {
    throw new Error('Telemetry can only be submitted to a SentryAI V2 backend.');
  }
  return API.post('/predict', telemetry);
};

export const getPredictions = (limit = 10) =>
  API.get('/predictions', {
    params: { limit },
  });

export const getDriveHistory = (prediction, signal) =>
  API.get('/drive-history', {
    params: {
      simulation_session: prediction.simulation_session,
      serial_number: prediction.serial_number,
      through: prediction.telemetry_date,
    },
    signal,
  });

export default API;

