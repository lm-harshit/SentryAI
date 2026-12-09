import os
from urllib.parse import urlsplit


APP_ID = "sentryai-v2"
DATABASE_NAME = "sentryai_v2"
MONGO_URI = os.getenv("SENTRYAI_V2_MONGO_URI", "mongodb://127.0.0.1:27017/")
FRONTEND_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "SENTRYAI_V2_FRONTEND_ORIGINS",
        "http://localhost:5174,http://127.0.0.1:5174",
    ).split(",")
    if origin.strip()
]
API_BASE_URL = os.getenv("SENTRYAI_V2_API_URL", "http://127.0.0.1:8001").rstrip("/")


def verify_simulator_target(http):
    target = urlsplit(API_BASE_URL)
    if target.scheme != "http" or target.hostname not in ("localhost", "127.0.0.1"):
        raise RuntimeError("Use a localhost SentryAI V2 API URL.")
    if target.port in (None, 8000) or target.path or target.query or target.fragment:
        raise RuntimeError("Use the V2 API origin, with a port other than 8000.")
    response = http.get(f"{API_BASE_URL}/", timeout=5, allow_redirects=False)
    response.raise_for_status()
    if response.json().get("app_id") != APP_ID:
        raise RuntimeError("The simulator requires a SentryAI V2 backend.")
