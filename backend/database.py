from pymongo import MongoClient
from backend.config import DATABASE_NAME, MONGO_URI

client = MongoClient(
    MONGO_URI,
    serverSelectionTimeoutMS=5000
)

db = client[DATABASE_NAME]

predictions_collection = db["predictions"]

client.admin.command("ping")
predictions_collection.create_index(
    [("simulation_session", 1), ("serial_number", 1), ("telemetry_date", -1)]
)
predictions_collection.create_index("created_at")

print(f"Connected to MongoDB database {db.name}.")
