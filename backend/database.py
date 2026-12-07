from pymongo import MongoClient

client = MongoClient(
    "mongodb://127.0.0.1:27017/",
    serverSelectionTimeoutMS=5000
)

db = client["sentryai"]

predictions_collection = db["predictions"]

client.admin.command("ping")

print("Connected to MongoDB successfully!")