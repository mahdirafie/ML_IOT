from pymongo import MongoClient, ASCENDING, DESCENDING
from config.settings import settings

client = MongoClient(settings.MONGO_URI)
db = client[settings.MONGO_DB]

plc_collection = db["plcs"]
plc_data_collection = db["plcsdata"]
plc_status_collection = db["plcstatus"]

# New collections for ML outputs
ml_predictions = db["ml_predictions"]
ml_anomalies = db["ml_anomalies"]
ml_alerts = db["ml_alerts"]
ml_recommendations = db["ml_recommendations"]