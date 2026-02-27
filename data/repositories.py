from datetime import datetime, timedelta
from typing import List, Optional
from bson import ObjectId
from bson.errors import InvalidId
from data.database import plc_collection, plc_data_collection

def get_all_active_plcs() -> List[dict]:
    return list(plc_collection.find({"isActive": True}))

def _to_object_id(plc_id: str) -> ObjectId:
    try:
        return ObjectId(plc_id)
    except (InvalidId, TypeError):
        raise ValueError("Invalid plc_id format")

def get_plc_data(plc_id: str, start_time: datetime, end_time: datetime) -> List[dict]:
    query = {
        "plc": _to_object_id(plc_id),
        "timestamp": {"$gte": start_time, "$lte": end_time}
    }
    cursor = plc_data_collection.find(query).sort("timestamp", 1)
    return list(cursor)

def get_latest_data(plc_id: str, limit: int = 1) -> Optional[dict]:
    cursor = plc_data_collection.find({"plc": _to_object_id(plc_id)}).sort("timestamp", -1).limit(limit)
    docs = list(cursor)
    return docs[0] if docs else None