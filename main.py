import uvicorn
from api.app import app
from scheduler.jobs import start_scheduler
import logging
from utils.logger import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

if __name__ == "__main__":
    # Start background scheduler
    start_scheduler()
    # Run FastAPI
    uvicorn.run(app, host="0.0.0.0", port=8000)