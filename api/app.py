from fastapi import FastAPI
from api.routes import router
import logging

app = FastAPI(title="PLC Predictive Maintenance API")
app.include_router(router)

@app.get("/health")
def health():
    return {"status": "ok"}