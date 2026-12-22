import joblib
from fastapi import FastAPI
from src.service import Service
from threading import Lock
app=FastAPI()
service=Service(joblib.load('artifacts/model.joblib'))
lock=Lock()
@app.post('/predict')
def predict(row:dict):
    with lock: return service.handle(row)
