

from fastapi import FastAPI
from app.schemas import PatientInput
from app.model import predict


app = FastAPI()

@app.get("/")
def home():
    return {"message":"Stroke Classification API is Running"}


@app.post("/predict")
def predict_patient(patient: PatientInput):
    return predict(patient.model_dump())