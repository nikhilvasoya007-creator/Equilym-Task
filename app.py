from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from predict import predict

app = FastAPI(title='Educational Breast Cancer Classifier')

class PredictionInput(BaseModel):
    features: list

@app.post('/predict')
def predict_endpoint(data: PredictionInput):
    try:
        return predict(data.features)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
