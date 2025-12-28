from fastapi import FastAPI, HTTPException
import joblib
import numpy as np
import os
from pydantic import BaseModel
from typing import List
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model.joblib')
try:
    model = joblib.load('app/model.joblib')
except FileNotFoundError:
    print(f"ERROR: Model file not found at {MODEL_PATH}")
    model = None

class_names = np.array(['setosa','versicolor','virginica'])

# 2. Define the input shape
class IrisData(BaseModel):
    features: List[float]

app = FastAPI()

@app.get('/')
def reed_root():
    return {'message':'Iris model API'}

@app.post('/predict')
def predict(input_data: IrisData):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded on server")
    try:
        # 3. Extract features from the Pydantic model
        features = np.array(input_data.features).reshape(1, -1)
        
        # Validate that we have 4 features (Iris standard)
        if features.shape[1] != 4:
            raise ValueError(f"Expected 4 features, got {features.shape[1]}")
            
        prediction = model.predict(features)
        class_name = class_names[prediction][0]
        
        return {'predicted_class': class_name}
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))