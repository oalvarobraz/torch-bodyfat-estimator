import torch
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.model import BodyFatPredictor
from sklearn.preprocessing import StandardScaler
import os

class UserData(BaseModel):
    weight: float
    height: float
    waist: float
    arm: float
    age: float
    gender: int # 0 ou 1

    class Config:
        # Exemplo que aparecerá na documentação automática
        json_schema_extra = {
            "example": {
                "weight": 80.0,
                "height": 180.0,
                "waist": 85.0,
                "arm": 33.0,
                "age": 30.0,
                "gender": 0
            }
        }

app = FastAPI(title="Torch BodyFat Estimator API")

model = None
scaler = None
device = "cuda" if torch.cuda.is_available() else "cpu"

def load_resources():
    global model, scaler
    
    print("--- API Startup: Loading Resources ---")
    
    try:
        csv_path = 'data/processed/final_data.csv'
        if not os.path.exists(csv_path):
             raise FileNotFoundError(f"Dataset não encontrado em {csv_path}. Necessário para o Scaler.")
             
        df = pd.read_csv(csv_path)
        X = df.drop(columns=['DXDTOPF', 'BMXLEG'])
        scaler = StandardScaler()
        scaler.fit(X)
        print("Scaler ajustado com sucesso.")
    except Exception as e:
        print(f"Erro ao carregar Scaler: {e}")
        raise e

    # B. Carregar Modelo
    try:
        model = BodyFatPredictor(input_dim=6).to(device)
        model_path = 'models/bodyfat_best_model.pth'
        
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        print("Modelo PyTorch carregado com sucesso.")
    except Exception as e:
        print(f"Erro ao carregar Modelo: {e}")
        raise e

# Executa o carregamento ao iniciar o código
load_resources()

# --- 3. Endpoints (Rotas) ---

@app.get("/")
def home():
    return {"status": "online", "message": "BodyFat AI is ready. Use /predict to estimate."}

@app.post("/predict")
def predict_bodyfat(data: UserData):
    global model, scaler
    
    if model is None or scaler is None:
        raise HTTPException(status_code=500, detail="Model or Scaler not loaded.")

    try:
        input_data = pd.DataFrame([[
            data.weight,
            data.height,
            data.waist,
            data.arm,
            data.age,
            data.gender
        ]], columns=['BMXWT', 'BMXHT', 'BMXWAIST', 'BMXARMC', 'RIDAGEYR', 'RIAGENDR'])
        
        # 2. Pré-processamento (Scaling)
        input_scaled = scaler.transform(input_data)
        
        # 3. Conversão para Tensor
        tensor_input = torch.tensor(input_scaled, dtype=torch.float32).to(device)
        
        # 4. Inferência
        with torch.no_grad():
            prediction = model(tensor_input)
            body_fat_percentage = prediction.item()
            
        # 5. Retorno
        return {
            "body_fat_percentage": round(body_fat_percentage, 2),
            "health_classification": classify_health(body_fat_percentage, data.gender),
            "input_received": data.dict()
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

def classify_health(bf, gender):
    # Lógica auxiliar simples para dar feedback
    if gender == 0: # Homem
        if bf < 6: return "Essencial/Atleta Elite"
        if bf < 14: return "Atleta"
        if bf < 25: return "Médio/Normal"
        return "Acima da média/Obeso"
    else: # Mulher
        if bf < 14: return "Essencial/Atleta Elite"
        if bf < 21: return "Atleta"
        if bf < 32: return "Médio/Normal"
        return "Acima da média/Obesa"