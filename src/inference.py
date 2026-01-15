import torch
import pandas as pd
import numpy as np
from src.model import BodyFatPredictor
from sklearn.preprocessing import StandardScaler

def load_scaler():
    df = pd.read_csv('data/processed/final_data.csv')
    X = df.drop(columns=['DXDTOPF'])
    
    scaler = StandardScaler()
    scaler.fit(X)
    return scaler

def predict_user_data(model, scaler, device):
    print("\n--- CALCULADORA DE GORDURA CORPORAL (IA) ---")
    print("Por favor, insira as medidas solicitadas:")
    
    try:    
        weight = float(input("Peso (kg): "))
        height = float(input("Altura (cm): "))
        waist = float(input("Circunferência da Cintura (cm): "))
        arm = float(input("Circunferência do Braço (cm): "))
        leg = float(input("Comprimento da Perna (cm) [Do quadril ao joelho aprox.]: "))
        age = float(input("Idade (anos): "))
        
        print("Gênero: 0 para Masculino, 1 para Feminino")
        gender = float(input("Gênero (0 ou 1): "))

        columns = ['BMXWT', 'BMXHT', 'BMXWAIST', 'BMXARMC', 'BMXLEG', 'RIDAGEYR', 'RIAGENDR']
        
        user_input_df = pd.DataFrame([[weight, height, waist, arm, leg, age, gender]], 
                                     columns=columns)
        
        # 1. Escalar os dados
        user_input_scaled = scaler.transform(user_input_df)
        
        # 2. Converter para Tensor
        tensor_input = torch.tensor(user_input_scaled, dtype=torch.float32).to(device)
        
        # 3. Predição
        model.eval()
        with torch.no_grad():
            prediction = model(tensor_input)
            body_fat = prediction.item()
            
        print(f"\nResultados da Análise:")
        print(f"-----------------------")
        print(f"Gordura Corporal Estimada: {body_fat:.2f}%")
        print(f"-----------------------")
        
        # Feedback simples de saúde (Baseado em tabelas genéricas da ACE)
        if gender == 0: # Homem
            if body_fat < 6: status = "Gordura Essencial (Atleta Elite)"
            elif body_fat < 14: status = "Atleta"
            elif body_fat < 18: status = "Fitness"
            elif body_fat < 25: status = "Médio"
            else: status = "Obeso"
        else: # Mulher
            if body_fat < 14: status = "Gordura Essencial (Atleta Elite)"
            elif body_fat < 21: status = "Atleta"
            elif body_fat < 25: status = "Fitness"
            elif body_fat < 32: status = "Médio"
            else: status = "Obesa"
            
        print(f"Classificação aproximada: {status}")

    except ValueError:
        print("Erro: Por favor, insira apenas números válidos (use ponto para decimais).")

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 1. Carregar Scaler
    print("Carregando parâmetros de normalização...")
    scaler = load_scaler()
    
    # 2. Carregar Modelo
    print("Carregando Cérebro da IA...")
    model = BodyFatPredictor(input_dim=7).to(device)
    
    # Carrega os pesos salvos (map_location garante que funcione na CPU se não tiver GPU)
    model.load_state_dict(torch.load('models/bodyfat_best_model.pth', map_location=device))
    
    # 3. Loop de Predição
    while True:
        predict_user_data(model, scaler, device)
        cont = input("\nCalcular novamente? (s/n): ")
        if cont.lower() != 's':
            break

if __name__ == "__main__":
    main()
