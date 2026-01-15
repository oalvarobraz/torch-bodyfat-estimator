import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pandas as pd
from src.dataset import BodyFatDataset
from src.model import BodyFatPredictor
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import os


def main():
    # 0. DEFINE DEVICE
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. LOAD DATA
    df = pd.read_csv('data/processed/final_data.csv')

    if 'BMXLEG' in df.columns:
        df = df.drop(columns=['BMXLEG'])

    df_train, df_val = train_test_split(df, test_size=0.20, random_state=42)
    train_dataset = BodyFatDataset(df_train)
    val_dataset = BodyFatDataset(df_val)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

    # 3. DEFINE MODEL
    model = BodyFatPredictor(input_dim=6).to(device=device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    metric_mae = nn.L1Loss()

    # 4. Training Loop
    num_epochs = 100
    best_val_loss = float('inf')
    patience = 10 # The number of epochs to wait for improvement before stopping the training
    patience_counter = 0

    if not os.path.exists('models'):
        os.makedirs('models')
    
    for epoch in range(num_epochs):
        model.train()
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        train_loss_accum = 0.0

        for data, label in loop:
            data, label = data.to(device), label.to(device)
            optimizer.zero_grad()

            prediction = model(data)
            loss = criterion(prediction, label)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss_accum += loss.item() * data.size(0)
            loop.set_postfix(mse_loss=loss.item())
        
        avg_train_loss = train_loss_accum / len(train_loader.dataset)

        # 5. Validation loop
        model.eval()
        val_loss_accum = 0.0
        val_mae_accum = 0.0
        
        with torch.no_grad():
            for data, label in val_loader:
                data, label = data.to(device), label.to(device)
                
                prediction = model(data)
                
                loss = criterion(prediction, label)
                val_loss_accum += loss.item() * data.size(0)
                
                mae = metric_mae(prediction, label)
                val_mae_accum += mae.item() * data.size(0)
        
        avg_val_loss = val_loss_accum / len(val_dataset)
        avg_val_mae = val_mae_accum / len(val_dataset)
        
        print(f"Epoch [{epoch+1}] | Train MSE: {avg_train_loss:.4f} | Val MSE: {avg_val_loss:.4f} | Val MAE: {avg_val_mae:.2f}%")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            print(f"New best model found! Loss: {best_val_loss:.4f}. Saving...")
            torch.save(model.state_dict(), 'models/bodyfat_best_model.pth')
        else:
            patience_counter += 1
            print(f"No improvement. Patience: {patience_counter}/{patience}")

        if patience_counter >= patience:
            print(f"Early stopping triggered after {epoch+1} epochs.")
            break

if __name__ == "__main__":
    main()