import torch
from torch.utils.data import Dataset
import pandas as pd


class BodyFatDataset(Dataset):
    def __init__(self, dataframe):
        super(BodyFatDataset, self).__init__()
        self.y = dataframe['DXDTOPF'].values
        self.X = dataframe.drop(columns=['DXDTOPF']).values

        self.X = torch.tensor(self.X, dtype=torch.float32)
        self.y = torch.tensor(self.y, dtype=torch.float32).view(-1, 1) #(N, 1)

    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, index):
        return self.X[index], self.y[index]

def test():
    df = pd.read_csv('data/processed/final_data.csv')

    dataset = BodyFatDataset(df)

    features, target = dataset[0]
    print(f"Features Shape: {features.shape}")
    print(f"Target Shape: {target.shape}")
    print(f"Data: {features}")


if __name__ == "__main__":
    test()
