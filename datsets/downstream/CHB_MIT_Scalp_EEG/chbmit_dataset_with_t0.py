import numpy as np
import torch
from torch.utils.data import Dataset
from downstream.utils import temporal_interpolation

class CHBMITDatasetWithT0(Dataset):
    def __init__(self,
                 x_path: str,
                 y_path: str,
                 t0_path: str,
                 use_avg: bool = True,
                 interpolation_len: int = None):
        X = np.load(x_path, allow_pickle=False)
        y = np.load(y_path, allow_pickle=False)
        t0 = np.load(t0_path, allow_pickle=False)

        #self.X = torch.tensor(X, dtype=torch.float32)
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.t0 = torch.tensor(t0, dtype=torch.long)
        self.training_flag = False

    def __len__(self):
        return len(self.y)

    def set_normalizer(self, mean: torch.Tensor, std: torch.Tensor):
        self.mean = mean  # (C,)
        self.std = std + 1e-6

    def __getitem__(self, idx):
        #返回(x, y, t0)，以便后面做event-based
        x, y, t0 = self.X[idx].clone(), self.y[idx], self.t0[idx]
        '''if hasattr(self, "mean") and hasattr(self, "std"):
            x = (x - self.mean[:, None]) / self.std[:, None]  # broadcast'''
        return x, y, t0
