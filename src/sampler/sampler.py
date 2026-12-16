import torch
import torch.nn as nn
import numpy as np
from typing import Callable, Tuple, Any,Iterable

class Sampler:
    def __init__(
            self,
            dim: int,
            coords: np.ndarray, # Gunakan ndarray agar bisa dihitung
            func: Callable[[Any], Any], # Sesuaikan karena func menerima array/tensor x
            name: str = None
            ) -> None: # __init__ selalu return None
        self.dim = dim
        self.coords = coords
        self.func = func
        self.name = name
    
    def sample(self, N: int) -> Tuple[np.ndarray, np.ndarray]:
        # Logika sampling seragam (uniform sampling)
        x = self.coords[0:1,:] + (self.coords[1:2,:] - self.coords[0:1,:]) * np.random.rand(N, self.dim)
        y = self.func(x)
        return x, y

