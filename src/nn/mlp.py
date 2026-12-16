import torch
import torch.nn as nn


class mlp(nn.Module):
    def __init__(
            self, 
            hidden_size: list,  
            device: str, 
            )->None:
        super().__init__()
        self.device = device 
        self.layers=torch.nn.ModuleList()

        for input_size,output_size in zip (hidden_size,hidden_size[1:]):
            self.layers.append(
                nn.Linear(input_size,output_size)
                )
            self.layers.append(nn.Tanh())
        self.layers = torch.nn.ModuleList(self.layers[:-1])
        for m in self.layers:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.0)
        

    def forward(self, x: torch.Tensor) -> torch.Tensor: # Gunakan Tensor
        if x.device != self.device:
            x = x.to(self.device)
        x=x.to(torch.float32)
        for layer in self.layers:
            x=layer(x)
        return x