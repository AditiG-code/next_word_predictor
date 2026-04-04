from model import LSTMModel
import torch

print("Testing model...")

model = LSTMModel(100)
x = torch.randint(0, 100, (2, 5))

output = model(x)
print(output.shape)
