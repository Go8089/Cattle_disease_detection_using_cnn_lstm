
import torch

from model import CattleCNN

model = CattleCNN(num_classes=3)

# Batch = 2
# RGB = 3
# Height = Width = 224

sample = torch.randn(2, 3, 224, 224)

output = model(sample)

print("Input shape:", sample.shape)
print("Output shape:", output.shape)

print("CNN architecture works!")

