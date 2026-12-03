import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from .qai import QAI

# Load the model
model = QAI(model_name='resnet101', model_path='./qairt_output/test_libs_resnet101_fp16_x86_64-linux-clang/x86_64-linux-clang/libresnet101.so')

# Preprocessing
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Load and preprocess image
image_path = 'cat.jpg'
image = Image.open(image_path).convert('RGB')
input_tensor = preprocess(image)
input_tensor = input_tensor.unsqueeze(0)  # Add batch dimension

# Run inference
outputs = model.run(input_tensor.numpy())

# Postprocess: get top predictions
logits = outputs[0]
probs = torch.softmax(torch.from_numpy(logits), dim=1)
top_probs, top_indices = torch.topk(probs, 5)

# Print results
print("Top 5 predictions:")
for i in range(5):
    print(f"{i+1}: {top_probs[0][i].item():.4f} - {top_indices[0][i].item()}")

# Clean up
model.close()