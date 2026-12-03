import torch
import torchvision
import onnx
import os
from pathlib import Path

# Configuration
MODEL_NAME = "resnet101"
ONNX_FILE = f"{MODEL_NAME}.onnx"
INPUT_SHAPE = (1, 3, 224, 224)

# Ensure directories exist
Path("models").mkdir(exist_ok=True)
Path("data").mkdir(exist_ok=True)

# Download the ResNet101 model from torchvision
print(f"Downloading {MODEL_NAME} model...")
model = torchvision.models.resnet101(pretrained=True)
model.eval()

# Create dummy input for ONNX export
dummy_input = torch.randn(*INPUT_SHAPE)

# Export to ONNX
print(f"Exporting {MODEL_NAME} to ONNX format...")

# Use torch.onnx.export with opset_version 18
with torch.no_grad():
    torch.onnx.export(
        model, 
        dummy_input, 
        ONNX_FILE,
        opset_version=18,
        input_names=["input"],
        output_names=["output"],
        do_constant_folding=False,
        # dynamo=False,  # Uncomment if needed for complex models
    )

# Validate the ONNX model
print(f"Validating {ONNX_FILE}...")
try:
    onnx.checker.check_model(ONNX_FILE)
    print(f"Successfully validated {ONNX_FILE}")
except Exception as e:
    print(f"ONNX model validation failed: {e}")

print(f"Model successfully downloaded and exported to {ONNX_FILE}")

# Simplify the ONNX model if possible
print("Simplifying ONNX model...")
try:
    import onnxsim
    onnx_model, check = onnxsim.simplify(ONNX_FILE)
    if check:
        onnx.save(onnx_model, ONNX_FILE)
        print("ONNX model simplified successfully")
    else:
        print("ONNX model simplification failed")
except ImportError:
    print("onnxsim not installed, skipping simplification")
except Exception as e:
    print(f"Error during ONNX simplification: {e}")

# Update the plan.md file with the model information
print("Updating plan.md with model information...")
with open("plan.md", "r") as f:
    plan_content = f.read()

# Update the ONNX_FILE and other relevant fields
plan_content = plan_content.replace("ONNX_FILE        = {MODEL_NAME}.onnx", f"ONNX_FILE        = {ONNX_FILE}")
plan_content = plan_content.replace("INPUT_SHAPE   = <!-- e.g. [1, 3, 640, 640] -->", f"INPUT_SHAPE   = {INPUT_SHAPE}")

# Save the updated plan.md
with open("plan.md", "w") as f:
    f.write(plan_content)

print("Done!")
