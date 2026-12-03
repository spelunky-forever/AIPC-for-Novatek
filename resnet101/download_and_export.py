import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

MODEL_ID = "microsoft/resnet-101"

# Load model and processor
processor = AutoImageProcessor.from_pretrained(MODEL_ID)
model = AutoModelForImageClassification.from_pretrained(
    MODEL_ID, torch_dtype=torch.float32
).eval()

# Define wrapper for ONNX export
class OnnxWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        return self.model(pixel_values=pixel_values).logits

# Get input size from processor
size = processor.size
H = size.get("height", size.get("shortest_edge", 224))
W = size.get("width", size.get("shortest_edge", 224))

# Create dummy input
dummy = torch.zeros(1, 3, H, W, dtype=torch.float32)

# Wrap model and export to ONNX
wrapper = OnnxWrapper(model).eval()
torch.onnx.export(
    wrapper,
    dummy,
    "resnet101.onnx",
    opset_version=18,
    input_names=["pixel_values"],
    output_names=["logits"],
    do_constant_folding=False,
    dynamic_axes={
        "pixel_values": {0: "batch", 2: "height", 3: "width"},
        "logits": {0: "batch"}
    }
)

print("✅ ONNX export completed: resnet101.onnx")
print(f"Input shape: (1, 3, {H}, {W})")