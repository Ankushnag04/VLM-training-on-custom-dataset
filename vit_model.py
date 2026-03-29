import torch
from transformers import ViTImageProcessor, ViTModel
from PIL import Image
import requests


url = "http://images.cocodataset.org/val2017/000000039769.jpg"
image = Image.open(requests.get(url, stream=True).raw)

model_name = "google/vit-base-patch16-224"
processor = ViTImageProcessor.from_pretrained(model_name)
model = ViTModel.from_pretrained(model_name)

inputs = processor(images=image, return_tensors="pt")
print(f"Input Pixel Tensor Shape: {inputs['pixel_values'].shape}")

with torch.no_grad():
    outputs = model(**inputs)

print(f"Last Hidden State Shape: {outputs.last_hidden_state.shape}")