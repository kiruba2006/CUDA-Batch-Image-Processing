import os
from torchvision.datasets import STL10

from PIL import Image

dataset = STL10(
    root="./dataset",
    split="train",
    download=True
)

output_dir = "data/input"
os.makedirs(output_dir, exist_ok=True)

for i in range(200):
    image, label = dataset[i]
    image = image.convert("RGB")
    image.save(os.path.join(output_dir, f"image_{i:04d}.ppm"))

print("Successfully prepared 200 STL-10 images.")
