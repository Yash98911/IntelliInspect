
from src.patchcore_loader import load_patchcore
from PIL import Image
import torch
import torchvision.transforms as T

# Load trained PatchCore
model = load_patchcore()

# Load steel image
image = Image.open(
    "data/raw/train_images/1c96b0bbc.jpg"
).convert("RGB")

# Resize and convert to tensor
transform = T.Compose([
    T.Resize((64, 400)),
    T.ToTensor()
])

image_tensor = transform(image).unsqueeze(0)
print("Input tensor shape:", image_tensor.shape)
print("Input tensor dtype:", image_tensor.dtype)
print("Input min:", image_tensor.min().item())
print("Input max:", image_tensor.max().item())

# Run inference
model.eval()

with torch.inference_mode():
    prediction = model(image_tensor)

print("Anomaly Score:", prediction.pred_score.item())
print("Prediction:", prediction.pred_label.item())
print("Anomaly Map Shape:", prediction.anomaly_map.shape)

import matplotlib.pyplot as plt
import numpy as np

# Get anomaly map
anomaly_map = (
    prediction.anomaly_map[0, 0]
    .cpu()
    .numpy()
)

# Original resized image
original = np.array(image.resize((400, 64)))

# Plot
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].imshow(original)
axes[0].set_title("Original Steel Image")

axes[1].imshow(anomaly_map, cmap="jet")
axes[1].set_title("PatchCore Anomaly Map")

axes[2].imshow(original)
axes[2].imshow(anomaly_map, cmap="jet", alpha=0.45)
axes[2].set_title("Anomaly Overlay")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()