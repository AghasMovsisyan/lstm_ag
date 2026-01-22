import torch
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

from models.ColumnLSTM_Attention_Model import ColumnLSTM_Attention_Model

# ----------------------------
# CONFIG
# ----------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_HEIGHT = 80
IMAGE_WIDTH = 50
NUM_CLASSES = 3
MODEL_PATH = "runs/run_1/checkpoints/best_model.pth"  # path to best model

EXAMPLE_IMG = "data/Human/77_n2503_m1744.bmp" 
# ----------------------------
# TRANSFORM
# ----------------------------
transform = transforms.Compose([
    transforms.Resize((IMAGE_HEIGHT, IMAGE_WIDTH)),
    transforms.ToTensor()
])

# ----------------------------
# LOAD MODEL
# ----------------------------
model = ColumnLSTM_Attention_Model(
    image_height=IMAGE_HEIGHT,
    image_channels=3,
    hidden_size=36,
    num_classes=NUM_CLASSES,
    num_layers=1,
    dropout=0.2
).to(DEVICE)

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# ----------------------------
# LOAD IMAGE
# ----------------------------
image = Image.open(EXAMPLE_IMG).convert("RGB")
input_tensor = transform(image).unsqueeze(0).to(DEVICE)  # add batch dim

# ----------------------------
# PREDICT AND GET ATTENTION
# ----------------------------
with torch.no_grad():
    logits, attn_weights = model(input_tensor)
    pred_class = logits.argmax(dim=1).item()
    attn_weights = attn_weights.cpu().numpy().flatten()  # shape: (W,)

print(f"Predicted class: {pred_class}")
print(f"Attention weights shape: {attn_weights.shape}")

# ----------------------------
# VISUALIZE ATTENTION
# ----------------------------
plt.figure(figsize=(12, 4))

# Original image
plt.subplot(1, 2, 1)
plt.imshow(image)
plt.title("Original Image")
plt.axis("off")

# Attention over columns
plt.subplot(1, 2, 2)
plt.plot(attn_weights, marker='o')
plt.title("Attention Weights Across Columns")
plt.xlabel("Column Index")
plt.ylabel("Attention Weight")
plt.grid(True)

plt.tight_layout()
plt.show()
