import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
import os

from models.ColumnLSTM_Attention_Model import ColumnLSTM_Attention_Model
from data.dataset import ImageDataset
from split import split_dataset
from tqdm import tqdm  # for nice progress bars

# ----------------------------
# CONFIG
# ----------------------------
DATA_DIR = "data"      # Path to your 'data/' folder
BATCH_SIZE = 8
EPOCHS = 50
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMAGE_HEIGHT = 80
IMAGE_WIDTH = 50
NUM_CLASSES = 3

# ----------------------------
# TRANSFORMS
# ----------------------------
transform = transforms.Compose([
    transforms.Resize((IMAGE_HEIGHT, IMAGE_WIDTH)),  # Resize BMPs to match model
    transforms.ToTensor()
])

# ----------------------------
# LOAD DATA
# ----------------------------
train_samples, val_samples, test_samples = split_dataset(DATA_DIR)

train_ds = ImageDataset(train_samples, transform)
val_ds   = ImageDataset(val_samples, transform)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

# ----------------------------
# INITIALIZE MODEL
# ----------------------------
model = ColumnLSTM_Attention_Model(
    image_height=IMAGE_HEIGHT,
    image_channels=3,
    hidden_size=36,
    num_classes=NUM_CLASSES,
    num_layers=1,
    dropout=0.2
).to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

run_dir = "runs/run_1"            # can dynamically name by timestamp if you want
ckpt_dir = os.path.join(run_dir, "checkpoints")
os.makedirs(ckpt_dir, exist_ok=True)

best_val_acc = 0

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0
    correct_train = total_train = 0

    # Training loop
    loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{EPOCHS}]")
    for images, labels in loop:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        preds = outputs.argmax(dim=1)
        correct_train += (preds == labels).sum().item()
        total_train += labels.size(0)

        loop.set_postfix({
            "Train Loss": f"{train_loss / (loop.n+1):.4f}",
            "Train Acc": f"{correct_train / total_train * 100:.2f}%"
        })

    # Validation
    model.eval()
    correct_val = total_val = 0
    val_loss = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()

            preds = outputs.argmax(dim=1)
            correct_val += (preds == labels).sum().item()
            total_val += labels.size(0)

    train_loss /= len(train_loader)
    val_loss /= len(val_loader)
    train_acc = correct_train / total_train * 100
    val_acc = correct_val / total_val * 100

    print(f"\nEpoch {epoch+1}/{EPOCHS} Summary: "
          f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
          f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%\n")

    # ----------------------------
    # SAVE CHECKPOINT FOR THIS EPOCH
    epoch_ckpt_path = os.path.join(ckpt_dir, f"epoch_{epoch+1}.pth")
    torch.save(model.state_dict(), epoch_ckpt_path)

    # ----------------------------
    # SAVE BEST MODEL
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_model_path = os.path.join(ckpt_dir, "best_model.pth")
        torch.save(model.state_dict(), best_model_path)
        print(f"Best model saved at epoch {epoch+1} with Val Acc: {val_acc:.2f}%")