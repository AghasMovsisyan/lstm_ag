import os
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.ColumnLSTM_Attention_Model import ColumnLSTM_Attention_Model
from split import split_dataset
from tqdm import tqdm

# ----------------------------
# CONFIG
# ----------------------------
DATA_DIR = "data"
BATCH_SIZE = 8
EPOCHS = 50
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMAGE_HEIGHT = 80
IMAGE_WIDTH = 50
NUM_CLASSES = 3

EARLY_STOP_PATIENCE = 7
GRAD_CLIP = 1.0

# ----------------------------
# DATASET
# ----------------------------
class ImageDataset(torch.utils.data.Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")

        # Resize manually
        image = image.resize((IMAGE_WIDTH, IMAGE_HEIGHT))
        # Convert to tensor
        image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0

        return image, label

    def __len__(self):
        return len(self.samples)

# ----------------------------
# LOAD DATA
# ----------------------------
train_samples, val_samples, test_samples = split_dataset(DATA_DIR)

train_ds = ImageDataset(train_samples)
val_ds   = ImageDataset(val_samples)

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2,
    pin_memory=True
)

val_loader = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

# ----------------------------
# MODEL
# ----------------------------
model = ColumnLSTM_Attention_Model(
    image_height=IMAGE_HEIGHT,
    image_channels=3,
    hidden_size=36,
    num_classes=NUM_CLASSES,
    num_layers=1,
    dropout=0.2
).to(DEVICE)

# ----------------------------
# LOSS
# ----------------------------
class_weights = torch.ones(NUM_CLASSES).to(DEVICE)
criterion = nn.CrossEntropyLoss(weight=class_weights)

# ----------------------------
# OPTIMIZER + SCHEDULER
# ----------------------------
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=1e-4
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3
)

# ----------------------------
# DIRECTORIES
# ----------------------------
run_dir = "runs/run_1"
ckpt_dir = os.path.join(run_dir, "checkpoints")
os.makedirs(ckpt_dir, exist_ok=True)

best_val_acc = 0.0
epochs_no_improve = 0

# ----------------------------
# TRAINING LOOP
# ----------------------------
for epoch in range(EPOCHS):
    # -------- TRAIN --------
    model.train()
    train_loss = 0.0
    correct_train = 0
    total_train = 0

    loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{EPOCHS}]")

    for images, labels in loop:
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad()
        logits, _ = model(images)
        loss = criterion(logits, labels)
        loss.backward()

        # ---- Gradient clipping ----
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)

        optimizer.step()

        train_loss += loss.item()
        preds = logits.argmax(dim=1)
        correct_train += (preds == labels).sum().item()
        total_train += labels.size(0)

        loop.set_postfix({
            "Loss": f"{train_loss / (total_train / BATCH_SIZE):.4f}",
            "Acc": f"{100 * correct_train / total_train:.2f}%"
        })

    train_loss /= len(train_loader)
    train_acc = 100 * correct_train / total_train

    # -------- VALIDATION --------
    model.eval()
    val_loss = 0.0
    correct_val = 0
    total_val = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            logits, _ = model(images)
            loss = criterion(logits, labels)

            val_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct_val += (preds == labels).sum().item()
            total_val += labels.size(0)

    val_loss /= len(val_loader)
    val_acc = 100 * correct_val / total_val

    print(
        f"\nEpoch {epoch+1}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
        f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%\n"
    )

    # -------- Scheduler --------
    scheduler.step(val_acc)

    # -------- Save epoch checkpoint --------
    torch.save(
        model.state_dict(),
        os.path.join(ckpt_dir, f"epoch_{epoch+1}.pth")
    )

    # -------- Best model + Early stopping --------
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        epochs_no_improve = 0
        torch.save(
            model.state_dict(),
            os.path.join(ckpt_dir, "best_model.pth")
        )
        print(f"✅ Best model saved (Val Acc: {val_acc:.2f}%)")
