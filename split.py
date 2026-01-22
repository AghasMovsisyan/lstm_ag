import os
import random

def split_dataset(root_dir, train_ratio=0.7, val_ratio=0.15, seed=42):
    """
    Splits the dataset into train, validation, and test sets.

    Args:
        root_dir (str): Path to 'data/' folder containing class subfolders.
        train_ratio (float): Fraction of data for training.
        val_ratio (float): Fraction of data for validation.
        seed (int): Random seed for reproducibility.
z
    Returns:
        train_samples, val_samples, test_samples: lists of (filepath, label)
    """
    random.seed(seed)

    # Get class folders
    class_names = sorted([f for f in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, f))])
    samples = []

    # Collect all BMP files with their labels
    for label, cls in enumerate(class_names):
        cls_dir = os.path.join(root_dir, cls)
        for file in os.listdir(cls_dir):
            if file.lower().endswith(".bmp"):
                samples.append((os.path.join(cls_dir, file), label))

    # Shuffle all samples
    random.shuffle(samples)
    n = len(samples)

    # Compute split indices
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_samples = samples[:train_end]
    val_samples   = samples[train_end:val_end]
    test_samples  = samples[val_end:]

    print(f"Total samples: {n}")
    print(f"Train: {len(train_samples)}, Validation: {len(val_samples)}, Test: {len(test_samples)}")

    return train_samples, val_samples, test_samples


# ------------------------
# Quick test (optional)
# ------------------------
if __name__ == "__main__":
    data_dir = "data"  # Adjust if needed
    train_samples, val_samples, test_samples = split_dataset(data_dir)
