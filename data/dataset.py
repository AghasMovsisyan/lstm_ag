import torch
from torch.utils.data import Dataset
from PIL import Image,  UnidentifiedImageError

class ImageDataset(Dataset):
    """
    PyTorch Dataset for loading BMP images from a list of file paths and labels.

    Each item is a tuple: (image_tensor, label)
    """

    def __init__(self, samples, transform=None):
        """
        Args:
            samples (list): List of tuples (filepath, label)
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            image = Image.open(path).convert("RGB")
        except UnidentifiedImageError:
            print(f"Skipping corrupted image: {path}")
            image = Image.new("RGB", (80,50))  # dummy black image

        if self.transform:
            # Ensure it's PIL Image before applying transforms
            if not isinstance(image, Image.Image):
                image = Image.fromarray(image)
            image = self.transform(image)

        return image, label
