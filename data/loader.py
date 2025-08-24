# file: data/loader.py

import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

class FashionDataset(Dataset):
    def __init__(self, csv_file, image_root, text_column, image_column, processor):
        self.data = pd.read_csv(csv_file)
        self.image_root = image_root
        self.text_column = text_column
        self.image_column = image_column
        self.processor = processor

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        image_path = os.path.join(self.image_root, row[self.image_column])
        text = row[self.text_column]

        image = Image.open(image_path).convert("RGB")
        return {
            "image": image,
            "text": str(text)
        }
