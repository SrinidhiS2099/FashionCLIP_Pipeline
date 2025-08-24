import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from fashion_clip.fashion_clip import FashionCLIP

# === Config ===
CSV_PATH = "dataset/fashiondata.csv"
IMAGE_ROOT = "dataset/images"
IMAGE_COLUMN = "image_path"
BATCH_SIZE = 32
EMBEDDING_OUTPUT = "outputs/fashion/image_embeddings.npy"

# === Load model ===
print("Loading FashionCLIP model...")
model = FashionCLIP("patrickjohncyh/fashion-clip")

# === Load image paths from CSV ===
df = pd.read_csv(CSV_PATH)

# Full paths to images
image_paths = df[IMAGE_COLUMN].apply(lambda x: os.path.join(IMAGE_ROOT, x)).tolist()

# Filter paths that exist (optional but recommended)
image_paths = [p for p in image_paths if os.path.isfile(p)]
print(f"Encoding {len(image_paths)} images...")

# === Encode images ===
image_embeddings = model.encode_images(image_paths, batch_size=BATCH_SIZE)

# === Save embeddings ===
os.makedirs(os.path.dirname(EMBEDDING_OUTPUT), exist_ok=True)
np.save(EMBEDDING_OUTPUT, image_embeddings)
print(f"Saved image embeddings to: {EMBEDDING_OUTPUT}")
