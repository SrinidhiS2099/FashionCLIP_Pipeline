import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import yaml
import gradio as gr
import pandas as pd
import numpy as np
import torch
import faiss
from PIL import Image
from datetime import datetime
from fashion_clip.fashion_clip import FashionCLIP

# === Load YAML config ===
def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

config = load_config("configs/fashion.yaml")

# === Load FashionCLIP model ===
device = "cuda" if torch.cuda.is_available() else "cpu"
fclip = FashionCLIP(config["pretrained_model"])  # no 'device' argument

# === Load dataset and FAISS index ===
df = pd.read_csv(config["dataset_file"])
image_filenames = df["image_path"].tolist()  # filenames only
index = faiss.read_index(config["faiss_index_file"])

# === Create log file if missing ===
log_file = os.path.join(config["output_dir"], "search_log.csv")
if not os.path.exists(log_file):
    with open(log_file, "w") as f:
        f.write("timestamp,query,result_path,score,caption\n")

# === Search function ===
def search(query, top_k=5):
    text_emb = fclip.encode_text([query], batch_size=1)
    faiss.normalize_L2(text_emb)
    D, I = index.search(text_emb, top_k)

    results = []
    for idx, score in zip(I[0], D[0]):
        if 0 <= idx < len(image_filenames):
            filename = image_filenames[idx]
            full_path = os.path.join(config["image_folder"], filename)
            caption = df.iloc[idx]["text"]
            results.append((full_path, f"{score:.2f}", caption))
    return results

# === Gradio handler with logging ===
def gradio_search(query):
    results = search(query)
    timestamp = datetime.now().isoformat()

    with open(log_file, "a", encoding="utf-8") as f:
        for path, score, caption in results:
            safe_caption = caption.replace(",", " ")
            f.write(f"{timestamp},{query},{path},{score},{safe_caption}\n")

    gallery = []
    for path, score, caption in results:
        try:
            img = Image.open(path).resize((224, 224))
            gallery.append((img, f"{caption} (score: {score})"))
        except Exception as e:
            print(f"[Error loading image] {path} -> {e}")
            continue
    return gallery

# === Gradio UI ===
demo = gr.Interface(
    fn=gradio_search,
    inputs=gr.Textbox(lines=1, placeholder="Describe the fashion item..."),
    outputs=gr.Gallery(label="Top Results").style(grid=[5], height="auto"),
    title="Fashion Search (FashionCLIP)",
    description="Search fashion items using natural language like: 'red men t-shirt', 'blue floral dress', etc."
)

if __name__ == "__main__":
    demo.launch()
