import os
import numpy as np
import faiss
import yaml

# Fix for OpenMP runtime conflict on Windows
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

if __name__ == "__main__":
    config = load_config("configs/fashion.yaml")

    # === Load image embeddings
    embedding_file = os.path.join(config["output_dir"], "embeddings", "image_embeddings.pt")
    if not os.path.exists(embedding_file):
        raise FileNotFoundError(f"Embedding file not found: {embedding_file}")

    image_embeddings = np.load("outputs/fashion/image_embeddings.npy").astype("float32")
    print(f"Loaded image embeddings of shape: {image_embeddings.shape}")

    # === Normalize for cosine similarity
    faiss.normalize_L2(image_embeddings)

    # === Create FAISS index (inner product)
    index = faiss.IndexFlatIP(image_embeddings.shape[1])
    index.add(image_embeddings)

    # === Save index
    index_path = config["faiss_index_file"]
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    faiss.write_index(index, index_path)
    print(f"FAISS index saved to {index_path}")
