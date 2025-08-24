import numpy as np
import faiss
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import pandas as pd

def build_faiss_index(image_paths, model, processor, batch_size=8):
    embeddings = []
    for i in range(0, len(image_paths), batch_size):
        images = [Image.open(p).convert("RGB") for p in image_paths[i:i+batch_size]]
        inputs = processor(images=images, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            embs = model.get_image_features(**inputs)
        embs = embs / embs.norm(dim=1, keepdim=True)
        embeddings.append(embs.cpu().numpy())

    all_embeddings = np.vstack(embeddings)
    faiss.normalize_L2(all_embeddings)
    index = faiss.IndexFlatIP(all_embeddings.shape[1])
    index.add(all_embeddings)
    return index, all_embeddings

def search(query, model, processor, index, df, top_k=5):
    inputs = processor(text=[query], return_tensors="pt").to(model.device)
    with torch.no_grad():
        text_emb = model.get_text_features(**inputs)
    text_emb = text_emb / text_emb.norm(dim=1, keepdim=True)
    faiss.normalize_L2(text_emb.cpu().numpy())

    D, I = index.search(text_emb.cpu().numpy(), top_k)
    return df.iloc[I[0]], D[0]
