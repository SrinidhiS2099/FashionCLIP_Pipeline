import os
import pandas as pd
from PIL import Image
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
from sklearn.cluster import KMeans
import numpy as np

image_dir = "dataset/images"
fabric_file = "dataset/fabric_ann.txt"
pattern_file = "dataset/pattern_ann.txt"
output_csv = "dataset/fashiondata.csv"

fabric_map = {
    0: "cotton", 1: "denim", 2: "leather", 3: "knit", 4: "polyester",
    5: "silk", 6: "wool", 7: "nylon", 8: "linen", 9: "rayon"
}

pattern_map = {
    0: "solid", 1: "striped", 2: "checked", 3: "floral", 4: "graphic",
    5: "polka dot", 6: "abstract", 7: "animal print", 8: "geometric", 9: "camouflage"
}

def rgb_to_label(rgb):
    r, g, b = rgb
    if r > 200 and g > 200 and b > 200: return "white"
    elif r < 50 and g < 50 and b < 50: return "black"
    elif r > 150 and g < 100 and b < 100: return "red"
    elif r < 100 and g > 150 and b < 100: return "green"
    elif r < 100 and g < 100 and b > 150: return "blue"
    elif r > 180 and g > 180 and b < 100: return "yellow"
    elif r > 200 and g < 150 and b > 200: return "pink"
    elif r > 160 and g > 110 and b > 60: return "beige"
    else: return "other"

def extract_color(img_name, k=3):
    try:
        img_path = os.path.join(image_dir, img_name)
        img = Image.open(img_path).convert("RGB").resize((100, 100))
        pixels = np.array(img).reshape(-1, 3)
        fg_pixels = [p for p in pixels if not (p[0] > 230 and p[1] > 230 and p[2] > 230)]
        if len(fg_pixels) == 0:
            fg_pixels = pixels
        kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto')
        kmeans.fit(fg_pixels)
        dominant = kmeans.cluster_centers_[np.bincount(kmeans.labels_).argmax()]
        return rgb_to_label(tuple(map(int, dominant)))
    except:
        return "unknown"

def extract_gender(filename):
    if filename.startswith("MEN"): return "men"
    elif filename.startswith("WOMEN"): return "women"
    elif filename.startswith("UNISEX"): return "unisex"
    else: return "unknown"

def extract_category(filename):
    try:
        return filename.split("-")[1].lower()
    except:
        return "unknown"

def load_annotations(file_path, columns):
    df = pd.read_csv(file_path, sep=" ", header=None, names=columns)
    df["image"] = df["image"].astype(str)
    return df

if __name__ == "__main__":
    print("Loading annotations...")
    fabric_df = load_annotations(fabric_file, ["image", "fabric_1", "fabric_2", "fabric_final"])
    pattern_df = load_annotations(pattern_file, ["image", "pattern_1", "pattern_2", "pattern_final"])
    merged = fabric_df.merge(pattern_df, on="image", how="inner")
    print(f"Merged rows: {len(merged)}")

    merged["gender"] = merged["image"].apply(extract_gender)
    merged["category"] = merged["image"].apply(extract_category)

    print("Extracting colors (with white background ignored)...")
    with Pool(processes=cpu_count()) as pool:
        merged["color"] = list(tqdm(pool.imap(extract_color, merged["image"]), total=len(merged)))

    print("Filtering missing images...")
    merged = merged[merged["image"].apply(lambda x: os.path.exists(os.path.join(image_dir, x)))]

    merged["image_path"] = merged["image"]  # not full path
    print("Generating captions...")
    merged["text"] = merged.apply(lambda row:
        f"A {row['color']} {row['gender']} {row['category']} made of {fabric_map.get(row['fabric_final'], 'unknown fabric')} fabric with a {pattern_map.get(row['pattern_final'], 'unknown pattern')} pattern.",
        axis=1
    )

    final_df = merged[["image", "image_path", "gender", "color", "category", "fabric_final", "pattern_final", "text"]].copy()
    final_df.columns = ["image", "image_path", "gender", "color", "category", "fabric", "pattern", "text"]
    final_df.to_csv(output_csv, index=False)
    print(f"Saved: {output_csv} with {len(final_df)} rows.")
