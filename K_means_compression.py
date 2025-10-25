import os
import numpy as np

from PIL import Image
from sklearn.cluster import KMeans
from skimage.metrics import structural_similarity as ssim

def psnr(img1, img2):
    mse = np.mean((np.array(img1) - np.array(img2)) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * np.log10(255.0 / np.sqrt(mse))

def compute_ssim(img1, img2):
    img1_np = np.array(img1.convert("L"))  # convert to grayscale
    img2_np = np.array(img2.convert("L"))
    return ssim(img1_np, img2_np)

def compress_image(image_path, quality, save_path):
    """
    Compress an image using K-Means color quantization and resolution scaling.

    Args:
        image_path (str): Path to input image.
        quality (str): One of ['low', 'medium', 'high'].
        save_path (str): Where to save compressed image.
    Returns:
        compressed_img (PIL.Image): The compressed image.
        stats (dict): Compression details (original size, new size, ratio).
    """

    # === Step 1: Set hyperparameters based on desired quality ===
    quality_settings = {
        "low":    {"resize_factor": 0.4, "k": 8},
        "medium": {"resize_factor": 0.5, "k": 16},
        "high":   {"resize_factor": 0.6, "k": 24},
    }

    if quality not in quality_settings:
        raise ValueError("quality must be one of ['low', 'medium', 'high']")

    params = quality_settings[quality]
    resize_factor = params["resize_factor"]
    k = params["k"]

    # === Step 2: Load and resize ===
    img = Image.open(image_path).convert("RGB")
    orig_size = os.path.getsize(image_path)

    w, h = img.size
    new_w, new_h = int(w * resize_factor), int(h * resize_factor)
    img_resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # === Step 3: Flatten pixels ===
    img_np = np.array(img_resized)
    pixels = img_np.reshape(-1, 3)

    # === Step 4: K-Means quantization ===
    print(f"Running K-Means with K={k} on {len(pixels)} pixels...")
    kmeans = KMeans(n_clusters=k, n_init=4, random_state=42)
    kmeans.fit(pixels)

    centers = np.uint8(kmeans.cluster_centers_)
    labels = kmeans.labels_
    compressed_pixels = centers[labels]
    compressed_img = compressed_pixels.reshape(img_np.shape)
    compressed_img_pil = Image.fromarray(compressed_img)

    compressed_img_pil = Image.fromarray(compressed_pixels.reshape(img_np.shape))
    compressed_img_pil.save(save_path, format="JPEG", quality=90, optimize=True)

    new_size = os.path.getsize(save_path)
    ratio = orig_size / new_size if new_size != 0 else 0

    stats = {
        "original_size_kb": round(orig_size / 1024, 2),
        "compressed_size_kb": round(new_size / 1024, 2),
        "compression_ratio": round(ratio, 2),
        "final_resolution": (new_w, new_h),
        "num_colors": k
    }

    print(f"✅ Compression complete → saved as '{save_path}'")
    print(stats)

    return compressed_img_pil, stats

# input_folder = "sample_imgs"
# output_folder = "compressed_imgs"

# os.makedirs(output_folder, exist_ok=True)

# for filename in os.listdir(input_folder):
#     if filename.lower().endswith((".jpg", ".jpeg", ".png")):
#         input_path = os.path.join(input_folder, filename)
#         original = Image.open(input_path).convert("RGB")
        
#         name, _ = os.path.splitext(filename)   
#         output_path = os.path.join(output_folder, f"compressed_{name}.png")       
        
#         img, stats = compress_image(input_path, quality="high", save_path=output_path)
#         print(f"Compressed '{filename}' → '{output_path}'")

#         img_rgb = img.convert("RGB")

#         original_rgb = original.convert("RGB")
#         original_resized = original_rgb.resize(img_rgb.size, Image.Resampling.LANCZOS)

#         print("PSNR:", psnr(original_resized, img_rgb))
#         print("SSIM:", compute_ssim(original_resized, img_rgb))
#         print()