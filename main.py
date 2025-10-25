import os
import numpy as np
import streamlit as st

from PIL import Image
from K_means_compression import compress_image, psnr, compute_ssim  

st.title("K-Means Image Compressor")

# # Increase upload size to 10 MB
# st.set_option('server.maxUploadSize', 10)

# 1. Upload image
uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    # Open original image
    original = Image.open(uploaded_file).convert("RGB")
    st.image(original, caption="Original Image", width='stretch')
    
    # 2. Choose quality
    quality = st.selectbox("Select compressed img quality", ["low", "medium", "high"])
    
    # 3. Compress button
    if st.button("Compress"):
        output_folder = "temp_compressed"
        os.makedirs(output_folder, exist_ok=True)
        
        temp_path = os.path.join(output_folder, uploaded_file.name)
        original.save(temp_path)
        
        name, ext = os.path.splitext(uploaded_file.name)
        save_path = os.path.join(output_folder, f"compressed_{name}.png")

        compressed_img, stats = compress_image(temp_path, quality=quality, save_path=save_path)

        compressed_img = compressed_img.convert("RGB")

        original_rgb = original.convert("RGB")

        # Resize original to match compressed
        original_resized = original.resize(compressed_img.size, Image.Resampling.LANCZOS)

        # Pass PIL images, not arrays
        psnr_val = psnr(original_resized, compressed_img)
        ssim_val = compute_ssim(original_resized, compressed_img)
        
        st.image(compressed_img, caption="Compressed Image", width='stretch')
        
        st.write("**Compression Stats:**")
        st.write(f"Original size: {stats['original_size_kb']} KB")
        st.write(f"Compressed size: {stats['compressed_size_kb']} KB")
        st.write(f"Compression ratio: {stats['compression_ratio']}")
        st.write(f"PSNR: {psnr_val:.2f}")
        st.write(f"SSIM: {ssim_val:.3f}")
        
        st.download_button(
            label="Download Compressed Image",
            data=open(save_path, "rb").read(),
            file_name=f"compressed_{name}.png",
            mime="image/png"
        )