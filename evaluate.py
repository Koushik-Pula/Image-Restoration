import os
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as calculate_psnr
from skimage.metrics import structural_similarity as calculate_ssim

def load_image_as_array(image_path):
    """Loads a .tif or .png image and converts it to a NumPy array."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Could not find image at {image_path}")
    
    # PIL handles 8-bit/16-bit TIFFs natively
    img = Image.open(image_path).convert("RGB")
    return np.array(img)

def run_evaluation(clean_path, degraded_path, restored_path):
    print("Loading high-fidelity .tif images for evaluation...")
    
    img_clean = load_image_as_array(clean_path)
    img_degraded = load_image_as_array(degraded_path)
    img_restored = load_image_as_array(restored_path)

    # Ensure all images have the same dimensions
    if img_clean.shape != img_degraded.shape or img_clean.shape != img_restored.shape:
        raise ValueError("Image dimensions do not match. Ensure padding was removed during inference.")

    print("\n--- Calculating Metrics ---")
    
    # 1. Evaluate the Degraded Image (The Baseline)
    # How bad was the image before our model touched it?
    psnr_before = calculate_psnr(img_clean, img_degraded)
    ssim_before = calculate_ssim(img_clean, img_degraded, channel_axis=2, data_range=255)
    
    # 2. Evaluate the Restored Image (The Result)
    # How much did the AI improve it?
    psnr_after = calculate_psnr(img_clean, img_restored)
    ssim_after = calculate_ssim(img_clean, img_restored, channel_axis=2, data_range=255)

    # 3. Calculate the Improvement Delta
    psnr_gain = psnr_after - psnr_before
    ssim_gain = ssim_after - ssim_before

    print(f"Baseline (Degraded vs Clean):")
    print(f"  PSNR: {psnr_before:.2f} dB")
    print(f"  SSIM: {ssim_before:.4f}")
    
    print(f"\nRestored (Model Output vs Clean):")
    print(f"  PSNR: {psnr_after:.2f} dB")
    print(f"  SSIM: {ssim_after:.4f}")
    
    print(f"\n--- Total Improvement ---")
    print(f"  Net PSNR Gain: +{psnr_gain:.2f} dB")
    print(f"  Net SSIM Gain: +{ssim_gain:.4f}")

if __name__ == "__main__":
    # Update these paths to point to your actual .tif files
    CLEAN_IMAGE = "data/test/ground_truth.tif"
    DEGRADED_IMAGE = "data/test/degraded_sample.tif"
    RESTORED_IMAGE = "data/test/restored_output.tif"
    
    run_evaluation(CLEAN_IMAGE, DEGRADED_IMAGE, RESTORED_IMAGE)