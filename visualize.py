import os
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as calculate_psnr
from skimage.metrics import structural_similarity as calculate_ssim

def load_image(image_path):
    return np.array(Image.open(image_path).convert("RGB"))

def generate_presentation_graphic():
    # 1. Define Paths
    clean_path = "data/test/ground_truth.tif"
    degraded_path = "data/test/degraded_sample.tif"
    restored_path = "data/test/restored_output.tif"
    
    # 2. Load Images
    img_clean = load_image(clean_path)
    img_degraded = load_image(degraded_path)
    img_restored = load_image(restored_path)

    # 3. Calculate Metrics dynamically for the labels
    psnr_deg = calculate_psnr(img_clean, img_degraded)
    ssim_deg = calculate_ssim(img_clean, img_degraded, channel_axis=2, data_range=255)
    
    psnr_res = calculate_psnr(img_clean, img_restored)
    ssim_res = calculate_ssim(img_clean, img_restored, channel_axis=2, data_range=255)

    # 4. Setup the Matplotlib Figure (16:9 aspect ratio for PowerPoint)
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    fig.patch.set_facecolor('#f8f9fa') # Light gray background, looks professional on slides

    # Plot Ground Truth
    axes[0].imshow(img_clean)
    axes[0].set_title("1. Ground Truth (Target)", fontsize=16, fontweight='bold', pad=15)
    axes[0].text(0.5, -0.1, "Perfect Quality\nPSNR: ∞ | SSIM: 1.00", 
                 ha='center', va='top', transform=axes[0].transAxes, fontsize=12)
    axes[0].axis('off')

    # Plot Degraded
    axes[1].imshow(img_degraded)
    axes[1].set_title("2. Degraded Input", fontsize=16, fontweight='bold', pad=15, color='darkred')
    axes[1].text(0.5, -0.1, f"Heavy Blur + Noise\nPSNR: {psnr_deg:.2f} dB | SSIM: {ssim_deg:.4f}", 
                 ha='center', va='top', transform=axes[1].transAxes, fontsize=12)
    axes[1].axis('off')

    # Plot Restored Output
    axes[2].imshow(img_restored)
    axes[2].set_title("3. U-Net Restoration", fontsize=16, fontweight='bold', pad=15, color='darkgreen')
    axes[2].text(0.5, -0.1, f"Deep Learning Output\nPSNR: {psnr_res:.2f} dB | SSIM: {ssim_res:.4f}", 
                 ha='center', va='top', transform=axes[2].transAxes, fontsize=12)
    axes[2].axis('off')

    # 5. Add a master title to the graphic
    plt.suptitle("Universal Image Restoration Pipeline Results", fontsize=20, fontweight='bold', y=0.95)
    plt.tight_layout(rect=[0, 0.05, 1, 0.9])

    # 6. Save at 300 DPI (Print/Presentation Quality)
    output_filename = "presentation_graphic_300dpi.png"
    plt.savefig(output_filename, dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
    print(f"Success! Slide graphic saved as: {output_filename}")

if __name__ == "__main__":
    generate_presentation_graphic()