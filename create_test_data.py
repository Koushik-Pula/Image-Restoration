import os
import torch
import torchvision.transforms as transforms
from PIL import Image

def create_test_images():
    # 1. Setup paths
    source_dir = "data/DIV2K_train_HR"
    test_dir = "data/test"
    os.makedirs(test_dir, exist_ok=True)
    
    # 2. Grab the first image in your dataset
    image_files = [f for f in os.listdir(source_dir) if f.endswith(('.png', '.jpg'))]
    if not image_files:
        raise FileNotFoundError("Could not find any images in data/DIV2K_train_HR")
    
    source_image_path = os.path.join(source_dir, image_files[0])
    print(f"Using {image_files[0]} as the test subject...")

    # 3. Load and crop to a standard size for testing (512x512)
    img = Image.open(source_image_path).convert("RGB")
    transform_crop = transforms.CenterCrop(512)
    clean_img = transform_crop(img)
    
    # Save Ground Truth
    clean_path = os.path.join(test_dir, "ground_truth.tif")
    clean_img.save(clean_path, format="TIFF", compression=None)
    
    # 4. Synthetically Degrade the Image (Blur + Noise)
    tensor_img = transforms.ToTensor()(clean_img)
    
    # Apply Blur
    blurred = transforms.GaussianBlur(kernel_size=5, sigma=1.5)(tensor_img)
    
    # Apply Noise
    noise = torch.randn_like(blurred) * 0.15
    noisy_tensor = torch.clamp(blurred + noise, 0., 1.)
    
    # Save Degraded Sample
    degraded_img = transforms.ToPILImage()(noisy_tensor)
    degraded_path = os.path.join(test_dir, "degraded_sample.tif")
    degraded_img.save(degraded_path, format="TIFF", compression=None)
    
    print(f"Success! Created test images in {test_dir}/")

if __name__ == "__main__":
    create_test_images()