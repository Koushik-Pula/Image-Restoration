import os
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class DynamicRestorationDataset(Dataset):
    def __init__(self, clean_dir, patch_size=256):
        self.clean_dir = clean_dir
        self.image_filenames = [f for f in os.listdir(clean_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
        
        # 1. Base transform: Crop a random 256x256 patch from the high-res image
        self.crop_transform = transforms.Compose([
            transforms.RandomCrop(patch_size),
            transforms.RandomHorizontalFlip(), # Free data augmentation
            transforms.ToTensor()
        ])
        
        # 2. Degradation transform: Randomly blur the image
        self.blur_transform = transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))

    def __len__(self):
        return len(self.image_filenames)

    def add_noise(self, tensor):
        # Inject random Gaussian noise to simulate camera sensor noise
        noise_factor = torch.rand(1).item() * 0.15 # Max 15% noise
        noise = torch.randn_like(tensor) * noise_factor
        noisy_tensor = tensor + noise
        return torch.clamp(noisy_tensor, 0., 1.) # Ensure pixels stay valid between 0 and 1

    def __getitem__(self, idx):
        img_path = os.path.join(self.clean_dir, self.image_filenames[idx])
        
        # Load the high quality image
        clean_img = Image.open(img_path).convert("RGB")
        
        # Crop it to 256x256 and convert to a tensor (Ground Truth)
        clean_tensor = self.crop_transform(clean_img)
        
        # Apply synthetic degradations (Blur -> Noise)
        degraded_tensor = self.blur_transform(clean_tensor)
        degraded_tensor = self.add_noise(degraded_tensor)

        return degraded_tensor, clean_tensor

# --- Quick Test to verify it works ---
if __name__ == "__main__":
    # Point this to your downloaded DIV2K_train_HR folder
    dataset = DynamicRestorationDataset(clean_dir="path/to/DIV2K_train_HR")
    degraded, clean = dataset[0]
    print(f"Degraded shape: {degraded.shape}, Clean shape: {clean.shape}")
    print("Data loader is ready!")