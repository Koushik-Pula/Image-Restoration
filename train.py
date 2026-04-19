import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

# Import your custom modules
from utils.dataset import DynamicRestorationDataset
from models.unet_model import LightweightRestorationUNet

def train_model():
    # 1. Setup Device & Hyperparameters
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")
    
    epochs = 30
    batch_size = 16
    learning_rate = 2e-4
    
    # 2. Initialize Data
    # IMPORTANT: Update this path to where you extracted DIV2K_train_HR
    dataset = DynamicRestorationDataset(clean_dir="data/DIV2K_train_HR", patch_size=256)
    
    # Optimized DataLoader: num_workers and pin_memory drastically speed up GPU data transfer
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=4, 
        pin_memory=True
    )
    
    # 3. Initialize Model, Loss, and Optimizer
    model = LightweightRestorationUNet().to(device)
    
    # Pro-tip: L1 Loss (Mean Absolute Error) is preferred over MSE for image restoration
    # because MSE tends to over-smooth edges, resulting in blurrier outputs.
    criterion = nn.L1Loss() 
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
    
    # 4. Initialize the Mixed Precision Scaler
    scaler = GradScaler()
    
    # 5. The Training Loop
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        
        for degraded_imgs, clean_imgs in progress_bar:
            # non_blocking=True allows asynchronous data transfer to the GPU
            degraded_imgs = degraded_imgs.to(device, non_blocking=True)
            clean_imgs = clean_imgs.to(device, non_blocking=True)
            
            optimizer.zero_grad()
            
            # --- MIXED PRECISION BLOCK ---
            # Forward pass runs in 16-bit (fp16) to save VRAM and boost speed
            with autocast():
                outputs = model(degraded_imgs)
                loss = criterion(outputs, clean_imgs)
            
            # Backward pass runs scaled to prevent gradient underflow in 16-bit
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            # -----------------------------
            
            running_loss += loss.item()
            progress_bar.set_postfix(loss=loss.item())
            
        epoch_loss = running_loss / len(dataloader)
        print(f"Epoch [{epoch+1}/{epochs}] Completed | Average Loss: {epoch_loss:.4f}")
        
        # Save a checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            checkpoint_path = f"restoration_model_ep{epoch+1}.pth"
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Saved checkpoint: {checkpoint_path}")

if __name__ == "__main__":
    train_model()