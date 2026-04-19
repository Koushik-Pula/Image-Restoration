import os
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

from models.unet_model import LightweightRestorationUNet

def pad_image(tensor, multiple=8):
    """Pads the image tensor so dimensions are divisible by the U-Net bottleneck."""
    _, _, h, w = tensor.size()
    pad_h = (multiple - (h % multiple)) % multiple
    pad_w = (multiple - (w % multiple)) % multiple
    
    # Pad: (left, right, top, bottom)
    padded_tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode='reflect')
    return padded_tensor, h, w

def run_inference(input_tif_path, output_tif_path, model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running inference on: {device}")
    
    # 1. Load the trained SOTA Model
    model = LightweightRestorationUNet().to(device)
    
    # Load weights (assuming you saved them after training)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
    else:
        raise FileNotFoundError(f"Weights not found at {model_path}. Did you run train.py?")

    # 2. Ingest the .tif file natively
    # Using PIL, which handles 8-bit and 16-bit TIFFs natively without compression loss
    print(f"Loading {input_tif_path}...")
    img = Image.open(input_tif_path).convert("RGB")
    
    # Convert to PyTorch Tensor
    transform = transforms.ToTensor()
    input_tensor = transform(img).unsqueeze(0).to(device) # Add batch dimension
    
    # 3. Dynamic Padding
    # Prevents shape mismatch crashes during the U-Net skip connections
    padded_tensor, orig_h, orig_w = pad_image(input_tensor, multiple=8)
    
    # 4. Run Restoration
    with torch.no_grad(): # Disables gradient tracking to save VRAM
        restored_padded = model(padded_tensor)
        
    # 5. Crop back to original dimensions
    restored_tensor = restored_padded[:, :, :orig_h, :orig_w]
    
    # 6. Output to .tif
    # Convert tensor back to PIL Image
    restored_img_np = restored_tensor.squeeze(0).cpu().clamp(0, 1).mul(255).byte().permute(1, 2, 0).numpy()
    restored_img = Image.fromarray(restored_img_np)
    
    # Save natively as TIFF, specifying no compression to maintain highest quality
    restored_img.save(output_tif_path, format="TIFF", compression=None)
    print(f"Restoration complete! Saved high-fidelity output to: {output_tif_path}")

if __name__ == "__main__":
    # Example usage:
    # Point these to your actual degraded .tif and where you want the clean one saved.
    INPUT_FILE = "data/test/degraded.jpeg"
    OUTPUT_FILE = "data/test/restored_output.tif"
    MODEL_WEIGHTS = "restoration_model_ep30.pth" # Update to your latest trained epoch
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    
    run_inference(INPUT_FILE, OUTPUT_FILE, MODEL_WEIGHTS)