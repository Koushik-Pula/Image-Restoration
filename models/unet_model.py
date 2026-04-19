import torch
import torch.nn as nn

class DoubleConv(nn.Module):
    """(Conv2D -> BatchNorm -> ReLU) * 2"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class LightweightRestorationUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=3):
        super().__init__()
        
        # 1. ENCODER (Downsampling)
        # Extracts features and understands the noise/blur
        self.down1 = DoubleConv(in_channels, 32)
        self.pool1 = nn.MaxPool2d(2)
        
        self.down2 = DoubleConv(32, 64)
        self.pool2 = nn.MaxPool2d(2)
        
        self.down3 = DoubleConv(64, 128)
        self.pool3 = nn.MaxPool2d(2)
        
        # 2. BOTTLENECK
        # The lowest resolution, deepest feature representation
        self.bottleneck = DoubleConv(128, 256)
        
        # 3. DECODER (Upsampling)
        # Reconstructs the clean image
        self.up1 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv_up1 = DoubleConv(256, 128) # 128 (upsampled) + 128 (skip) = 256
        
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv_up2 = DoubleConv(128, 64)
        
        self.up3 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.conv_up3 = DoubleConv(64, 32)
        
        # Final output mapping to RGB channels
        self.final_conv = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, x):
        # Encoder Pass
        d1 = self.down1(x)
        p1 = self.pool1(d1)
        
        d2 = self.down2(p1)
        p2 = self.pool2(d2)
        
        d3 = self.down3(p2)
        p3 = self.pool3(d3)
        
        # Bottleneck
        b = self.bottleneck(p3)
        
        # Decoder Pass with Skip Connections
        # Skip connections pass the sharp, un-pooled edges directly to the decoder
        u1 = self.up1(b)
        u1 = torch.cat([u1, d3], dim=1)
        c1 = self.conv_up1(u1)
        
        u2 = self.up2(c1)
        u2 = torch.cat([u2, d2], dim=1)
        c2 = self.conv_up2(u2)
        
        u3 = self.up3(c2)
        u3 = torch.cat([u3, d1], dim=1)
        c3 = self.conv_up3(u3)
        
        # We use Sigmoid because our dataset pixels are normalized between 0 and 1
        return torch.sigmoid(self.final_conv(c3))

# --- Quick Test ---
if __name__ == "__main__":
    # Simulating a batch of 16 images, 3 channels (RGB), 256x256 resolution
    dummy_input = torch.randn(16, 3, 256, 256)
    model = LightweightRestorationUNet()
    output = model(dummy_input)
    
    print(f"Model Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")