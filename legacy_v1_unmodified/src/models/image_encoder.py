"""image_encoder.py — image modality encoder/decoder, small CNN."""
import torch.nn as nn


class ImageEncoder(nn.Module):
    def __init__(self, image_size: int = 32, in_channels: int = 1,
                 conv1_channels: int = 8, conv2_channels: int = 16, embedding_dim: int = 8):
        super(ImageEncoder, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(in_channels, conv1_channels, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(conv1_channels, conv2_channels, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        pooled_size = image_size // 4
        self.flatten_dim = conv2_channels * pooled_size * pooled_size
        self.fc = nn.Linear(self.flatten_dim, embedding_dim)

    def forward(self, image):
        x = self.conv_layers(image)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class ImageDecoder(nn.Module):
    def __init__(self, image_size: int = 32, out_channels: int = 1,
                 conv1_channels: int = 8, conv2_channels: int = 16, embedding_dim: int = 8):
        super(ImageDecoder, self).__init__()
        self.pooled_size = image_size // 4
        self.conv2_channels = conv2_channels
        self.flatten_dim = conv2_channels * self.pooled_size * self.pooled_size
        self.fc = nn.Linear(embedding_dim, self.flatten_dim)
        self.deconv_layers = nn.Sequential(
            nn.ConvTranspose2d(conv2_channels, conv1_channels, kernel_size=2, stride=2), nn.ReLU(),
            nn.ConvTranspose2d(conv1_channels, out_channels, kernel_size=2, stride=2), nn.Sigmoid(),
        )

    def forward(self, embedding):
        x = self.fc(embedding)
        x = x.view(-1, self.conv2_channels, self.pooled_size, self.pooled_size)
        return self.deconv_layers(x)
