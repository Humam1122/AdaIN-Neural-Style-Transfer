
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg19, VGG19_Weights

from src.adain import adaptive_instance_normalization


class VGG19Encoder(nn.Module):
    """
    Frozen pretrained VGG19 encoder up to relu4_1.

    Input: RGB image tensor in [0, 1].
    Output: Feature maps at relu1_1, relu2_1, relu3_1, relu4_1.
    """

    def __init__(self, pretrained=True):
        super().__init__()

        weights = VGG19_Weights.DEFAULT if pretrained else None
        vgg = vgg19(weights=weights)

        self.features = vgg.features[:21]

        for parameter in self.features.parameters():
            parameter.requires_grad = False

        self.features.eval()

        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )

        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def train(self, mode=True):
        super().train(False)
        self.features.eval()
        return self

    def forward(self, x):
        x = (x - self.mean) / self.std

        outputs = {}

        for index, layer in enumerate(self.features):
            x = layer(x)

            if index == 1:
                outputs["relu1_1"] = x
            elif index == 6:
                outputs["relu2_1"] = x
            elif index == 11:
                outputs["relu3_1"] = x
            elif index == 20:
                outputs["relu4_1"] = x

        return outputs


class ReflectionConv(nn.Module):
    """Convolution with reflection padding."""

    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()

        padding = kernel_size // 2

        self.block = nn.Sequential(
            nn.ReflectionPad2d(padding),
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=1,
                padding=0,
            ),
        )

    def forward(self, x):
        return self.block(x)


class AdaINDecoder(nn.Module):
    """
    Decoder that reconstructs RGB images from relu4_1 features.
    """

    def __init__(self):
        super().__init__()

        self.layers = nn.Sequential(
            ReflectionConv(512, 256),
            nn.ReLU(inplace=True),

            nn.Upsample(scale_factor=2, mode="nearest"),

            ReflectionConv(256, 256),
            nn.ReLU(inplace=True),

            ReflectionConv(256, 256),
            nn.ReLU(inplace=True),

            ReflectionConv(256, 256),
            nn.ReLU(inplace=True),

            ReflectionConv(256, 128),
            nn.ReLU(inplace=True),

            nn.Upsample(scale_factor=2, mode="nearest"),

            ReflectionConv(128, 128),
            nn.ReLU(inplace=True),

            ReflectionConv(128, 64),
            nn.ReLU(inplace=True),

            nn.Upsample(scale_factor=2, mode="nearest"),

            ReflectionConv(64, 64),
            nn.ReLU(inplace=True),

            ReflectionConv(64, 3),
        )

    def forward(self, x):
        return self.layers(x)


class AdaINStyleTransfer(nn.Module):
    """Complete AdaIN neural style transfer model."""

    def __init__(self, pretrained=True):
        super().__init__()

        self.encoder = VGG19Encoder(pretrained=pretrained)
        self.decoder = AdaINDecoder()

    def encode(self, image):
        return self.encoder(image)

    def decode(self, features):
        return self.decoder(features)

    def forward(self, content, style, alpha=1.0):
        content_features = self.encode(content)["relu4_1"]
        style_features = self.encode(style)["relu4_1"]

        target_features = adaptive_instance_normalization(
            content_features,
            style_features,
            alpha=alpha,
        )

        output = self.decode(target_features)

        output = F.interpolate(
            output,
            size=content.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        return output
