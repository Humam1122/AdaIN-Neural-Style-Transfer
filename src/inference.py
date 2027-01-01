
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import transforms

from src.model import AdaINStyleTransfer
from src.adain import adaptive_instance_normalization


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "adain_decoder_balanced.pth"

IMAGE_SIZE = 256


class AdaINInference:
    def __init__(self, checkpoint_path=CHECKPOINT_PATH):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = AdaINStyleTransfer().to(self.device)

        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found: {checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=True
        )

        self.model.decoder.load_state_dict(
            checkpoint["decoder_state_dict"]
        )

        self.model.eval()

        self.transform = transforms.ToTensor()

        print(f"AdaIN model loaded successfully on {self.device}")

    def preprocess(self, image):
        if isinstance(image, (str, Path)):
            image = Image.open(image)

        image = ImageOps.exif_transpose(image).convert("RGB")

        width, height = image.size
        side = min(width, height)

        left = (width - side) // 2
        top = (height - side) // 2

        image = image.crop(
            (left, top, left + side, top + side)
        )

        image = image.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.LANCZOS
        )

        tensor = self.transform(image).unsqueeze(0)

        return tensor.to(self.device)

    @torch.inference_mode()
    def generate(self, content_image, style_image, alpha=1.0):
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("Alpha must be between 0 and 1.")

        content = self.preprocess(content_image)
        style = self.preprocess(style_image)

        content_features = self.model.encode(content)
        style_features = self.model.encode(style)

        target_features = adaptive_instance_normalization(
            content_features["relu4_1"],
            style_features["relu4_1"],
            alpha=alpha
        )

        generated = self.model.decode(target_features)

        generated = F.interpolate(
            generated,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False
        )

        generated = generated.clamp(0.0, 1.0)

        output = generated.squeeze(0).cpu()

        return transforms.ToPILImage()(output)
