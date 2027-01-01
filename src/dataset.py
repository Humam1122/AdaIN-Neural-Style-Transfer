
import random
from pathlib import Path

from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision import transforms


ImageFile.LOAD_TRUNCATED_IMAGES = True

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
}


def find_images(directory):
    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(
            f"Dataset directory does not exist: {directory}"
        )

    return sorted(
        path for path in directory.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


class AdaINDataset(Dataset):
    def __init__(
        self,
        content_dir,
        style_dir,
        image_size=256,
        resize_size=512,
    ):
        self.content_paths = find_images(content_dir)
        self.style_paths = find_images(style_dir)

        if not self.content_paths:
            raise RuntimeError(
                f"No content images found in {content_dir}"
            )

        if not self.style_paths:
            raise RuntimeError(
                f"No style images found in {style_dir}"
            )

        self.transform = transforms.Compose([
            transforms.Resize(
                resize_size,
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.RandomCrop(image_size),
            transforms.ToTensor(),
        ])

        print(f"Content images: {len(self.content_paths):,}")
        print(f"Style images:   {len(self.style_paths):,}")

    def __len__(self):
        return len(self.content_paths)

    def load_image(self, path):
        with Image.open(path) as image:
            image = image.convert("RGB")
            return self.transform(image)

    def __getitem__(self, index):
        content_path = self.content_paths[index]

        # Randomly sample a style image independently.
        style_path = random.choice(self.style_paths)

        try:
            content = self.load_image(content_path)
            style = self.load_image(style_path)

        except Exception as error:
            raise RuntimeError(
                f"Could not load dataset image: {error}"
            ) from error

        return content, style
