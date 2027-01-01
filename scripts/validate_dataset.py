
from pathlib import Path
from PIL import Image

from config import CONTENT_DIR, STYLE_DIR

SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp"
}


def validate_folder(folder):
    folder = Path(folder)

    print(f"\nChecking: {folder}")

    if not folder.exists():
        print("ERROR: Folder does not exist.")
        return 0, 0

    files = [
        path for path in folder.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    valid = 0
    invalid = 0

    for path in files:
        try:
            with Image.open(path) as image:
                image.verify()
            valid += 1

        except Exception:
            invalid += 1
            print(f"Invalid image: {path}")

    print(f"Total images: {len(files)}")
    print(f"Valid images: {valid}")
    print(f"Invalid images: {invalid}")

    return valid, invalid


if __name__ == "__main__":
    print("=" * 55)
    print("       AdaIN Dataset Validation")
    print("=" * 55)

    content_valid, content_invalid = validate_folder(CONTENT_DIR)
    style_valid, style_invalid = validate_folder(STYLE_DIR)

    print("\n" + "=" * 55)
    print("SUMMARY")
    print("=" * 55)

    print(f"Content valid: {content_valid}")
    print(f"Style valid:   {style_valid}")

    if content_valid > 0 and style_valid > 0:
        print("\nDataset folders contain usable images.")
    else:
        print("\nDataset folders need images before training.")

    print("=" * 55)
