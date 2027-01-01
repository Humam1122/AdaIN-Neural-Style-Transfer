
from pathlib import Path
import sys
import tkinter as tk
from tkinter import filedialog

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.inference import AdaINInference


def select_image(title):
    root = tk.Tk()
    root.withdraw()

    path = filedialog.askopenfilename(
        title=title,
        filetypes=[
            ("Image files", "*.png *.jpg *.jpeg *.webp *.bmp"),
            ("All files", "*.*")
        ]
    )

    root.destroy()

    if not path:
        raise SystemExit("No image selected. Test cancelled.")

    return path


def main():
    print("=" * 50)
    print("AdaIN Neural Style Transfer - Inference Test")
    print("=" * 50)

    print("\nSelect your CONTENT image.")
    content_path = select_image("Select Content Image")

    print("Select your STYLE image.")
    style_path = select_image("Select Style Image")

    print("\nLoading trained model...")

    model = AdaINInference()

    output_dir = PROJECT_ROOT / "outputs" / "inference_test"
    output_dir.mkdir(parents=True, exist_ok=True)

    for alpha in [0.5, 0.7, 1.0]:
        print(f"\nGenerating image with alpha = {alpha}...")

        result = model.generate(
            content_image=content_path,
            style_image=style_path,
            alpha=alpha
        )

        output_path = output_dir / f"result_alpha_{alpha}.png"
        result.save(output_path)

        print(f"Saved: {output_path}")

    print("\n" + "=" * 50)
    print("ALL INFERENCE TESTS COMPLETED SUCCESSFULLY")
    print(f"Results folder: {output_dir}")
    print("=" * 50)


if __name__ == "__main__":
    main()
