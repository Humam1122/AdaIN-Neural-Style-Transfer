
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model import AdaINStyleTransfer
from src.adain import adaptive_instance_normalization
from src.losses import total_loss
from config import DEVICE


def main():
    print("=" * 60)
    print("       AdaIN Architecture Test")
    print("=" * 60)

    device = torch.device(DEVICE)
    print(f"Device: {device}")

    print("\n1. Creating model...")
    model = AdaINStyleTransfer(pretrained=True).to(device)

    print("Model created successfully.")

    # Small test images to keep CPU memory usage reasonable.
    content = torch.rand(1, 3, 128, 128, device=device)
    style = torch.rand(1, 3, 128, 128, device=device)

    print("\n2. Extracting VGG features...")

    content_features = model.encode(content)
    style_features = model.encode(style)

    for name, feature in content_features.items():
        print(f"{name}: {tuple(feature.shape)}")

    print("\n3. Applying AdaIN...")

    target_features = adaptive_instance_normalization(
        content_features["relu4_1"],
        style_features["relu4_1"],
        alpha=1.0,
    )

    print(f"AdaIN output: {tuple(target_features.shape)}")

    print("\n4. Running decoder...")

    generated = model.decode(target_features)

    generated = F.interpolate(
        generated,
        size=content.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )

    print(f"Generated image: {tuple(generated.shape)}")

    assert generated.shape == content.shape, (
        "Generated image dimensions do not match the content image."
    )

    print("\n5. Calculating losses...")

    generated_features = model.encode(generated)

    loss, c_loss, s_loss = total_loss(
        generated_features,
        target_features,
        style_features,
        style_weight=10.0,
    )

    print(f"Content loss: {c_loss.item():.6f}")
    print(f"Style loss:   {s_loss.item():.6f}")
    print(f"Total loss:   {loss.item():.6f}")

    print("\n6. Testing backpropagation...")

    model.zero_grad(set_to_none=True)
    loss.backward()

    gradients_exist = any(
        parameter.grad is not None
        for parameter in model.decoder.parameters()
    )

    assert gradients_exist, "Decoder gradients were not created."

    encoder_has_gradients = any(
        parameter.grad is not None
        for parameter in model.encoder.parameters()
    )

    assert not encoder_has_gradients, (
        "Frozen encoder unexpectedly received parameter gradients."
    )

    print("Decoder gradients: OK")
    print("Encoder frozen: OK")

    print("\n" + "=" * 60)
    print("ALL ARCHITECTURE TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
