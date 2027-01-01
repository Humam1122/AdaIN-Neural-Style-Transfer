
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import AdaINDataset
from src.model import AdaINStyleTransfer
from src.adain import adaptive_instance_normalization
from src.losses import total_loss


def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(
    path,
    model,
    optimizer,
    epoch,
    best_loss,
    history,
):
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "epoch": epoch,
            "decoder_state_dict": model.decoder.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_loss": best_loss,
            "history": history,
        },
        path,
    )


def load_checkpoint(path, model, optimizer, device):
    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False,
    )

    model.decoder.load_state_dict(
        checkpoint["decoder_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    start_epoch = checkpoint["epoch"] + 1
    best_loss = checkpoint["best_loss"]
    history = checkpoint.get("history", [])

    print(f"Resuming from epoch {start_epoch}")

    return start_epoch, best_loss, history


def save_preview(model, content, style, output_path, device):
    model.eval()

    with torch.no_grad():
        content = content[:1].to(device)
        style = style[:1].to(device)

        generated = model(
            content,
            style,
            alpha=1.0,
        )

        generated = generated.clamp(0, 1)

        comparison = torch.cat(
            [content, style, generated],
            dim=0,
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)

        save_image(
            comparison,
            output_path,
            nrow=3,
        )

    model.train()


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is not available. "
            "In Google Colab, select Runtime > Change runtime type > GPU."
        )

    set_seed(args.seed)

    device = torch.device("cuda")

    torch.backends.cudnn.benchmark = True

    print("=" * 65)
    print("              AdaIN MODEL TRAINING")
    print("=" * 65)

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Image size: {args.image_size}")
    print(f"Learning rate: {args.learning_rate}")

    # ---------------------------------------------------------
    # 1. Dataset
    # ---------------------------------------------------------

    print("\n[1/5] Loading datasets...")

    dataset = AdaINDataset(
        content_dir=args.content_dir,
        style_dir=args.style_dir,
        image_size=args.image_size,
        resize_size=args.resize_size,
    )

    if len(dataset) < 1:
        raise RuntimeError("The content dataset is empty.")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=args.workers > 0,
    )

    print(f"Training batches per epoch: {len(loader)}")

    # ---------------------------------------------------------
    # 2. Model
    # ---------------------------------------------------------

    print("\n[2/5] Loading AdaIN model...")

    model = AdaINStyleTransfer(
        pretrained=True
    ).to(device)

    # Only decoder parameters are trainable.
    optimizer = torch.optim.Adam(
        model.decoder.parameters(),
        lr=args.learning_rate,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=args.mixed_precision,
    )

    # ---------------------------------------------------------
    # 3. Checkpoint configuration
    # ---------------------------------------------------------

    output_dir = Path(args.output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    preview_dir = output_dir / "previews"

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    latest_checkpoint = checkpoint_dir / "latest.pth"
    best_checkpoint = checkpoint_dir / "best.pth"

    start_epoch = 1
    best_loss = float("inf")
    history = []

    if args.resume and latest_checkpoint.exists():
        print("\nResuming previous training...")

        start_epoch, best_loss, history = load_checkpoint(
            latest_checkpoint,
            model,
            optimizer,
            device,
        )

    # ---------------------------------------------------------
    # 4. Training
    # ---------------------------------------------------------

    print("\n[3/5] Starting training...")

    for epoch in range(start_epoch, args.epochs + 1):

        model.train()

        running_total = 0.0
        running_content = 0.0
        running_style = 0.0

        epoch_start = time.time()

        progress = tqdm(
            loader,
            desc=f"Epoch {epoch}/{args.epochs}",
            leave=True,
        )

        preview_content = None
        preview_style = None

        for batch_index, (content, style) in enumerate(progress):

            content = content.to(
                device,
                non_blocking=True,
            )

            style = style.to(
                device,
                non_blocking=True,
            )

            if preview_content is None:
                preview_content = content[:1].detach().clone()
                preview_style = style[:1].detach().clone()

            optimizer.zero_grad(set_to_none=True)

            # -------------------------------------------------
            # Extract frozen VGG features and AdaIN target.
            # -------------------------------------------------

            with torch.no_grad():
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=args.mixed_precision,
                ):
                    content_features = model.encode(content)
                    style_features = model.encode(style)

                    target_features = adaptive_instance_normalization(
                        content_features["relu4_1"],
                        style_features["relu4_1"],
                        alpha=1.0,
                    )

            # -------------------------------------------------
            # Decoder forward pass and perceptual losses.
            # -------------------------------------------------

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=args.mixed_precision,
            ):
                generated = model.decode(target_features)

                generated_features = model.encode(generated)

                loss, c_loss, s_loss = total_loss(
                    generated_features,
                    target_features,
                    style_features,
                    style_weight=args.style_weight,
                )

            # -------------------------------------------------
            # Backpropagation.
            # -------------------------------------------------

            scaler.scale(loss).backward()

            scaler.step(optimizer)
            scaler.update()

            running_total += loss.item()
            running_content += c_loss.item()
            running_style += s_loss.item()

            progress.set_postfix({
                "total": f"{loss.item():.4f}",
                "content": f"{c_loss.item():.4f}",
                "style": f"{s_loss.item():.4f}",
            })

        # -----------------------------------------------------
        # Epoch statistics.
        # -----------------------------------------------------

        batches = len(loader)

        avg_total = running_total / batches
        avg_content = running_content / batches
        avg_style = running_style / batches

        epoch_time = time.time() - epoch_start

        epoch_record = {
            "epoch": epoch,
            "total_loss": avg_total,
            "content_loss": avg_content,
            "style_loss": avg_style,
            "seconds": epoch_time,
        }

        history.append(epoch_record)

        print("\nEpoch results:")
        print(f"Total loss:   {avg_total:.6f}")
        print(f"Content loss: {avg_content:.6f}")
        print(f"Style loss:   {avg_style:.6f}")
        print(f"Time:         {epoch_time / 60:.2f} minutes")

        # -----------------------------------------------------
        # Save latest checkpoint.
        # -----------------------------------------------------

        save_checkpoint(
            latest_checkpoint,
            model,
            optimizer,
            epoch,
            best_loss,
            history,
        )

        # -----------------------------------------------------
        # Save best checkpoint.
        # -----------------------------------------------------

        if avg_total < best_loss:
            best_loss = avg_total

            save_checkpoint(
                best_checkpoint,
                model,
                optimizer,
                epoch,
                best_loss,
                history,
            )

            print("New best checkpoint saved.")

        # -----------------------------------------------------
        # Save visual preview.
        # -----------------------------------------------------

        if preview_content is not None:
            preview_path = preview_dir / f"epoch_{epoch:03d}.png"

            save_preview(
                model,
                preview_content,
                preview_style,
                preview_path,
                device,
            )

            print(f"Preview saved: {preview_path}")

        # Save training history.
        history_path = output_dir / "training_history.json"

        with open(history_path, "w", encoding="utf-8") as file:
            json.dump(history, file, indent=4)

        print("-" * 65)

    # ---------------------------------------------------------
    # 5. Final results
    # ---------------------------------------------------------

    print("\n[5/5] Training completed.")

    print(f"Best loss: {best_loss:.6f}")
    print(f"Best checkpoint: {best_checkpoint}")
    print(f"Latest checkpoint: {latest_checkpoint}")
    print(f"Training history: {output_dir / 'training_history.json'}")

    print("\n" + "=" * 65)
    print("                 TRAINING FINISHED")
    print("=" * 65)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the AdaIN neural style transfer decoder."
    )

    parser.add_argument(
        "--content-dir",
        type=str,
        default="datasets/content",
    )

    parser.add_argument(
        "--style-dir",
        type=str,
        default="datasets/style",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="training_output",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--image-size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--resize-size",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--style-weight",
        type=float,
        default=10.0,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    parser.add_argument(
        "--mixed-precision",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    train(arguments)
