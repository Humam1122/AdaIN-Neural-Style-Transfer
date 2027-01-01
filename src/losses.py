
import torch
import torch.nn.functional as F

from src.adain import calc_mean_std


STYLE_LAYERS = [
    "relu1_1",
    "relu2_1",
    "relu3_1",
    "relu4_1",
]


def content_loss(generated_features, target_features):
    return F.mse_loss(generated_features, target_features)


def style_loss(generated_features, style_features):
    total_loss = 0.0

    for layer in STYLE_LAYERS:
        generated_mean, generated_std = calc_mean_std(
            generated_features[layer]
        )

        style_mean, style_std = calc_mean_std(
            style_features[layer]
        )

        mean_loss = F.mse_loss(generated_mean, style_mean)
        std_loss = F.mse_loss(generated_std, style_std)

        total_loss = total_loss + mean_loss + std_loss

    return total_loss


def total_loss(
    generated_features,
    target_features,
    style_features,
    style_weight=10.0,
):
    c_loss = content_loss(
        generated_features["relu4_1"],
        target_features,
    )

    s_loss = style_loss(
        generated_features,
        style_features,
    )

    combined = c_loss + style_weight * s_loss

    return combined, c_loss, s_loss
