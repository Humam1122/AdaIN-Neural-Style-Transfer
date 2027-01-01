
import torch


def calc_mean_std(features: torch.Tensor, eps: float = 1e-5):
    """
    Calculate channel-wise mean and standard deviation.

    Input shape:  [B, C, H, W]
    Output shape: [B, C, 1, 1]
    """
    if features.ndim != 4:
        raise ValueError("Expected a 4D tensor: [B, C, H, W]")

    batch, channels = features.shape[:2]
    flattened = features.reshape(batch, channels, -1)

    mean = flattened.mean(dim=2).view(batch, channels, 1, 1)
    variance = flattened.var(dim=2, unbiased=False).view(
        batch, channels, 1, 1
    )

    std = torch.sqrt(variance + eps)

    return mean, std


def adaptive_instance_normalization(
    content_features: torch.Tensor,
    style_features: torch.Tensor,
    alpha: float = 1.0,
    eps: float = 1e-5,
):
    """
    Transfer style statistics to content features.

    alpha = 1.0: full style transfer
    alpha = 0.0: original content features
    """
    if content_features.shape[:2] != style_features.shape[:2]:
        raise ValueError(
            "Content and style must have matching batch and channel dimensions."
        )

    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0.0 and 1.0")

    content_mean, content_std = calc_mean_std(content_features, eps)
    style_mean, style_std = calc_mean_std(style_features, eps)

    normalized_content = (
        content_features - content_mean
    ) / content_std

    transferred = (
        normalized_content * style_std
    ) + style_mean

    return alpha * transferred + (1.0 - alpha) * content_features
