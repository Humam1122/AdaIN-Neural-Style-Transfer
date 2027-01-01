# AdaIN Neural Style Transfer

A deep learning application implementing Neural Style Transfer
using Adaptive Instance Normalization (AdaIN).

## Architecture

- Encoder: Pretrained VGG19
- Style transfer: Adaptive Instance Normalization
- Decoder: Custom trained convolutional neural network
- Framework: PyTorch
- Interface: Gradio

## Development

Training will be performed using Google Colab GPU.
The trained decoder will be used for public web deployment.

## Installation

Create a virtual environment and install requirements:

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt

## Run

    python app.py

## Status

Phase 1: Environment and project foundation.
