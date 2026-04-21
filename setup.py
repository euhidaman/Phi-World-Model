from setuptools import setup, find_packages

setup(
    name="phi_world_model",
    version="0.1.0",
    description="MOSAIC-WM: Modular Object-Superposition Amplitude Integrated Composition World Model",
    author="Phi-World-Model Team",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.3.0",
        "torchvision>=0.18.0",
        "torchaudio>=2.3.0",
        "timm>=1.0.0",
        "transformers>=4.40.0",
        "decord>=0.6.0",
        "opencv-python>=4.9.0",
        "gradio>=4.20.0",
        "wandb>=0.17.0",
        "scipy>=1.13.0",
        "numpy>=1.26.0",
        "matplotlib>=3.8.0",
        "Pillow>=10.0.0",
        "tqdm>=4.66.0",
        "einops>=0.8.0",
    ],
    entry_points={
        "console_scripts": [
            "phi-infer=phi_world_model.inference.infer:main",
            "phi-demo=phi_world_model.inference.demo:main",
            "phi-download=phi_world_model.data.download:main",
        ]
    },
)
