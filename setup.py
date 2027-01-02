"""Package setup for diarizers v2.0.0."""

from setuptools import find_packages
from setuptools import setup

with open("README.md", "r", encoding="utf-8") as fh:
  LONG_DESCRIPTION = fh.read()

INSTALL_REQUIRES = [
    "numpy>=1.22.0",
    "scipy>=1.8.0",
    "spectralcluster>=1.1.0",
    "soundfile>=0.12.0",
    "safetensors>=0.4.0",
    "torch>=2.0.0",
    "transformers>=4.40.0",
    "huggingface-hub>=0.20.0",
]

EXTRAS_REQUIRE = {
    "fast-asr": [
        "faster-whisper>=1.1.0",
    ],
    "align": [
        "qwen-asr>=0.0.6",
    ],
    "audio": [
        "scikit-learn>=1.2.0",
        "av>=12.0.0",
    ],
    "onnx": [
        "onnxruntime>=1.16.0",
    ],
    "llm": [
        "llama-cpp-python>=0.2.80",
    ],
    "gpu-quant": [
        "bitsandbytes>=0.43.0",
        "accelerate>=0.30.0",
    ],
    "train": [
        "transformers>=5.0.0",
        "peft>=0.10.0",
        "trl>=0.8.0",
        "datasets>=2.16.0",
        "accelerate>=0.30.0",
    ],
    "all": [
        "faster-whisper>=1.1.0",
        "qwen-asr>=0.0.6",
        "llama-cpp-python>=0.2.80",
        "onnxruntime>=1.16.0",
        "scikit-learn>=1.2.0",
        "av>=12.0.0",
    ],
    "dev": [
        "pytest>=7.0.0",
        "pytest-cov>=4.0.0",
        "coverage>=7.0.0",
        "flake8>=6.0.0",
        "build>=1.0.0",
        "twine>=5.0.0",
    ],
}

setup(
    name="diarizers",
    version="2.0.0",
    description=(
        "100% Apache-2.0 Open-Source ASR, FlaxSegment, Turn-to-Diarize, "
        "Streaming Diarization, and DiarizationLM Pipeline"
    ),
    long_description=LONG_DESCRIPTION,
    long_description_content_type="text/markdown",
    keywords=(
        "speech recognition, speaker diarization, flaxsegment, "
        "turn-to-diarize, scdloss, streaming diarization, forced alignment, "
        "diarizationlm, der, jer, wder, whisper, faster-whisper, whisperx"
    ),
    license="Apache-2.0",
    author="Kamil Akesbi, Quan Wang, Sanchit Gandhi",
    url="https://github.com/diarizers-community/diarizers",
    package_dir={"": "src"},
    packages=find_packages("src"),
    include_package_data=True,
    python_requires=">=3.9.0",
    install_requires=INSTALL_REQUIRES,
    extras_require=EXTRAS_REQUIRE,
    entry_points={
        "console_scripts": [
            "diarizers=diarizers.cli:main",
        ],
    },
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Developers",
        "Intended Audience :: Education",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: Apache Software License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Topic :: Multimedia :: Sound/Audio :: Speech",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
