from setuptools import find_packages, setup

setup(
    name="mumis-iclr2026",
    version="0.1.0",
    description="Machine unlearning (ICLR 2026 code release)",
    packages=find_packages(include=["unlearn_alg", "unlearn_alg.*"]),
    python_requires=">=3.8",
    install_requires=[
        "torch>=1.12",
        "torchvision>=0.13",
        "numpy>=1.21",
        "pandas>=1.3",
        "tqdm>=4.62",
        "Pillow>=8.0",
        "scikit-learn>=1.0",
    ],
)
