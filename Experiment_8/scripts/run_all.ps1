# Experiment 8 - Mixed Precision Model Training
# Run from the Experiment_8\src folder in Windows PowerShell (the scripts write results.csv next to them).
# In a second terminal, run "nvidia-smi -l 1" to watch GPU utilisation and memory while training runs.

nvidia-smi
python --version

# One-time setup (virtual environment + CUDA build of PyTorch; pick the right index URL on pytorch.org)
# python -m venv .venv
# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass     # allows Activate.ps1 in this window only
# .\.venv\Scripts\Activate.ps1
# pip install torch torchvision matplotlib --index-url https://download.pytorch.org/whl/cu132

python step0_check.py        # Step 0: PyTorch version, CUDA, GPU name and memory
python lab_common.py         # Step 1: downloads MNIST into .\data (prints nothing else)
python baseline.py           # Steps 2 and 4: FP32 at batch 32, 64, 128, 256
python amp_train.py          # Steps 3 and 4: AMP  at batch 32, 64, 128, 256
python compare.py            # Step 5: comparison table, comparison.csv, comparison.png
