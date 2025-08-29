# Bone Fracture Detection with TensorFlow

This project uses deep learning (TensorFlow/Keras) to detect bone fractures from medical images. It includes scripts for model training, evaluation, and GPU diagnostics.

## Project Structure

- `app.py` — Main application (if applicable)
- `train_model.py` — Model training script
- `test.py` — GPU/CPU diagnostic and TensorFlow environment check
- `dataset.py` — Dataset loading and preprocessing
- `requirements.txt` — Python dependencies
- `*.keras`, `*.h5` — Saved Keras models
- `augmented_train_data/` — Augmented training images
- `hemg_images/` — Original images
- `*.csv` — Training and test dataset splits
- `*.png` — Training history and data distribution plots

## Setup Instructions

### 1. Install Python 3.11.x
- Download from [python.org](https://www.python.org/downloads/release/python-3110/)
- Add Python to PATH during installation

### 2. Create and Activate a Virtual Environment
```powershell
py -3.11 -m venv venv
.\venv\Scripts\activate
```

### 3. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 4. (Optional) Setup Conda Environment
```powershell
conda create -n tfenv python=3.11
conda activate tfenv
pip install -r requirements.txt
```

### 5. Install CUDA and cuDNN for GPU Support
- [CUDA Toolkit 11.8](https://developer.nvidia.com/cuda-11-8-0-download-archive)
- [cuDNN 8.6](https://developer.nvidia.com/rdp/cudnn-archive)
- Ensure your NVIDIA drivers are up to date

### 6. Run GPU Diagnostic
```powershell
python test.py
```

## Training the Model
```powershell
python train_model.py
```

## Testing and Evaluation
- Use `test.py` to check TensorFlow and GPU setup
- Use your own evaluation scripts or notebooks for model inference

## Notes
- Ensure your hardware supports GPU acceleration (NVIDIA GPU required)
- Adjust paths and filenames as needed for your dataset

## License
This project is for educational and research purposes.
