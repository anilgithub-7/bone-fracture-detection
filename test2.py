import os

cuda_path = "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.3"

# Check if cuDNN files exist
files_to_check = [
    os.path.join(cuda_path, "bin", "cudnn64_8.dll"),
    os.path.join(cuda_path, "include", "cudnn.h"),
    os.path.join(cuda_path, "lib", "x64", "cudnn.lib")
]

print("Checking cuDNN installation:")
for file_path in files_to_check:
    if os.path.exists(file_path):
        print(f"✅ {os.path.basename(file_path)} found")
    else:
        print(f"❌ {os.path.basename(file_path)} missing")