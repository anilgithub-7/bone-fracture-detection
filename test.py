import os
import tensorflow as tf

# Enable all CUDA logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '0'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

print("=== TensorFlow GPU Diagnostic ===")
print(f"TensorFlow version: {tf.__version__}")
print(f"Built with CUDA: {tf.test.is_built_with_cuda()}")

# Check CUDA build info
try:
    build_info = tf.sysconfig.get_build_info()
    print(f"CUDA version: {build_info.get('cuda_version', 'Not found')}")
    print(f"cuDNN version: {build_info.get('cudnn_version', 'Not found')}")
except:
    print("Build info not available")

# List physical devices
print(f"Physical devices: {tf.config.list_physical_devices()}")
print(f"GPU devices: {tf.config.list_physical_devices('GPU')}")

# Test GPU availability
if tf.test.is_gpu_available():
    print("✅ GPU is available via tf.test.is_gpu_available()")
else:
    print("❌ GPU not available via tf.test.is_gpu_available()")

# Check if we can create a GPU context
try:
    with tf.device('/GPU:0'):
        a = tf.constant([1.0, 2.0, 3.0])
        print(f"✅ GPU computation works: {a}")
except Exception as e:
    print(f"❌ GPU computation failed: {e}")