import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetV2M
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import StratifiedKFold
from tensorflow.keras.optimizers.schedules import CosineDecay
import cv2


def configure_gpu():
    """Configure GPU settings for optimal training with proper TensorFlow API"""
    print("Configuring GPU settings...")
    
    # Disable XLA to avoid libdevice issues
    os.environ['TF_XLA_FLAGS'] = '--tf_xla_enable_xla_devices=false'
    
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
                print(f"GPU memory growth enabled for {gpu}")
            
            print(f"Found {len(gpus)} GPU(s)")
            try:
                policy = tf.keras.mixed_precision.Policy('mixed_float16')
                tf.keras.mixed_precision.set_global_policy(policy)
                print("Mixed precision enabled")
                return True, True
            except Exception as e:
                print(f"Mixed precision not available: {e}")
                print("Using float32 precision")
                return True, False
                
        except RuntimeError as e:
            print(f"GPU configuration error: {e}")
            return False, False
    else:
        print("No GPU found. Training will use CPU (much slower)")
        return False, False

def build_improved_model_v2(input_shape=(384, 384, 3), use_mixed_precision=False):
    """Enhanced model architecture with attention mechanisms and better regularization"""
    base_model = tf.keras.applications.EfficientNetV2M(
        include_top=False,
        weights='imagenet',
        input_shape=input_shape,
        pooling=None
    )
    base_model.trainable = False
    inputs = tf.keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    gap = layers.GlobalAveragePooling2D()(x)
    gmp = layers.GlobalMaxPooling2D()(x)
    attention = layers.Dense(x.shape[-1] // 8, activation='relu')(gap)
    attention = layers.Dense(x.shape[-1], activation='sigmoid')(attention)
    attended_features = layers.Multiply()([gmp, attention])
    combined = layers.Concatenate()([gap, attended_features])
    x = layers.Dense(1024, activation='relu')(combined)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation='sigmoid', dtype='float32')(x)
    
    model = tf.keras.Model(inputs, outputs)
    initial_learning_rate = 2e-4
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=initial_learning_rate,
        beta_1=0.9,
        beta_2=0.999,
        epsilon=1e-7
    )
    
    print("Using Adam optimizer with fixed learning rate")
    loss = tf.keras.losses.BinaryCrossentropy(label_smoothing=0.1)
    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=['accuracy', 
                tf.keras.metrics.AUC(name='auc'),
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall')]
    )
    
    return model

def advanced_data_augmentation():
    """Advanced data augmentation with more sophisticated transforms"""
    return tf.keras.preprocessing.image.ImageDataGenerator(
        rescale=1./255,
        rotation_range=25,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        zoom_range=0.2,
        horizontal_flip=True,
        vertical_flip=False,
        brightness_range=[0.8, 1.2],
        channel_shift_range=20.0,
        fill_mode='reflect'
    )

def create_optimized_generators_v2(train_df, test_df, target_size=(384, 384), batch_size=16):
    """Enhanced data generators with better augmentation"""
    train_datagen = advanced_data_augmentation()
    val_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
    
    train_generator = train_datagen.flow_from_dataframe(
        dataframe=train_df,
        x_col='path',
        y_col='label',
        target_size=target_size,
        batch_size=batch_size,
        class_mode='raw',
        shuffle=True,
        seed=42
    )
    
    val_generator = val_datagen.flow_from_dataframe(
        dataframe=test_df,
        x_col='path',
        y_col='label',
        target_size=target_size,
        batch_size=batch_size,
        class_mode='raw',
        shuffle=False,
        seed=42
    )
    
    return train_generator, val_generator

def enhanced_class_weights(train_df):
    """Calculate enhanced class weights"""
    try:
        class_counts = train_df['label'].value_counts().sort_index()
        total_samples = len(train_df)
        class_weights = {}
        for label, count in class_counts.items():
            class_weights[label] = total_samples / (2.0 * count)
        
        print(f"Enhanced class weights: {class_weights}")
        return class_weights
    except Exception as e:
        print(f"Error calculating class weights: {e}")
        return {0: 1.0, 1: 1.0}

def calculate_f1_score(precision, recall):
    """Calculate F1 score from precision and recall"""
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)

def train_gpu_optimized_model_v2():
    """Enhanced main training function"""
    has_gpu, use_mixed_precision = configure_gpu()
    
    print("\nLoading datasets...")
    try:
        train_df = pd.read_csv('train_dataset.csv')
        test_df = pd.read_csv('test_dataset.csv')
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Make sure 'train_dataset.csv' and 'test_dataset.csv' are in the current directory")
        return None, None, None
    
    print(f"Training samples: {len(train_df)}")
    print(f"Validation samples: {len(test_df)}")
    print(f"Class distribution: {train_df['label'].value_counts().to_dict()}")
    
    print("\n" + "="*60)
    print("ENHANCED MODEL TRAINING")
    print("="*60)
    
    # Enhanced class weights
    class_weights = enhanced_class_weights(train_df)
    
    # Optimize batch size for input size
    batch_size = 20 if has_gpu else 8
    print(f"Using batch size: {batch_size} for input size (384, 384)")
    
    # Create enhanced data generators
    train_generator, val_generator = create_optimized_generators_v2(
        train_df, test_df, target_size=(384, 384), batch_size=batch_size
    )
    
    # Build enhanced model
    model = build_improved_model_v2(use_mixed_precision=use_mixed_precision)
    print("\nEnhanced Model Summary:")
    model.summary()
    
    # Enhanced callbacks
    callbacks = [
        ModelCheckpoint(
            'best_enhanced_model.keras',
            save_best_only=True,
            monitor='val_auc',
            mode='max',
            save_weights_only=False,
            verbose=1
        ),
        EarlyStopping(
            patience=12,
            monitor='val_auc',
            mode='max',
            restore_best_weights=True,
            min_delta=0.001,
            verbose=1
        ),
        ReduceLROnPlateau(
            factor=0.2,
            patience=6,
            min_lr=1e-8,
            monitor='val_auc',
            mode='max',
            cooldown=2,
            verbose=1
        )
    ]
    
    # Phase 1: Initial training with frozen backbone
    print("\nPhase 1: Training with frozen backbone (35 epochs)")
    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=30,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1
    )

    print("\nPhase 2: Gradual unfreezing and fine-tuning")
    
    base_model = model.layers[1] 
    base_model.trainable = True
    total_layers = len(base_model.layers)
    layers_to_unfreeze = 80
    
    for layer in base_model.layers[:-layers_to_unfreeze]:
        layer.trainable = False
    
    unfrozen_layers = sum(1 for layer in base_model.layers if layer.trainable)
    print(f"Unfrozen {unfrozen_layers} out of {total_layers} layers")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.05),
        metrics=['accuracy', 
                tf.keras.metrics.AUC(name='auc'),
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall')]
    )
    fine_callbacks = [
        ModelCheckpoint(
            'best_finetuned_model.keras',
            save_best_only=True,
            monitor='val_auc',
            mode='max',
            verbose=1
        ),
        EarlyStopping(
            patience=8,
            monitor='val_auc',
            mode='max',
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            factor=0.3,
            patience=4,
            min_lr=1e-9,
            monitor='val_auc',
            mode='max',
            verbose=1
        )
    ]
    history_fine = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=15,
        callbacks=fine_callbacks,
        class_weight=class_weights,
        verbose=1
    )
    print("\nPhase 3: Full model unfreezing")
    for layer in base_model.layers:
        layer.trainable = True
    
    print(f"All {total_layers} layers unfrozen")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-6),
        loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.02),
        metrics=['accuracy', 
                tf.keras.metrics.AUC(name='auc'),
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall')]
    )
    
    # Final fine-tuning callbacks
    ultra_fine_callbacks = [
        ModelCheckpoint(
            'final_enhanced_model.kera',
            save_best_only=True,
            monitor='val_auc',
            mode='max',
            verbose=1
        ),
        EarlyStopping(
            patience=5,
            monitor='val_auc',
            mode='max',
            restore_best_weights=True,
            verbose=1
        )
    ]
    history_ultra = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=10,
        callbacks=ultra_fine_callbacks,
        class_weight=class_weights,
        verbose=1
    )

    print("\n" + "="*50)
    print("FINAL EVALUATION WITH TEST TIME AUGMENTATION")
    print("="*50)
    tta_predictions = []
    
    for i in range(5): 
        tta_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
            rescale=1./255,
            horizontal_flip=True if i % 2 == 0 else False,
            rotation_range=10 if i > 2 else 0,
            brightness_range=[0.9, 1.1] if i > 1 else None
        )
        
        tta_generator = tta_datagen.flow_from_dataframe(
            dataframe=test_df,
            x_col='path',
            y_col='label',
            target_size=(384, 384),
            batch_size=batch_size,
            class_mode='raw',
            shuffle=False,
            seed=42
        )
        
        pred = model.predict(tta_generator, verbose=0)
        tta_predictions.append(pred)
    final_predictions = np.mean(tta_predictions, axis=0)

    y_true = test_df['label'].values
    y_pred_binary = (final_predictions.flatten() > 0.5).astype(int)
    from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
    
    tta_accuracy = accuracy_score(y_true, y_pred_binary)
    tta_precision = precision_score(y_true, y_pred_binary, zero_division=0)
    tta_recall = recall_score(y_true, y_pred_binary, zero_division=0)
    tta_f1 = calculate_f1_score(tta_precision, tta_recall)
    tta_auc = roc_auc_score(y_true, final_predictions.flatten())
    
    print("Test Time Augmentation Results:")
    print(f"{'ACCURACY':>10}: {tta_accuracy:.4f}")
    print(f"{'PRECISION':>10}: {tta_precision:.4f}")
    print(f"{'RECALL':>10}: {tta_recall:.4f}")
    print(f"{'F1 SCORE':>10}: {tta_f1:.4f}")
    print(f"{'AUC':>10}: {tta_auc:.4f}")
    
    # Plot enhanced training history
    plot_enhanced_training_history(history, history_fine, history_ultra)
    
    return model, (history, history_fine, history_ultra), tta_accuracy

def plot_enhanced_training_history(history1, history2, history3):
    """Plot comprehensive training history with three phases"""
    plt.figure(figsize=(18, 10))
    metrics = ['accuracy', 'loss', 'auc', 'precision', 'recall']
    
    for i, metric in enumerate(metrics):
        plt.subplot(2, 3, i+1)
        
        # Combine training history
        train_values = (history1.history[metric] + 
                       history2.history[metric] + 
                       history3.history[metric])
        val_values = (history1.history[f'val_{metric}'] + 
                     history2.history[f'val_{metric}'] + 
                     history3.history[f'val_{metric}'])
        
        epochs = range(1, len(train_values) + 1)
        
        plt.plot(epochs, train_values, 'b-', label=f'Training {metric.title()}', linewidth=2)
        plt.plot(epochs, val_values, 'r-', label=f'Validation {metric.title()}', linewidth=2)
        
        # Mark phase transitions
        phase1_end = len(history1.history[metric])
        phase2_end = phase1_end + len(history2.history[metric])
        
        plt.axvline(x=phase1_end, color='g', linestyle='--', alpha=0.7)
        plt.axvline(x=phase2_end, color='orange', linestyle='--', alpha=0.7)
        
        plt.title(f'Model {metric.title()}')
        plt.xlabel('Epoch')
        plt.ylabel(metric.title())
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    # Add summary subplot
    plt.subplot(2, 3, 6)
    
    # Calculate final F1 scores
    final_precision = val_values[-1] if metric == 'precision' else history3.history['val_precision'][-1]
    final_recall = history3.history['val_recall'][-1]
    final_f1 = calculate_f1_score(final_precision, final_recall)
    
    info_text = f"Training Phases:\n"
    info_text += f"Phase 1: {len(history1.history['accuracy'])} epochs (frozen)\n"
    info_text += f"Phase 2: {len(history2.history['accuracy'])} epochs (partial)\n"
    info_text += f"Phase 3: {len(history3.history['accuracy'])} epochs (full)\n\n"
    info_text += f"Best Validation Metrics:\n"
    info_text += f"Accuracy: {max(history1.history['val_accuracy'] + history2.history['val_accuracy'] + history3.history['val_accuracy']):.4f}\n"
    info_text += f"AUC: {max(history1.history['val_auc'] + history2.history['val_auc'] + history3.history['val_auc']):.4f}\n"
    info_text += f"F1 Score: {final_f1:.4f}"
    
    plt.text(0.1, 0.5, info_text, transform=plt.gca().transAxes, 
             fontsize=10, verticalalignment='center',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    plt.title('Training Summary')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('enhanced_training_history.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Enhanced training history saved as 'enhanced_training_history.png'")

if __name__ == "__main__":
    # Set TensorFlow logging and disable problematic optimizations
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    os.environ['TF_XLA_FLAGS'] = '--tf_xla_enable_xla_devices=false'
    os.environ['XLA_FLAGS'] = '--xla_gpu_cuda_data_dir=""'
    tf.get_logger().setLevel('ERROR')
    
    # Disable XLA compilation globally to avoid libdevice issues
    tf.config.optimizer.set_jit(False)
    
    print("="*70)
    print("ENHANCED GPU-OPTIMIZED TENSORFLOW MODEL TRAINING")
    print("="*70)
    
    try:
        model, histories, final_accuracy = train_gpu_optimized_model_v2()
        
        if model is not None:
            print("\n" + "="*50)
            print("ENHANCED TRAINING COMPLETED SUCCESSFULLY!")
            print("="*50)
            print("Generated files:")
            print("✓ final_enhanced_model.keras")
            print("✓ best_enhanced_model.keras")
            print("✓ best_finetuned_model.keras")
            print("✓ enhanced_training_history.png")
            print(f"\nFinal Test Accuracy with TTA: {final_accuracy:.4f}")
            
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()