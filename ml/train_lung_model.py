"""
Lung X-ray Model Training Script
Trains a CNN using MobileNetV2 transfer learning for 3-class classification
(Normal, Pneumonia, COVID)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Configuration
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 20
NUM_CLASSES = 3
CLASS_NAMES = ['Normal', 'Pneumonia', 'COVID']
DATASET_PATH = 'datasets/lung_xray'
MODEL_SAVE_PATH = 'models/lung_xray_model.h5'

def create_data_generators():
    """
    Create train/validation data generators with augmentation
    """
    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.2  # 80% train, 20% validation
    )
    
    # Only rescaling for validation
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2
    )
    
    # Training generator
    train_generator = train_datagen.flow_from_directory(
        DATASET_PATH,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        shuffle=True,
        classes=CLASS_NAMES,
        seed=42
    )
    
    # Validation generator
    validation_generator = val_datagen.flow_from_directory(
        DATASET_PATH,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        shuffle=False,
        classes=CLASS_NAMES,
        seed=42
    )
    
    print(f"\n✅ Dataset loaded successfully!")
    print(f"   Training samples: {train_generator.samples}")
    print(f"   Validation samples: {validation_generator.samples}")
    print(f"   Classes: {train_generator.class_indices}")
    
    return train_generator, validation_generator

def build_model():
    """
    Build MobileNetV2 transfer learning model
    """
    # Load pre-trained MobileNetV2
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    
    # Freeze base model layers
    base_model.trainable = False
    
    # Build model
    model = keras.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])
    
    # Compile model
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("\n✅ Model built successfully!")
    model.summary()
    
    return model, base_model

def train_model(model, train_generator, validation_generator):
    """
    Train the model with callbacks
    """
    # Callbacks
    checkpoint = ModelCheckpoint(
        MODEL_SAVE_PATH,
        monitor='val_accuracy',
        mode='max',
        save_best_only=True,
        verbose=1
    )
    
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )
    
    # Train the model
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=validation_generator,
        callbacks=[checkpoint, early_stop, reduce_lr],
        verbose=1
    )
    
    return history

def fine_tune_model(model, base_model, train_generator, validation_generator):
    """
    Fine-tune the top layers of the base model
    """
    print("\n🔧 Fine-tuning model...")
    
    # Unfreeze the top layers of base model
    base_model.trainable = True
    
    # Freeze all layers except the last 30
    for layer in base_model.layers[:-30]:
        layer.trainable = False
    
    # Recompile with lower learning rate
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Continue training
    history_fine = model.fit(
        train_generator,
        epochs=5,  # Additional epochs for fine-tuning
        validation_data=validation_generator,
        callbacks=[
            ModelCheckpoint(MODEL_SAVE_PATH, monitor='val_accuracy', mode='max', save_best_only=True, verbose=1),
            EarlyStopping(monitor='val_loss', patience=3)
        ],
        verbose=1
    )
    
    return history_fine

def plot_training_history(history):
    """
    Plot training history
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot accuracy
    ax1.plot(history.history['accuracy'], label='Train Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    # Plot loss
    ax2.plot(history.history['loss'], label='Train Loss')
    ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('models/training_history.png')
    plt.show()
    print("\n✅ Training history plot saved as 'models/training_history.png'")

def evaluate_model(model, validation_generator):
    """
    Evaluate model on validation set
    """
    print("\n📊 Evaluating model...")
    
    # Get predictions
    validation_generator.reset()
    predictions = model.predict(validation_generator)
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = validation_generator.classes
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(
        true_classes, 
        predicted_classes, 
        target_names=CLASS_NAMES
    ))
    
    # Confusion matrix
    cm = confusion_matrix(true_classes, predicted_classes)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=CLASS_NAMES, 
                yticklabels=CLASS_NAMES)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('models/confusion_matrix.png')
    plt.show()
    print("\n✅ Confusion matrix saved as 'models/confusion_matrix.png'")
    
    # Calculate accuracy
    accuracy = np.sum(predicted_classes == true_classes) / len(true_classes)
    print(f"\n🎯 Validation Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    return accuracy

def main():
    """
    Main training function
    """
    print("="*60)
    print("LUNG X-RAY MODEL TRAINING")
    print("="*60)
    
    # Check if dataset exists
    if not os.path.exists(DATASET_PATH):
        print(f"\n❌ Error: Dataset path '{DATASET_PATH}' not found!")
        print("Please organize your dataset as:")
        print("  datasets/lung_xray/")
        print("  ├── normal/")
        print("  ├── pneumonia/")
        print("  └── covid/")
        return
    
    # Check if subdirectories exist
    missing_dirs = []
    for class_name in CLASS_NAMES:
        class_dir = os.path.join(DATASET_PATH, class_name.lower())
        if not os.path.exists(class_dir):
            missing_dirs.append(class_dir)
    
    if missing_dirs:
        print(f"\n❌ Error: Missing class directories:")
        for dir_path in missing_dirs:
            print(f"   - {dir_path}")
        return
    
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    try:
        # Step 1: Create data generators
        print("\n📁 Step 1: Loading and preprocessing images...")
        train_generator, validation_generator = create_data_generators()
        
        # Step 2: Build model
        print("\n🏗️ Step 2: Building model...")
        model, base_model = build_model()
        
        # Step 3: Train model
        print("\n🚀 Step 3: Training model...")
        history = train_model(model, train_generator, validation_generator)
        
        # Step 4: Fine-tune model
        print("\n🔧 Step 4: Fine-tuning model...")
        history_fine = fine_tune_model(model, base_model, train_generator, validation_generator)
        
        # Combine histories for plotting (skip learning_rate if missing)
        for key in history.history.keys():
            if key in history_fine.history:
                history.history[key].extend(history_fine.history[key])
            else:
                print(f"Note: '{key}' not in fine-tuning history, skipping")
        
        # Step 5: Plot training history
        print("\n📈 Step 5: Plotting training history...")
        plot_training_history(history)
        
        # Step 6: Evaluate model
        print("\n📊 Step 6: Evaluating model...")
        accuracy = evaluate_model(model, validation_generator)
        
        # Step 7: Save final model
        print("\n💾 Step 7: Saving final model...")
        model.save(MODEL_SAVE_PATH)
        print(f"✅ Model saved to: {MODEL_SAVE_PATH}")
        
        print("\n" + "="*60)
        print("✅ TRAINING COMPLETE!")
        print("="*60)
        print(f"\n📊 Final Validation Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"\nModel saved at: {MODEL_SAVE_PATH}")
        print("Confusion matrix saved at: models/confusion_matrix.png")
        print("Training history saved at: models/training_history.png")
        print("\nYou can now use the model for predictions!")
        
    except Exception as e:
        print(f"\n❌ Error during training: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()