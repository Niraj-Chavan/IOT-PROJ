# import os
# os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
#
# from tensorflow.keras.applications import ResNet50V2
# from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
# from tensorflow.keras.models import Model
# from tensorflow.keras.preprocessing.image import ImageDataGenerator
# import os
#
# # Load pre-trained ResNet50V2 model without the top classification layer
# base_model = ResNet50V2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
#
# # Add new layers for your specific task
# x = base_model.output
# x = GlobalAveragePooling2D()(x)  # Add Global Average Pooling
# x = Dropout(0.5)(x)  # Increase Dropout for regularization
# x = BatchNormalization()(x)  # Add Batch Normalization
# x = Dense(256, activation='relu', kernel_regularizer=l2(0.01))(x)  # Increase number of neurons
#
# predictions = Dense(1, activation='sigmoid', kernel_regularizer=l2(0.01))(x)  # L2 regularization added
#
# # Define the full model
# model = Model(inputs=base_model.input, outputs=predictions)
#
# # Freeze base model's layers
# for layer in base_model.layers[:-40]:  # Freeze first few layers and unfreeze the last 40
#     layer.trainable = False
#
# # Compile the model
# from tensorflow.keras.optimizers import Adam
# model.compile(optimizer=Adam(learning_rate=0.0001), loss='binary_crossentropy', metrics=['accuracy'])
#
# # Load and preprocess the dataset
# datagen = ImageDataGenerator(
#     rescale=1.0 / 255,
#     validation_split=0.2,
#     rotation_range=40,
#     width_shift_range=0.2,
#     height_shift_range=0.2,
#     shear_range=0.2,
#     zoom_range=0.3,
#     horizontal_flip=True,
#     fill_mode='nearest'
# )
#
# dataset_path = "C:\yawd" # Your dataset path
#
# train_generator = datagen.flow_from_directory(
#     dataset_path,
#     target_size=(224, 224),  # Resize images for ResNet50V2
#     batch_size=32,
#     class_mode='binary',
#     subset='training'
# )
#
# validation_generator = datagen.flow_from_directory(
#     dataset_path,
#     target_size=(224, 224),
#     batch_size=32,
#     class_mode='binary',
#     subset='validation'
# )
#
# from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
# early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
# lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=3)
#
# # Fit model
# history = model.fit(
#     train_generator,
#     epochs=30,
#     validation_data=validation_generator,
#     steps_per_epoch=len(train_generator),
#     validation_steps=len(validation_generator),
#     callbacks=[early_stopping, lr_scheduler]
# )
#
# # Save the model
# model.save("C:/model_for_asep/resnet50v2_model.keras")
#
# # Check model summary
# model.summary()





import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from tensorflow.keras.applications import ResNet50V2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.regularizers import l2  # FIX: Import l2 Regularizer

# Load pre-trained ResNet50V2 model without the top classification layer
base_model = ResNet50V2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))

# Add new layers for your specific task
x = base_model.output
x = GlobalAveragePooling2D()(x)  # Add Global Average Pooling
x = Dropout(0.5)(x)  # Increase Dropout for regularization
x = BatchNormalization()(x)  # Add Batch Normalization
x = Dense(256, activation='relu', kernel_regularizer=l2(0.01))(x)  # Increase number of neurons

predictions = Dense(1, activation='sigmoid', kernel_regularizer=l2(0.01))(x)  # L2 regularization added

# Define the full model
model = Model(inputs=base_model.input, outputs=predictions)

# Freeze base model's layers except last few for fine-tuning
for layer in base_model.layers:
    layer.trainable = False  # Freeze all layers
for layer in base_model.layers[-40:]:
    layer.trainable = True  # Unfreeze last 40 layers for fine-tuning

# Compile the model
from tensorflow.keras.optimizers import Adam
model.compile(optimizer=Adam(learning_rate=0.0001), loss='binary_crossentropy', metrics=['accuracy'])

# Load and preprocess the dataset
datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2,
    rotation_range=40,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.3,
    horizontal_flip=True,
    fill_mode='nearest'
)

# FIX: Correct Windows path issue
dataset_path = r"C:\data\train"

train_generator = datagen.flow_from_directory(
    dataset_path,
    target_size=(224, 224),  # Resize images for ResNet50V2
    batch_size=32,
    class_mode='binary',
    subset='training'
)

validation_generator = datagen.flow_from_directory(
    dataset_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',
    subset='validation'
)

# Callbacks for training
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=3)

# Train the model
history = model.fit(
    train_generator,
    epochs=10,
    validation_data=validation_generator,
    steps_per_epoch=len(train_generator),
    validation_steps=len(validation_generator),
    callbacks=[early_stopping, lr_scheduler]
)

# FIX: Use raw string for Windows path
model.save(r"C:\model\resneteye.keras")

# Check model summary
model.summary()

#
#
# import os
# os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
#
# from tensorflow.keras.applications import ResNet50V2
# from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
# from tensorflow.keras.models import Model
# from tensorflow.keras.preprocessing.image import ImageDataGenerator
# from tensorflow.keras.regularizers import l2  # Import l2 Regularizer
#
# # Load pre-trained ResNet50V2 model without the top classification layer
# base_model = ResNet50V2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
#
# # Add new layers for your specific task
# x = base_model.output
# x = GlobalAveragePooling2D()(x)  # Add Global Average Pooling
# x = Dropout(0.5)(x)  # Increase Dropout for regularization
# x = BatchNormalization()(x)  # Add Batch Normalization
# x = Dense(256, activation='relu', kernel_regularizer=l2(0.01))(x)  # Increase number of neurons
#
# predictions = Dense(1, activation='sigmoid', kernel_regularizer=l2(0.01))(x)  # L2 regularization added
#
# # Define the full model
# model = Model(inputs=base_model.input, outputs=predictions)
#
# # Freeze base model's layers except last few for fine-tuning
# for layer in base_model.layers:
#     layer.trainable = False  # Freeze all layers
# for layer in base_model.layers[-40:]:
#     layer.trainable = True  # Unfreeze last 40 layers for fine-tuning
#
# # Compile the model
# from tensorflow.keras.optimizers import Adam
# model.compile(optimizer=Adam(learning_rate=0.0001), loss='binary_crossentropy', metrics=['accuracy'])
#
# # Load and preprocess the dataset
# datagen = ImageDataGenerator(
#     rescale=1.0 / 255,
#     validation_split=0.2,
#     rotation_range=40,
#     width_shift_range=0.2,
#     height_shift_range=0.2,
#     shear_range=0.2,
#     zoom_range=0.3,
#     horizontal_flip=True,
#     fill_mode='nearest'
# )
#
# dataset_path = r"C:\data\train"
# test_dataset_path = r"C:\data\test"
#
# train_generator = datagen.flow_from_directory(
#     dataset_path,
#     target_size=(224, 224),  # Resize images for ResNet50V2
#     batch_size=32,
#     class_mode='binary',
#     subset='training'
# )
#
# validation_generator = datagen.flow_from_directory(
#     dataset_path,
#     target_size=(224, 224),
#     batch_size=32,
#     class_mode='binary',
#     subset='validation'
# )
#
# # Separate test data generator (without data augmentation)
# test_datagen = ImageDataGenerator(rescale=1.0 / 255)
#
# test_generator = test_datagen.flow_from_directory(
#     test_dataset_path,
#     target_size=(224, 224),
#     batch_size=32,
#     class_mode='binary',
#     shuffle=False
# )
#
# # Callbacks for training
# from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
# early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
# lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=3)
#
# # Train the model
# history = model.fit(
#     train_generator,
#     epochs=30,
#     validation_data=validation_generator,
#     steps_per_epoch=len(train_generator),
#     validation_steps=len(validation_generator),
#     callbacks=[early_stopping, lr_scheduler]
# )
#
# # Save the trained model
# model.save(r"C:\model\resneteye.keras")
#
# # Evaluate on test data
# test_loss, test_acc = model.evaluate(test_generator, steps=len(test_generator))
# print(f"Test Accuracy: {test_acc * 100:.2f}%")
#
# # Check model summary
# model.summary()
