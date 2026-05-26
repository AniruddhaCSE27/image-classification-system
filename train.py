import os
import matplotlib.pyplot as plt

from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from utils import (
    load_and_preprocess_data,
    create_data_augmentation,
    save_sample_images
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout,
    BatchNormalization
)
from tensorflow.keras.optimizers import Adam


def build_cnn_model(input_shape=(32, 32, 3), num_classes=10):
    model = Sequential()

    model.add(Conv2D(32, (3, 3), activation="relu", padding="same", input_shape=input_shape))
    model.add(BatchNormalization())
    model.add(Conv2D(32, (3, 3), activation="relu", padding="same"))
    model.add(MaxPooling2D((2, 2)))
    model.add(Dropout(0.25))

    model.add(Conv2D(64, (3, 3), activation="relu", padding="same"))
    model.add(BatchNormalization())
    model.add(Conv2D(64, (3, 3), activation="relu", padding="same"))
    model.add(MaxPooling2D((2, 2)))
    model.add(Dropout(0.30))

    model.add(Conv2D(128, (3, 3), activation="relu", padding="same"))
    model.add(BatchNormalization())
    model.add(Conv2D(128, (3, 3), activation="relu", padding="same"))
    model.add(MaxPooling2D((2, 2)))
    model.add(Dropout(0.35))

    model.add(Flatten())
    model.add(Dense(256, activation="relu"))
    model.add(BatchNormalization())
    model.add(Dropout(0.5))

    model.add(Dense(num_classes, activation="softmax"))

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def plot_training_history(history):
    os.makedirs("outputs", exist_ok=True)

    # Accuracy plot
    plt.figure()
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.legend()
    plt.title("Accuracy")
    plt.savefig("outputs/accuracy_plot.png")
    plt.close()

    # Loss plot
    plt.figure()
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.legend()
    plt.title("Loss")
    plt.savefig("outputs/loss_plot.png")
    plt.close()


if __name__ == "__main__":
    x_train, y_train, x_test, y_test, class_names = load_and_preprocess_data()

    save_sample_images(x_train, y_train, class_names)

    datagen = create_data_augmentation()
    datagen.fit(x_train)

    model = build_cnn_model()

    print("\nStarting training...\n")

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        ModelCheckpoint("model/image_classifier.h5", save_best_only=True)
    ]

    history = model.fit(
        datagen.flow(x_train, y_train, batch_size=64),
        epochs=20,
        validation_data=(x_test, y_test),
        callbacks=callbacks
    )

    print("\nTraining completed.\n")

    # Save plots
    plot_training_history(history)

    # Final evaluation
    loss, accuracy = model.evaluate(x_test, y_test)
    print(f"\nFinal Test Accuracy: {accuracy:.4f}")