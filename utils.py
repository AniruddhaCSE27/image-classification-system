import os
import numpy as np
import cv2
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def load_and_preprocess_data():
    """
    Loads CIFAR-10 dataset and preprocesses it.
    Returns:
        x_train, y_train, x_test, y_test, class_names
    """
    (x_train, y_train), (x_test, y_test) = cifar10.load_data()

    # Normalize image pixel values to [0, 1]
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    # One-hot encode labels
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)

    class_names = [
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck"
    ]

    return x_train, y_train, x_test, y_test, class_names


def create_data_augmentation():
    """
    Creates an image data augmentation generator.
    """
    datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1
    )
    return datagen


def save_sample_images(x_train, y_train, class_names, output_path="outputs/sample_images.png"):
    """
    Saves a grid of sample training images.
    """
    os.makedirs("outputs", exist_ok=True)

    plt.figure(figsize=(12, 8))

    for i in range(9):
        plt.subplot(3, 3, i + 1)
        plt.imshow(x_train[i])
        label_index = np.argmax(y_train[i])
        plt.title(class_names[label_index])
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

    print(f"Sample image grid saved at: {output_path}")


def preprocess_uploaded_image(image, target_size=(32, 32)):
    """
    Preprocess uploaded image for prediction.
    """
    image = np.array(image)

    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    image = cv2.resize(image, target_size)
    image = image.astype("float32") / 255.0
    image = np.expand_dims(image, axis=0)

    return image