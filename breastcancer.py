pip install tensorflow opencv-python scikit-learn matplotlib split-folders

from google.colab import drive
drive.mount('/content/drive')

import splitfolders
input_dir = "/content/drive/MyDrive/DAS/BUSI_Corrected"
output_dir = "/content/drive/MyDrive/DAS/BUSI_Corrected_split"
splitfolders.ratio(input_dir, output=output_dir, seed=1337, ratio=(.70, .15, .15))

from google.colab import drive
drive.mount('/content/drive')



import cv2, os, glob
import numpy as np
import tensorflow as tf
IMG_SIZE = (224, 224)
def load_with_opencv(filepath, label):
    img = cv2.imread(filepath, cv2.IMREAD_COLOR)  # always 3 channels
     # convert to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, IMG_SIZE)
    img = img.astype("float32") / 255.0
    return img, label
def load_files(root):
    classes = ["benign","malignant","normal"]
    filepaths, labels = [], []
    for cls in classes:
        for fp in glob.glob(os.path.join(root, cls, "*")):
            if fp.lower().endswith((".png",".jpg",".jpeg")):
                filepaths.append(fp)
                labels.append(1 if cls=="malignant" else 0)  # cancer=1
    return np.array(filepaths), np.array(labels)
train_fp, train_y = load_files("/content/drive/MyDrive/DAS/BUSI_Corrected_split/train")
val_fp,   val_y   = load_files("/content/drive/MyDrive/DAS/BUSI_Corrected_split/val")
test_fp,  test_y  = load_files("/content/drive/MyDrive/DAS/BUSI_Corrected_split/test")

print(train_ds.element_spec)

def make_dataset(filepaths, labels, training=False):
    imgs = []
    for i, fp in enumerate(filepaths):
        img, _ = load_with_opencv(fp, labels[i])
        imgs.append(img)
    X = np.array(imgs, dtype="float32")
    y = np.array(labels, dtype="float32")
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if training:
        ds = ds.shuffle(buffer_size=1024) 
    ds = ds.batch(32).prefetch(tf.data.AUTOTUNE)
    return ds
train_ds = make_dataset(train_fp, train_y, training=True)
val_ds   = make_dataset(val_fp, val_y)
test_ds  = make_dataset(test_fp, test_y)

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing import image_dataset_from_directory
import tensorflow as tf


def preprocess_image(image, label):

    image = tf.image.grayscale_to_rgb(image) if image.shape[-1] == 1 else image
    return image, label

train_dir = '/content/drive/MyDrive/DAS/BUSI_Corrected_split/train'
val_dir = '/content/drive/MyDrive/DAS/BUSI_Corrected_split/val'


train_ds_initial = image_dataset_from_directory(
    train_dir,
    image_size=IMG_SIZE,
    batch_size=32,
    color_mode='grayscale',
    label_mode='int',
    class_names=['benign', 'malignant', 'normal']
)

val_ds_initial = image_dataset_from_directory(
     val_dir,
    image_size=IMG_SIZE,
    batch_size=32,
    color_mode='grayscale',
    label_mode='int', #
    class_names=['benign', 'malignant', 'normal'] )


train_ds = train_ds.map(preprocess_image)
val_ds = val_ds.map(preprocess_image)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense


model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(3, activation='softmax') 
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])


model.summary()

epochs = 10
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs
)

loss, accuracy = model.evaluate(test_ds)

print(f"Test Loss: {loss}")
print(f"Test Accuracy: {accuracy}")
