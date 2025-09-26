# train.py

import numpy as np

from tensorflow import keras

from tensorflow.keras import layers

from tensorflow.keras.datasets import fashion_mnist

import tensorflow as tf

# load data

(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()

# normalize and reshape

x_train = x_train.astype("float32") / 255.0

x_test  = x_test.astype("float32") / 255.0

# add channel dimension

x_train = np.expand_dims(x_train, -1)  # (N,28,28,1)

x_test  = np.expand_dims(x_test, -1)

num_classes = 10

# build a small CNN

def build_model():

    inputs = keras.Input(shape=(28,28,1))

    x = layers.Conv2D(32, 3, activation="relu")(inputs)

    x = layers.MaxPool2D(2)(x)

    x = layers.Conv2D(64, 3, activation="relu")(x)

    x = layers.MaxPool2D(2)(x)

    x = layers.Flatten()(x)

    x = layers.Dense(128, activation="relu")(x)

    x = layers.Dropout(0.4)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs)

    return model

model = build_model()

model.compile(

    optimizer="adam",

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)

model.summary()

# Train

callbacks = [

    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=3, factor=0.5),

    keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)

]

history = model.fit(

    x_train, y_train,

    validation_split=0.1,

    epochs=20,

    batch_size=128,

    callbacks=callbacks

)

# Evaluate

loss, acc = model.evaluate(x_test, y_test, verbose=2)

print(f"Test accuracy: {acc:.4f}")

# Save model

model.save("fashion_mnist_cnn.h5")

print("Saved model to fashion_mnist_cnn.h5")
 