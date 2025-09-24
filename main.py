# Motive: Build a classifier that predicts whether the tumor is malignant (1) or benign (0).
# built a deep learning model for binary classification using TensorFlow, with the use case of cancer prediction from patient data.

import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

# Load dataset
dataset = pd.read_csv('cancer.csv')
x = dataset.drop(columns=['diagnosis(1=m, 0=b)'])
y = dataset['diagnosis(1=m, 0=b)']

# Split dataset
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)

# Model creation
model = tf.keras.models.Sequential()
model.add(tf.keras.layers.Dense(256, input_shape=(x_train.shape[1],), activation="sigmoid"))
model.add(tf.keras.layers.Dense(256, activation="sigmoid"))
model.add(tf.keras.layers.Dense(1, activation="sigmoid"))

# Compile
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train
model.fit(x_train, y_train, epochs=1000, validation_data=(x_test, y_test))

#Evaluate
model.evaluate(x_test, y_test)