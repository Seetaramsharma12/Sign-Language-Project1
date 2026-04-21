import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import os

class SignLanguageModel:
    def __init__(self, model_path='sign_language_model.h5'):
        self.model_path = model_path
        self.categories = ['A', 'B', 'C', 'D', 'Nothing'] # Dummy categories
        self.img_size = 64
        self.model = self.load_or_create_model()

    def build_model(self):
        model = models.Sequential([
            layers.Input(shape=(self.img_size, self.img_size, 3)),
            layers.Conv2D(32, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(64, activation='relu'),
            layers.Dense(len(self.categories), activation='softmax')
        ])
        model.compile(optimizer='adam',
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])
        return model

    def load_or_create_model(self):
        if os.path.exists(self.model_path):
            print(f"Loading model from {self.model_path}")
            return tf.keras.models.load_model(self.model_path)
        else:
            print("Model file not found. Please train the model first.")
            return self.build_model()

    def train_dummy_model(self):
        print("Training dummy model...")
        # Generate dummy data
        X_train = np.random.rand(100, self.img_size, self.img_size, 3)
        y_train = np.random.randint(0, len(self.categories), 100)
        
        self.model = self.build_model() # Rebuild to be sure
        self.model.fit(X_train, y_train, epochs=5, verbose=1)
        self.model.save(self.model_path)
        print(f"Model saved to {self.model_path}")

    def predict(self, img_array):
        # img_array should be (64, 64, 3)
        img_array = np.expand_dims(img_array, axis=0) # (1, 64, 64, 3)
        predictions = self.model.predict(img_array)
        score = tf.nn.softmax(predictions[0])
        class_idx = np.argmax(predictions[0])
        confidence = 100 * np.max(score)
        return self.categories[class_idx], float(predictions[0][class_idx])
