from flask import Flask, request, jsonify
from flask_cors import CORS
from model import SignLanguageModel
import numpy as np
import cv2
import base64
import io
from PIL import Image

app = Flask(__name__)
CORS(app)

# Initialize model
sl_model = SignLanguageModel()
# Ensure model exists or train it
if not os.path.exists(sl_model.model_path):
    print("Pre-training model...")
    sl_model.train_dummy_model()

@app.route('/')
def home():
    return "Sign Language API is running!"

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        if 'image' not in data:
            return jsonify({'error': 'No image provided'}), 400
        
        image_data = data['image']
        # Decode base64
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))
        image = image.resize((64, 64))
        img_array = np.array(image) / 255.0
        
        # Handle alpha channel if present
        if img_array.shape[-1] == 4:
            img_array = img_array[..., :3]
            
        label, confidence = sl_model.predict(img_array)
        
        return jsonify({
            'label': label,
            'confidence': f"{confidence:.2f}"
        })
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({'error': str(e)}), 500

import os

if __name__ == '__main__':
    app.run(debug=True, port=5000)
