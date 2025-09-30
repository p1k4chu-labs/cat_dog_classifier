import os
import numpy as np
from flask import Flask, request, render_template, url_for, send_from_directory
from keras.models import load_model
from keras.preprocessing import image
from werkzeug.utils import secure_filename

# Initialize the Flask application
app = Flask(__name__)

# Define paths
MODEL_PATH = os.path.join('model', 'cat_dog_model.keras')
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Ensure the upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load the trained Keras model
try:
    model = load_model(MODEL_PATH)
    print(f"Model loaded successfully from {MODEL_PATH}")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

def model_predict(img_path, model):
    """
    Preprocesses the image and makes a prediction.
    :param img_path: Path to the uploaded image.
    :param model: The loaded Keras model.
    :return: Prediction result (float).
    """
    # IMPORTANT: Change target_size to the size your model was trained on
    img = image.load_img(img_path, target_size=(256, 256))

    # Convert the image to a numpy array and scale it
    x = image.img_to_array(img)
    x = x / 255.0
    x = np.expand_dims(x, axis=0) # Add batch dimension

    # Make the prediction
    prediction = model.predict(x)
    return prediction

@app.route('/', methods=['GET'])
def index():
    # Render the main page
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def upload():
    if model is None:
        return "Model not loaded. Please check server logs.", 500
    if 'file' not in request.files:
        return "No file part in the request.", 400
    
    file = request.files['file']
    if file.filename == '':
        return "No file selected for uploading.", 400

    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Make a prediction
        prediction = model_predict(filepath, model)

        # Process the result (assuming sigmoid output)
        # IMPORTANT: Adjust this logic based on your model's training
        if prediction[0][0] > 0.5:
            result = 'Dog'
            confidence = prediction[0][0] * 100
        else:
            result = 'Cat'
            confidence = (1 - prediction[0][0]) * 100

        # Pass the results to the template
        return render_template('index.html', 
                               prediction=result, 
                               confidence=f'{confidence:.2f}', 
                               image_url=url_for('uploaded_file', filename=filename))
    
    return "Something went wrong.", 500

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    # Serve the uploaded file so it can be displayed on the webpage
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    app.run(debug=True)