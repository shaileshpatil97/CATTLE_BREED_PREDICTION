import os
import numpy as np
from PIL import Image
import requests
from flask import Flask, request, render_template
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename

# Initialize the Flask application
app = Flask(__name__)

# Define the path to the saved model and create a static folder if it doesn't exist
MODEL_PATH = 'bovine_breed_classifier.keras'
STATIC_FOLDER = 'static'
if not os.path.exists(STATIC_FOLDER):
    os.makedirs(STATIC_FOLDER)

# Load the trained model
model = load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

# Define the class names in the correct order
CLASS_NAMES = [
    'Alambadi', 'Amritmahal', 'Ayrshire', 'Banni', 'Bargur', 'Bhadawari', 
    'Brown_Swiss', 'Dangi', 'Deoni', 'Gir', 'Guernsey', 'Hallikar', 
    'Hariana', 'Holstein_Friesian', 'Jaffrabadi', 'Jersey', 'Kangayam', 
    'Kankrej', 'Kasargod', 'Kenkatha', 'Kherigarh', 'Khillari', 
    'Krishna_Valley', 'Malnad_gidda', 'Mehsana', 'Murrah', 'Nagori', 
    'Nagpuri', 'Nili_Ravi', 'Nimari', 'Ongole', 'Pulikulam', 'Rathi', 
    'Red_Dane', 'Red_Sindhi', 'Sahiwal', 'Surti', 'Tharparkar', 'Toda', 
    'Umblachery', 'Vechur'
]

def preprocess_image(img):
    """Prepares an image for model prediction."""
    # Resize the image to the model's expected input size
    img = img.resize((224, 224))
    # Convert the image to a numpy array
    img_array = np.array(img)
    # Rescale the pixel values to the [0, 1] range
    img_array = img_array / 255.0
    # Add a batch dimension
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# In app.py

@app.route('/', methods=['GET', 'POST'])
def upload_predict():
    if request.method == 'POST':
        image_file = request.files.get('file')
        image_url = request.form.get('url')
        
        image_path = None
        img = None

        try:
            # --- Logic to handle either file upload or URL ---
            if image_file and image_file.filename != '':
                # Handle file upload
                filename = secure_filename(image_file.filename)
                image_path = os.path.join(STATIC_FOLDER, filename)
                image_file.save(image_path)
                
            elif image_url:
                # Handle URL
                response = requests.get(image_url)
                response.raise_for_status()
                
                # Define a standard name for downloaded images
                image_path = os.path.join(STATIC_FOLDER, 'downloaded_image.jpg')
                
                # Save the downloaded image to the file system
                with open(image_path, 'wb') as f:
                    f.write(response.content)
            else:
                return render_template('index.html', error="No file uploaded or URL provided.")
            # --- End of input handling logic ---

            # --- Standardized Prediction Logic ---
            # Now, open the image from the saved path regardless of source
            img = Image.open(image_path)
            
            # Preprocess the image and make a prediction
            processed_img = preprocess_image(img)
            prediction = model.predict(processed_img)
            
            confidence = np.max(prediction) * 100
            predicted_class = CLASS_NAMES[np.argmax(prediction)]

            # Render the result
            return render_template(
                'index.html', 
                prediction=predicted_class, 
                image_path=image_path,
                confidence=f"{confidence:.2f}"
            )
        except Exception as e:
            return render_template('index.html', error=f"An error occurred: {e}")

    return render_template('index.html')


if __name__ == '__main__':
    app.run(debug=True)