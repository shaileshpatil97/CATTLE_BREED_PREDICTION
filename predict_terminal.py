# # predict_terminal.py

# import numpy as np
# import requests
# import io
# from PIL import Image
# from tensorflow.keras.models import load_model

# # --- Configuration ---
# MODEL_PATH = 'bovine_breed_classifier.keras'
# IMAGE_URL_TO_TEST = 'https://www.shutterstock.com/image-photo/gir-cattle-large-zebu-breed-260nw-2313653131.jpg' # Example Gir cow
# CLASS_NAMES = [
#     'Amritmahal', 'Deoni', 'Gir', 'Hallikar', 
#     'Hariana', 'Kankrej', 'Sahiwal', 'Tharparkar'
# ]

# def preprocess_image(img):
#     """Prepares an image for model prediction."""
#     img = img.convert('RGB')
#     img = img.resize((224, 224))
#     img_array = np.array(img)
#     img_array = img_array / 255.0
#     img_array = np.expand_dims(img_array, axis=0)
#     return img_array

# # --- Main Prediction Logic ---
# if __name__ == '__main__':
#     print("Loading model...")
#     model = load_model(MODEL_PATH)
#     print("✅ Model loaded successfully!")

#     try:
#         print(f"Downloading image from: {IMAGE_URL_TO_TEST}")
#         response = requests.get(IMAGE_URL_TO_TEST)
#         response.raise_for_status()

#         img = Image.open(io.BytesIO(response.content))
#         print("Image downloaded and opened successfully.")

#         # Preprocess the image and make a prediction
#         processed_img = preprocess_image(img)
#         prediction = model.predict(processed_img)

#         # Get results
#         confidence = np.max(prediction) * 100
#         predicted_class = CLASS_NAMES[np.argmax(prediction)]

#         # Print the results
#         print("\n--- PREDICTION RESULT ---")
#         print(f"Predicted Breed: {predicted_class}")
#         print(f"Confidence: {confidence:.2f}%")
#         print("-------------------------\n")

#     except Exception as e:
#         print(f"An error occurred: {e}")








# predict_terminal.py

import numpy as np
import requests
import io
from PIL import Image
from tensorflow.keras.models import load_model

# --- Configuration ---
MODEL_PATH = 'bovine_breed_classifier.keras'
IMAGE_URL_TO_TEST = 'https://www.shutterstock.com/image-photo/gir-cattle-large-zebu-breed-260nw-2313653131.jpg'

# --- THIS IS THE LIKELY PROBLEM ---
# The model was likely trained on more than 8 classes. Let's assume 9 for the fix.
# Get the correct order from your Kaggle notebook's `train_generator.class_indices`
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
    img = img.convert('RGB')
    img = img.resize((224, 224))
    img_array = np.array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# --- Main Prediction Logic ---
if __name__ == '__main__':
    print("Loading model...")
    model = load_model(MODEL_PATH)
    print("✅ Model loaded successfully!")

    try:
        print(f"Downloading image from: {IMAGE_URL_TO_TEST}")
        response = requests.get(IMAGE_URL_TO_TEST)
        response.raise_for_status()

        img = Image.open(io.BytesIO(response.content))

        processed_img = preprocess_image(img)
        prediction = model.predict(processed_img)

        # --- DEBUGGING PRINTS ---
        print(f"\nDEBUG: Number of classes in model output: {len(prediction[0])}")
        print(f"DEBUG: Number of classes in CLASS_NAMES list: {len(CLASS_NAMES)}")

        predicted_index = np.argmax(prediction)
        print(f"DEBUG: Predicted Index: {predicted_index}\n")
        # --- END DEBUGGING ---

        confidence = np.max(prediction) * 100

        # This line will now work if the CLASS_NAMES list is correct
        predicted_class = CLASS_NAMES[predicted_index]

        print("--- PREDICTION RESULT ---")
        print(f"Predicted Breed: {predicted_class}")
        print(f"Confidence: {confidence:.2f}%")
        print("-------------------------\n")

    except IndexError:
        print("ERROR: List index out of range. The number of classes in your model is different from the number of names in the CLASS_NAMES list.")
    except Exception as e:
        print(f"An error occurred: {e}")