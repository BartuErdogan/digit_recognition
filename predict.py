import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model # type: ignore
import matplotlib.pyplot as plt

# Sabit dosya isimleri
MODEL_PATH = "C:/Game/digit_recognition/digit_recognition_model.keras"
IMAGES_DIR = "C:/Game/digit_recognition/dataset/"

def load_digit_model(model_path):
    """Eğitilmiş modeli yükler."""
    return load_model(model_path)

def preprocess_image(image):
    """Görüntüyü model için uygun formata dönüştürür."""
    img = cv2.resize(image, (28, 28))
    img = np.invert(np.array([img]))
    img = img.reshape(-1, 28, 28, 1) / 255.0
    return img

def predict_digit(model, image_path):
    """Görüntüdeki rakami tahmin eder."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Görüntü bulunamadi: {image_path}")
    
    original_image = img.copy()
    processed_img = preprocess_image(img)
    prediction = model.predict(processed_img, verbose=0)
    predicted_digit = np.argmax(prediction)
    
    return predicted_digit, original_image

def display_prediction(image, prediction):
    """Tahmin sonucunu görselleştirir."""
    plt.figure(figsize=(4, 4))
    plt.imshow(image, cmap="gray")
    plt.title(f"Tahmin: {prediction}")
    plt.axis("off")
    plt.show()

def main():
    # Proje dizini ve dosya yollari
    project_path = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(project_path, MODEL_PATH)
    image_dir = os.path.join(project_path, IMAGES_DIR)

    if not os.path.exists(model_path):
        print("Hata: Model dosyasi bulunamadi! Önce modeli eğitmelisiniz.")
        return
    
    print("Model yükleniyor...")
    model = load_digit_model(model_path)
    
    image_number = 0
    while True:
        image_path = os.path.join(image_dir, f"number{image_number}.png")
        if not os.path.exists(image_path):
            break
            
        try:
            predicted_digit, original_image = predict_digit(model, image_path)
            print(f"Tahmin edilen rakam: {predicted_digit}")
            display_prediction(original_image, predicted_digit)
        except Exception as e:
            print(f"Hata oluştu: {e}")
        
        image_number += 1
    
    if image_number == 0:
        print(f"Uyari: {image_dir} klasöründe hiç görüntü bulunamadi!")

if __name__ == "__main__":
    main() 