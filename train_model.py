import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models # type: ignore
import matplotlib.pyplot as plt

# Sabit dosya isimleri
MODEL_PATH = "C:/Game/digit_recognition/digit_recognition_model.keras"
PLOTS_DIR = "C:/Game/digit_recognition/plots"
PLOT_NAME = "training_history.png"

def load_mnist_data():
    """MNIST veri setini yükler ve ön işler"""
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    
    # Görüntüleri normalize et
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    
    # Görüntüleri yeniden boyutlandir (28x28x1)
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)
    
    # One-hot encoding
    y_train = tf.keras.utils.to_categorical(y_train, 10)
    y_test = tf.keras.utils.to_categorical(y_test, 10)
    
    return (x_train, y_train), (x_test, y_test)

def create_model():
    """CNN modelini oluşturur"""
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(10, activation="softmax")
    ])
    
    return model

def plot_training_history(history, plot_path):
    """Eğitim geçmişini görselleştirir"""
    # Doğruluk grafiği
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Eğitim Doğruluğu")
    plt.plot(history.history["val_accuracy"], label="Doğrulama Doğruluğu")
    plt.title("Model Doğruluğu")
    plt.xlabel("Epoch")
    plt.ylabel("Doğruluk")
    plt.legend()
    
    # Kayip grafiği
    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Eğitim Kaybi")
    plt.plot(history.history["val_loss"], label="Doğrulama Kaybi")
    plt.title("Model Kaybi")
    plt.xlabel("Epoch")
    plt.ylabel("Kayip")
    plt.legend()
    
    # Grafikleri kaydet
    if not os.path.exists(os.path.dirname(plot_path)):
        os.makedirs(os.path.dirname(plot_path))
    plt.savefig(plot_path)
    plt.close()

def main():
    # Proje dizini ve dosya yollari
    project_path = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(project_path, MODEL_PATH)
    plot_path = os.path.join(project_path, PLOTS_DIR, PLOT_NAME)
    
    # Veriyi yükle
    (x_train, y_train), (x_test, y_test) = load_mnist_data()
    
    # Modeli oluştur
    model = create_model()
    
    # Modeli derle
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    # Modeli eğit
    history = model.fit(
        x_train, y_train,
        epochs=12,
        batch_size=64,
        validation_data=(x_test, y_test)
    )
    
    # Eğitim geçmişini görselleştir
    plot_training_history(history, plot_path)
    
    # Test seti üzerinde değerlendir
    test_loss, test_accuracy = model.evaluate(x_test, y_test)
    print(f"\nTest doğruluğu: {test_accuracy:.4f}")
    
    # Model klasörünü oluştur ve modeli kaydet
    if not os.path.exists(os.path.dirname(model_path)):
        os.makedirs(os.path.dirname(model_path))
    model.save(model_path)
    print(f"\nModel kaydedildi: {model_path}")

if __name__ == "__main__":
    main() 