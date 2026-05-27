import os
import uuid
import shutil
import uvicorn
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, UploadFile
from tensorflow.keras.preprocessing.image import load_img, img_to_array

app = FastAPI(title="Image Classification API", description="API для распознавания яблок и томатов")

# Загрузка предобученной сверточной нейросети
model = tf.keras.models.load_model('Селиванов_модель2.keras')
classes = ['Яблоко', 'Томат']


def predict_class(file_path: str) -> str:
    """Осуществляет предобработку изображения и расчет предсказания модели."""
    img = load_img(file_path, target_size=(150, 150))
    img_arr = img_to_array(img)
    img_arr = img_arr / 255.0
    arr = np.array([img_arr])

    prediction = model.predict(arr)
    print(f"Prediction log - Raw value: {prediction[0][0]}")

    # Выходной слой использует sigmoid activation
    result_index = int(prediction[0][0] > 0.5)
    return classes[result_index]


@app.get("/info")
def get_model_info():
    """Возвращает спецификацию и метаданные архитектуры модели."""
    return {
        "author": "Селиванов Николай",
        "model": "CNN (Convolutional Neural Network)",
        "layers": "Conv2D, MaxPool2D, Flatten, Dense",
        "task": "Binary Classification"
    }


@app.post("/predict")
def predict_by_image(image: UploadFile = File(...)):
    """Принимает файл изображения, выполняет классификацию и очищает буфер."""
    temp_filename = f"img_{uuid.uuid4().hex}.jpg"

    with open(temp_filename, "wb") as buffer:
        shutil.copyfileobj(image.file, buffer)

    try:
        label = predict_class(temp_filename)
    finally:
        if os.path.exists(temp_filename):
            os.remove(temp_filename)

    return {"filename": image.filename, "prediction": label}


@app.get("/status")
def check_status():
    return {"status": "online", "device": "CPU"}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)