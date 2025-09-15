from flask import Flask, render_template, request
import requests
import tempfile
import librosa
import numpy as np
import cv2
import matplotlib.pyplot as plt
import io
from tensorflow import keras

app = Flask(__name__)

# Load model once
model = keras.models.load_model("bird_classifier_v4.keras")
class_names = ['Acridotheres_tristis', 'Alcedo_atthis', 'Amaurornis_phoenicurus',
               'Ardeola_grayii', 'Argya_striata', 'Centropus_sinensis',
               'Cinnyris_asiaticus', 'Columba_livia', 'Coracias_benghalensis',
               'Dendrocitta_vagabunda', 'Dicrurus_macrocercus', 'Eudynamys_scolopaceus',
               'Halcyon_smyrnensis', 'Merops_orientalis', 'Milvus_migrans',
               'Orthotomus_sutorius', 'Ortygornis_pondicerianus', 'Passer_domesticus',
               'Pavo_cristatus', 'Prinia_socialis', 'Psilopogon_haemacephalus',
               'Psittacula_krameri', 'Pycnonotus_cafer', 'Spilopelia_chinensis',
               'Sturnia_pagodarum', 'Tyto_alba', 'Upupa_epops', 'Vanellus_indicus']

# --- Audio to Spectrogram ---
def audio_to_melspectrogram(audio_path, n_mels=128, duration=10, sr_target=22050):
    y, sr = librosa.load(audio_path, sr=sr_target, duration=duration)
    if len(y) < sr*duration:
        y = np.pad(y, (0, sr*duration - len(y)))
    else:
        y = y[:sr*duration]
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    S_dB = librosa.power_to_db(S, ref=np.max)

    # Convert to RGB image
    fig = plt.figure(figsize=(3,3))
    librosa.display.specshow(S_dB, sr=sr, cmap="magma")
    plt.axis("off")
    plt.tight_layout(pad=0)
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    img_array = np.frombuffer(buf.getvalue(), dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

# --- Prediction ---
def predict_audio(model, audio_path):
    img = audio_to_melspectrogram(audio_path)
    img = cv2.resize(img, (224, 224))
    img = np.expand_dims(img, axis=0)
    img = keras.applications.efficientnet.preprocess_input(img)
    preds = model.predict(img)[0]
    idx = np.argmax(preds)
    return class_names[idx], preds[idx]

# --- Routes ---
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    if request.method == "POST":
        # Download audio temporarily
        url = "http://10.26.118.22/recording.wav"
        r = requests.get(url)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
            f.write(r.content)
            temp_audio_path = f.name

        # Predict
        prediction, confidence = predict_audio(model, temp_audio_path)
        confidence = round(confidence*100, 2)

    return render_template("index.html", prediction=prediction, confidence=confidence)

if __name__ == "__main__":
    app.run(debug=True)
