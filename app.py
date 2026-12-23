import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="RiceLens AI", page_icon="🌾", layout="wide")

BASE_DIR = Path(__file__).resolve().parent


def find_asset(filename: str) -> Path | None:
    for candidate in (BASE_DIR / filename, BASE_DIR / "models" / filename):
        if candidate.exists():
            return candidate
    return None


@st.cache_data
def load_metadata(path_str: str) -> dict:
    with open(path_str, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_keras_model(path_str: str):
    return tf.keras.models.load_model(path_str, compile=False)


def preprocess_image(image: Image.Image, img_size: int) -> np.ndarray:
    img = image.convert("RGB").resize((img_size, img_size))
    # Tetap di rentang [0, 255] karena layer Rescaling sudah di dalam model
    arr = np.asarray(img, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def predict_rice(model, batch: np.ndarray, class_names: list[str]):
    probs = model.predict(batch, verbose=0)[0]
    best_idx = int(np.argmax(probs))
    return class_names[best_idx], float(probs[best_idx]), probs


st.title("🌾 RiceLens AI")
st.caption("Klasifikasi 5 varietas beras menggunakan Custom CNN dan MobileNetV2.")

meta_path = find_asset("metadata.json")
if meta_path is None:
    st.error(
        "File `metadata.json` belum ditemukan. Ekstrak isi `ricelens_models.zip` "
        "ke folder root proyek (`ricelens-ai/`) lalu jalankan ulang aplikasi."
    )
    st.stop()

meta = load_metadata(str(meta_path))
img_size = int(meta["img_size"])
class_names = meta["class_names"]
models_meta = meta["models"]
model_names = list(models_meta.keys())

with st.sidebar:
    st.header("Pengaturan")
    options = ["Bandingkan Keduanya"] + model_names if len(model_names) > 1 else model_names
    selected_mode = st.radio("Pilih Model", options, index=0)
    st.divider()
    st.write(f"**Dataset:** {meta.get('dataset', 'Rice Image Dataset')}")
    st.write(f"**Ukuran Input:** {img_size}×{img_size} px")
    st.write(f"**Jumlah Kelas:** {len(class_names)}")
    if "n_train" in meta:
        st.write(
            f"**Split Data:** {meta['n_train']} train / {meta['n_val']} val / {meta['n_test']} test"
        )

tab_pred, tab_eval, tab_info = st.tabs(
    ["Prediksi Gambar", "Evaluasi & Perbandingan", "Info Varietas"]
)

with tab_pred:
    uploaded = st.file_uploader(
        "Upload foto beras (.jpg, .jpeg, .png)",
        type=["jpg", "jpeg", "png"],
    )
    if uploaded is None:
        st.info("Upload foto satu atau beberapa butir beras berlatar polos untuk mulai prediksi.")
    else:
        image = Image.open(uploaded)
        st.image(image, caption=f"Input: {uploaded.name}", width=280)
        batch = preprocess_image(image, img_size)

        targets = model_names if selected_mode == "Bandingkan Keduanya" else [selected_mode]
        cols = st.columns(len(targets))

        for col, name in zip(cols, targets):
            with col:
                st.subheader(name)
                model_file = models_meta[name]["file"]
                model_path = find_asset(model_file)
                if model_path is None:
                    st.error(f"File model `{model_file}` belum ada di folder proyek.")
                    continue

                with st.spinner(f"Memprediksi dengan {name}..."):
                    model = load_keras_model(str(model_path))
                    pred_cls, conf, probs = predict_rice(model, batch, class_names)

                st.success(f"**{pred_cls}** ({conf * 100:.2f}%)")
                prob_df = pd.DataFrame({"Confidence (%)": probs * 100}, index=class_names)
                st.bar_chart(prob_df)

                detail_df = (
                    pd.DataFrame(
                        {
                            "Varietas": class_names,
                            "Confidence (%)": np.round(probs * 100, 2),
                        }
                    )
                    .sort_values("Confidence (%)", ascending=False)
                    .reset_index(drop=True)
                )
                st.dataframe(detail_df, hide_index=True)

with tab_eval:
    st.subheader("Perbandingan Performa di Test Set")
    summary_rows = []
    for name, info in models_meta.items():
        summary_rows.append(
            {
                "Model": name,
                "Test Accuracy (%)": round(info["test_accuracy"] * 100, 2),
                "Macro F1": info["macro_f1"],
                "Weighted F1": info["weighted_f1"],
                "Test Loss": info["test_loss"],
                "Parameter": f"{info['params']:,}",
                "Waktu Train (detik)": info["train_time_sec"],
                "Ukuran (MB)": info["size_mb"],
            }
        )
    st.dataframe(pd.DataFrame(summary_rows), hide_index=True)

    chosen_eval = st.selectbox("Metrik per kelas untuk model:", model_names)
    per_cls = models_meta[chosen_eval]["per_class"]
    cls_df = pd.DataFrame(
        [
            {
                "Varietas": cls_name,
                "Precision": vals["precision"],
                "Recall": vals["recall"],
                "F1-Score": vals["f1"],
                "Support": vals["support"],
            }
            for cls_name, vals in per_cls.items()
        ]
    )
    st.dataframe(cls_df, hide_index=True)

    curves_path = find_asset("training_curves.png")
    cm_path = find_asset("confusion_matrices.png")
    if curves_path is not None:
        st.subheader("Kurva Akurasi & Loss")
        st.image(str(curves_path))
    if cm_path is not None:
        st.subheader("Confusion Matrix")
        st.image(str(cm_path))

with tab_info:
    st.subheader("Daftar Varietas Beras")
    st.dataframe(
        pd.DataFrame(
            [
                {"Varietas": "Arborio", "Ciri Umum": "Butiran pendek, gemuk, dan cenderung bulat."},
                {"Varietas": "Basmati", "Ciri Umum": "Butiran sangat panjang dan ramping."},
                {"Varietas": "Ipsala", "Ciri Umum": "Butiran besar, panjang, dan agak tebal."},
                {"Varietas": "Jasmine", "Ciri Umum": "Butiran sedang-panjang dengan ujung agak runcing."},
                {"Varietas": "Karacadag", "Ciri Umum": "Butiran pendek-sedang dengan rasio lebar lebih besar."},
            ]
        ),
        hide_index=True,
    )
    st.markdown(
        "**Sumber Dataset:** Murat KOKLU — "
        "[Rice Image Dataset (Kaggle)](https://www.kaggle.com/datasets/muratkokludataset/rice-image-dataset)"
    )