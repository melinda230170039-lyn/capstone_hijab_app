import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import av

from PIL import Image
from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, WebRtcMode
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ==============================
# KONFIGURASI
# ==============================

st.set_page_config(
    page_title="HijabVision AI",
    page_icon="🤖",
    layout="wide"
)

MODEL_PATH = "model_mobilenetv2_grouped_final.keras"
YOLO_PATH = "yolov8n_hijab_best.pt"

# ==============================
# LOAD CSS
# ==============================

def load_css():
    with open("style.css", encoding="utf-8") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

load_css()

# ==============================
# LOAD MODEL
# ==============================

@st.cache_resource
def load_classifier():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_resource
def load_detector():
    return YOLO(YOLO_PATH)

model = load_classifier()
detector = load_detector()

# ==============================
# YOLO REAL-TIME CALLBACK
# ==============================

def video_frame_callback(frame):

    img = frame.to_ndarray(format="bgr24")
    img = cv2.flip(img, 1)

    hasil = detector.predict(
        source=img,
        imgsz=320,
        conf=0.25,
        verbose=False
    )

    for result in hasil:

        if result.boxes is None:
            continue

        for box in result.boxes:

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].cpu().tolist()
            )

            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())

            label = detector.names[class_id]
            teks = f"{label} {confidence * 100:.1f}%"

            # Kotak merah
            cv2.rectangle(
                img,
                (x1, y1),
                (x2, y2),
                (0, 0, 255),
                2
            )

            # Latar label merah
            ukuran, _ = cv2.getTextSize(
                teks,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                2
            )

            tinggi = ukuran[1] + 12

            cv2.rectangle(
                img,
                (x1, max(0, y1 - tinggi)),
                (x1 + ukuran[0] + 8, y1),
                (0, 0, 255),
                -1
            )

            # Tulisan putih
            cv2.putText(
                img,
                teks,
                (x1 + 4, max(15, y1 - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

    return av.VideoFrame.from_ndarray(
        img,
        format="bgr24"
    )

# ==============================
# HEADER STATUS
# ==============================

st.markdown("""
<div style="
    display:flex;
    justify-content:space-between;
    align-items:center;
    background:rgba(15,23,42,0.85);
    border:1px solid rgba(0,229,255,0.25);
    border-radius:12px;
    padding:14px 20px;
    margin-bottom:20px;
">
    <div>
        <span style="color:#94a3b8;font-size:12px;">
            SYSTEM STATUS
        </span>
        <div style="color:#22c55e;font-weight:bold;">
            ● AI MODEL ONLINE
        </div>
    </div>
    <div style="text-align:right;">
        <span style="color:#94a3b8;font-size:12px;">
            AI ENGINES
        </span>
        <div style="color:#00e5ff;font-weight:bold;">
            MobileNetV2 + YOLOv8
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ==============================
# HERO
# ==============================

st.markdown("""
<div class="hero">
    <div class="hero-label">
        ✦ AI-POWERED IMAGE CLASSIFICATION SYSTEM
    </div>
    <h1>HIJABVISION AI</h1>
    <p>Intelligent Image Classification and Object Detection</p>
    <p>
        Platform AI untuk mengenali kategori Hijab dan NoHijab.
    </p>
</div>
""", unsafe_allow_html=True)

# ==============================
# INFORMASI MODEL
# ==============================

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">AI ARCHITECTURE</div>
        <div class="metric-value">CNN</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">CLASSIFICATION</div>
        <div class="metric-value">MobileNetV2</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">OBJECT DETECTION</div>
        <div class="metric-value">YOLOv8</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")


# ==============================
# INPUT GAMBAR: UPLOAD & KAMERA FOTO
# ==============================

st.divider()
st.markdown("### ◈ IMAGE INPUT")

sumber_gambar = st.radio(
    "Pilih metode input gambar:",
    ["Upload Gambar", "Kamera Foto"],
    horizontal=True
)

selected_image = None

if sumber_gambar == "Upload Gambar":

    selected_image = st.file_uploader(
        "📁 Pilih gambar dari perangkat",
        type=["jpg", "jpeg", "png"],
        key="upload_hijab"
    )

else:

    st.markdown("""
    <div class="panel">
        <p>Ambil satu foto menggunakan kamera perangkat.</p>
        <p style="color:#00e5ff;">
            Foto akan dianalisis setelah tombol ditekan.
        </p>
    </div>
    """, unsafe_allow_html=True)

    selected_image = st.camera_input(
        "📸 Ambil Foto",
        key="camera_photo_hijab"
    )


# ==============================
# PREVIEW GAMBAR
# ==============================

if selected_image is not None:
    img = Image.open(selected_image).convert("RGB")

    if sumber_gambar == "Kamera Foto":
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    st.markdown("### ◈ IMAGE PREVIEW")
    st.image(img, caption="Gambar siap dianalisis", use_container_width=True)

    st.write("")

    # ==============================
    # TOMBOL ANALISIS
    # ==============================

    if st.button(
        "⚡ ANALYZE IMAGE",
        use_container_width=True,
        key="analyze_static_image"
    ):

        with st.spinner("MobileNetV2 dan YOLOv8 sedang menganalisis..."):

            # --------------------------------
            # 1. KLASIFIKASI MOBILENETV2
            # --------------------------------

            img_resize = img.resize((224, 224))

            img_array = np.array(
                img_resize,
                dtype=np.float32
            )

            img_array = np.expand_dims(
                img_array,
                axis=0
            )

            img_array = preprocess_input(img_array)

            prediksi = float(
                model.predict(
                    img_array,
                    verbose=0
                )[0][0]
            )

            probabilitas_hijab = (1 - prediksi) * 100
            probabilitas_nohijab = prediksi * 100

            if prediksi >= 0.5:
                hasil = "NO HIJAB"
                confidence = probabilitas_nohijab
            else:
                hasil = "HIJAB"
                confidence = probabilitas_hijab

            # --------------------------------
            # 2. DETEKSI YOLOV8
            # --------------------------------

            gambar_rgb = np.array(img)
            gambar_bgr = cv2.cvtColor(
                gambar_rgb,
                cv2.COLOR_RGB2BGR
            )

            hasil_yolo = detector.predict(
                source=gambar_bgr,
                imgsz=320,
                conf=0.25,
                verbose=False
            )

            result = hasil_yolo[0]

            # Salinan gambar untuk kotak deteksi
            gambar_deteksi = gambar_bgr.copy()

            daftar_deteksi = []

            if result.boxes is not None:

                for box in result.boxes:

                    x1, y1, x2, y2 = map(
                        int,
                        box.xyxy[0].cpu().tolist()
                    )

                    class_id = int(box.cls[0].item())
                    confidence_yolo = float(box.conf[0].item())

                    label = detector.names[class_id]

                    daftar_deteksi.append(
                        (label, confidence_yolo)
                    )

                    teks = f"{label} {confidence_yolo * 100:.1f}%"

                    # Kotak merah
                    cv2.rectangle(
                        gambar_deteksi,
                        (x1, y1),
                        (x2, y2),
                        (0, 0, 255),
                        3
                    )

                    # Ukuran label
                    ukuran, _ = cv2.getTextSize(
                        teks,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        2
                    )

                    tinggi = ukuran[1] + 12

                    # Latar label merah
                    cv2.rectangle(
                        gambar_deteksi,
                        (x1, max(0, y1 - tinggi)),
                        (x1 + ukuran[0] + 8, y1),
                        (0, 0, 255),
                        -1
                    )

                    # Tulisan putih
                    cv2.putText(
                        gambar_deteksi,
                        teks,
                        (x1 + 4, max(15, y1 - 7)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2
                    )

            # Ubah BGR menjadi RGB
            gambar_deteksi_rgb = cv2.cvtColor(
                gambar_deteksi,
                cv2.COLOR_BGR2RGB
            )

        # ==============================
        # HASIL KLASIFIKASI
        # ==============================

        st.divider()
        st.markdown("### ◈ CLASSIFICATION RESULT")

        res1, res2 = st.columns(2)

        with res1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">PREDICTED CLASS</div>
                <div class="metric-value">{hasil}</div>
            </div>
            """, unsafe_allow_html=True)

        with res2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">CONFIDENCE SCORE</div>
                <div class="metric-value">{confidence:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)

        st.write("")
        st.markdown("**Probability Distribution**")

        st.write(f"Hijab: {probabilitas_hijab:.2f}%")
        st.progress(float(probabilitas_hijab / 100))

        st.write(f"NoHijab: {probabilitas_nohijab:.2f}%")
        st.progress(float(probabilitas_nohijab / 100))

        # ==============================
        # HASIL DETEKSI YOLO
        # ==============================

        st.divider()
        st.markdown("### ◈ YOLOv8 OBJECT DETECTION")

        st.image(
            gambar_deteksi_rgb,
            caption="Hasil deteksi dengan kotak merah",
            use_container_width=True
        )

        if daftar_deteksi:

            st.success(
                f"YOLOv8 mendeteksi {len(daftar_deteksi)} objek."
            )

            for nomor, (label, skor) in enumerate(
                daftar_deteksi,
                start=1
            ):

                st.write(
                    f"{nomor}. **{label}** — "
                    f"Confidence: {skor * 100:.2f}%"
                )

        else:

            st.warning(
                "YOLOv8 belum menemukan objek dengan "
                "confidence minimal 25%."
            )

        st.info(
            "Hasil klasifikasi merupakan prediksi MobileNetV2, "
            "sedangkan kotak merah dihasilkan oleh YOLOv8. "
            "Kedua model dapat memberikan hasil yang berbeda."
        )


# ==============================
# REAL-TIME CAMERA YOLO
# ==============================

st.divider()

st.markdown("### ◈ REAL-TIME AI CAMERA")

st.markdown("""
<div class="panel">
    <p>
        Aktifkan kamera untuk mendeteksi Hijab dan NoHijab
        secara langsung menggunakan YOLOv8.
    </p>
    <p style="color:#00e5ff;">
        Red Bounding Box • Live Detection
    </p>
</div>
""", unsafe_allow_html=True)

if "show_live_camera" not in st.session_state:
    st.session_state.show_live_camera = False

if st.button(
    "📸 BUKA KAMERA" if not st.session_state.show_live_camera
    else "✕ TUTUP KAMERA",
    use_container_width=True
):
    st.session_state.show_live_camera = (
        not st.session_state.show_live_camera
    )

if st.session_state.show_live_camera:

    st.info(
        "Izinkan akses kamera pada browser jika diminta. "
        "Tekan STOP untuk menghentikan video."
    )

    webrtc_streamer(
        key="hijabvision-live-camera",
        mode=WebRtcMode.SENDRECV,
        video_frame_callback=video_frame_callback,
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )

# ==============================
# ABOUT SYSTEM
# ==============================

st.divider()

st.markdown("## ◈ ABOUT THE SYSTEM")

about1, about2 = st.columns(2, gap="large")

with about1:
    st.markdown("""
    <div class="panel">
        <h3>🧠 AI TECHNOLOGY</h3>
        <p>
            MobileNetV2 digunakan untuk klasifikasi citra,
            sedangkan YOLOv8 digunakan untuk mendeteksi
            lokasi objek Hijab dan NoHijab.
        </p>
    </div>
    """, unsafe_allow_html=True)

with about2:
    st.markdown("""
    <div class="panel">
        <h3>📊 CLASSIFICATION & DETECTION</h3>
        <p>
            Sistem mengenali dua kategori, yaitu Hijab
            dan NoHijab, serta menampilkan kotak deteksi
            pada objek yang dikenali.
        </p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("""
<div class="panel">
    <h3>⚙️ HOW IT WORKS</h3>
    <p>01 — Upload an image or activate camera</p>
    <p>02 — Image preprocessing</p>
    <p>03 — MobileNetV2 image classification</p>
    <p>04 — YOLOv8 real-time object detection</p>
    <p>05 — Display prediction and bounding box</p>
</div>
""", unsafe_allow_html=True)

# ==============================
# FOOTER
# ==============================

st.divider()

st.markdown("""
<div style="text-align:center;padding:20px;">
    <p style="color:#00e5ff;font-weight:bold;">
        HIJABVISION AI
    </p>
    <p style="color:#94a3b8;font-size:13px;">
        CNN Classification • MobileNetV2 • YOLOv8
    </p>
</div>
""", unsafe_allow_html=True)