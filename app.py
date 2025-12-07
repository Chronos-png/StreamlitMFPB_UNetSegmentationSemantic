import streamlit as st
from PIL import Image, ImageOps
import numpy as np
import io
import torchvision.transforms as T
import matplotlib.pyplot as plt
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.subplots as sp

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import cv2
import albumentations as album
from albumentations.pytorch import ToTensorV2

from MFBP_UNet import MFBP_UNet

# --------------------------------------------
# Streamlit Multi-Page Setup
# --------------------------------------------
st.set_page_config(page_title="Deep Learning Agriculture App", layout="wide", page_icon="🌾")

# Custom CSS --------------------------------------------------------------
# st.markdown(
#     """
#     <style>
#     @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;600;700&display=swap');
#     html, body, [class*="css"]  {font-family: 'Plus Jakarta Sans', sans-serif;}
#     .app-header{background: linear-gradient(90deg, #2ECC71 0%, #16A085 100%); padding:18px; border-radius:12px; color: white; margin-bottom:20px}
#     .card{background: white; padding:16px; border-radius:10px; box-shadow: 0 6px 20px rgba(0,0,0,0.08); margin-bottom:20px}
#     .small-muted{color:#6b6b6b; font-size:13px}
#     </style>
#     """,
#     unsafe_allow_html=True,
# )
st.markdown("""
<style>

    /* Background Premium */
    .main {
        background: linear-gradient(135deg, #1B5E20 0%, #2E7D32 40%, #A5D6A7 100%) !important;
        color: white !important;
    }

    /* Sidebar Premium */
    section[data-testid="stSidebar"] {
        background-color: #0F2A17 !important;
        border-right: 2px solid #D4AF37;
    }

    /* Sidebar Text */
    section[data-testid="stSidebar"] * {
        color: #C5E1A5 !important;
    }

    /* Card Premium */
    .card {
        background-color: #C5E1A5;
        padding: 15px;
        border-radius: 12px;
        border: 1px solid #D4AF37;
        box-shadow: 0 4px 12px rgba(0,0,0,0.25);
        margin-bottom: 15px;
    }

    /* Header */
    .app-header h1 {
        color: white !important;
        background: linear-gradient(90deg, #2ECC71 0%, #16A085 100%); 
        padding:18px; border-radius:12px;
        margin-bottom:20px
    }

    .small-muted {
        color: #E8F5E9 !important;
    }

    /* Buttons */
    .stButton button {
        background-color: #D4AF37 !important;
        color: #0F2A17 !important;
        border-radius: 8px !important;
        border: none;
        font-weight: 600;
        padding: 10px 20px;
        transition: 0.2s ease-in-out;
    }

    .stButton button:hover {
        background-color: #C5E1A5 !important;
        color: #0F2A17 !important;
        border: 1px solid #D4AF37 !important;
        transform: translateY(-2px);
    }

    /* File Uploader */
    .stFileUploader {
        background-color: rgba(255,255,255,0.1);
        border-radius: 12px;
        padding: 10px;
    }

</style>
""", unsafe_allow_html=True)


# Sidebar Navigation ------------------------------------------------------
st.sidebar.title("📌 Navigation")
pages = ["Halaman Utama", "Data Understanding", "Segmentasi"]
choice = st.sidebar.radio("Menu", pages)

import torch
import torch.nn as nn
import numpy as np
import albumentations as album
from albumentations.pytorch import ToTensorV2
import cv2
from huggingface_hub import hf_hub_download

# ------------------------------------------------------------------------
# PAGE 1 — HALAMAN UTAMA
# ------------------------------------------------------------------------
if choice == "Halaman Utama":
    st.markdown(
        '<div class="app-header"><h1>🌾 Segmentasi Penyakit Daun Padi MFBP-UNet</h1>',
        #'<div class="small-muted">Aplikasi segmentasi penyakit daun padi berbasis MFBP-UNet</div></div>',
        unsafe_allow_html=True
    )

    st.header("📌 Latar Belakang")

    st.markdown(
        """
        <div style='text-align: justify; font-size: 16px; line-height: 1.7;'>
        Produksi padi sering terancam oleh penyakit daun seperti penyakit blas daun,
        bercak coklat, dan Hispa, yang dapat secara signifikan mengurangi kualitas
        dan hasil panen. Metode inspeksi visual tradisional lambat, subjektif, dan
        membutuhkan pengetahuan ahli, sehingga teknik deteksi otomatis semakin penting.
        Kemajuan dalam pemrosesan gambar dan deep learning memungkinkan segmentasi penyakit
        pada tingkat piksel dengan akurasi yang lebih tinggi.

        Studi ini mengimplementasikan arsitektur UNet yang disempurnakan, MFBP-UNet,
        yang mengintegrasikan Multi-Scale Feature Extraction (MFE) dan BATok-MLP
        dengan Dynamic Sparse Attention untuk meningkatkan kinerja segmentasi.
        Dataset terdiri dari 1.032 citra daun padi yang dikumpulkan dari Kaggle
        dan pengambilan data lapangan di Kabupaten Bangkalan. MFBP-UNet dibandingkan dengan UNet standar menggunakan metrik mIoU dan Dice.
        Hasil eksperimen menunjukkan bahwa MFBP-UNet secara konsisten mengungguli UNet.
        Pada 30 epoch, MFBP-UNet mencapai mIoU sebesar 78% dan Dice sebesar 86%.
        Pada 60 epoch, MFBP-UNet mencapai mIoU sebesar 80% dan Dice sebesar 87%.
        Peningkatan nilai tetap stabil, menunjukkan model telah konvergen sebelum 60 epoch.
        </div>
        """,
        unsafe_allow_html=True
    )


    st.markdown("""
        <style>
        /* Container grid premium */
        .responsive-grid {
            display: flex;
            flex-wrap: wrap;
            gap: 20px;
            justify-content: center;
        }

        /* Card styling */
        .grid-item {
            flex: 1 1 calc(50% - 20px);  /* 2 kolom */
            background: white;
            padding: 22px;
            border-radius: 14px;
            box-shadow: 0 6px 20px rgba(0,0,0,0.07);
            transition: all 0.3s ease-in-out;
        }

        /* Responsif: jika layar kecil, jadi 1 kolom */
        @media (max-width: 900px) {
        .grid-item {
            flex: 1 1 100%;
        }
        }
        </style>
        """, unsafe_allow_html=True)
    
    def grid_plot_component(fig, title=""):
        st.markdown(
            f"""
            <div class="grid-item">
                <h3 style="text-align:center; margin-bottom:20px;">{title}</h3>
            """,
            unsafe_allow_html=True
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
       
    def generate_plotly_figure(log_df, title="Training Metrics"):
        fig = sp.make_subplots(
            rows=1, cols=2,
            subplot_titles=(
                "<b>Loss Curve</b>",
                "<b>Dice & mIoU Curve</b>"
            )
        )

        # Palet warna premium
        pal_train = "#1f77b4"
        pal_val   = "#ff7f0e"
        pal_dice  = "#2ca02c"
        pal_miou  = "#9467bd"

        # Loss
        fig.add_trace(
            go.Scatter(
                x=log_df["epoch"], y=log_df["train_loss"],
                mode="lines+markers",
                name="Train Loss",
                line=dict(width=3, color=pal_train),
                marker=dict(size=6)
            ),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(
                x=log_df["epoch"], y=log_df["val_loss"],
                mode="lines+markers",
                name="Validation Loss",
                line=dict(width=3, color=pal_val),
                marker=dict(size=6)
            ),
            row=1, col=1
        )

        # Dice & mIoU
        fig.add_trace(
            go.Scatter(
                x=log_df["epoch"], y=log_df["val_dice"],
                mode="lines+markers",
                name="Dice Score",
                line=dict(width=3, color=pal_dice),
                marker=dict(size=6)
            ),
            row=1, col=2
        )
        fig.add_trace(
            go.Scatter(
                x=log_df["epoch"], y=log_df["val_miou"],
                mode="lines+markers",
                name="mIoU",
                line=dict(width=3, color=pal_miou),
                marker=dict(size=6)
            ),
            row=1, col=2
        )

        fig.update_layout(
            # title=dict(text=f"<b>{title}</b>", x=0.5, xanchor="center", font=dict(size=23)),
            height=520,
            plot_bgcolor="white",
            paper_bgcolor="white",
            legend=dict(
                orientation="h",
                y=-0.25,
                x=0.5,
                xanchor="center",
                bgcolor="rgba(255,255,255,0.8)",
                bordercolor="lightgrey",
                borderwidth=1
            ),
            margin=dict(l=40, r=40, t=90, b=60),
        )

        fig.update_xaxes(showgrid=True, gridcolor="rgba(200,200,200,0.3)")
        fig.update_yaxes(showgrid=True, gridcolor="rgba(200,200,200,0.3)")

        return fig
    
        # Load CSV logs 
    try: 
        df_unet = pd.read_csv("./train_logs/combined_training_log.csv") 
        df_mfbp = pd.read_csv("./train_logs/mfbp_unet_log_full.csv") 
    except: 
        st.error("Log tidak ditemukan! Pastikan file CSV ada di folder aplikasi.") 
        df_unet = df_mfbp = None

    st.header("📊 Grafik Evaluasi Model")

    # Bungkus grafik dalam grid flexbox premium
    st.markdown("<div class='responsive-grid'>", unsafe_allow_html=True)

    if df_unet is not None:
        fig1 = generate_plotly_figure(df_unet, "UNet – Training Metrics")
        grid_plot_component(fig1, "🔵 UNet – Training Metrics")

    if df_mfbp is not None:
        fig2 = generate_plotly_figure(df_mfbp, "MFBP-UNet – Training Metrics")
        grid_plot_component(fig2, "🔴 MFBP-UNet – Training Metrics")

    st.markdown("</div>", unsafe_allow_html=True)


# ------------------------------------------------------------------------
# PAGE 2 — DATA UNDERSTANDING
# ------------------------------------------------------------------------
elif choice == "Data Understanding":
    st.markdown('<div class="app-header"><h1>📊 Data Understanding</h1><div class="small-muted">Informasi dataset daun padi</div></div>', unsafe_allow_html=True)

    st.subheader("Ringkasan Dataset")
    st.markdown(
        """
        <div style='text-align: justify; font-size: 16px; line-height: 1.7;'>
        Dataset citra daun padi yang digunakan dalam penelitian ini berasal dari dua sumber utama. Pertama, dari situs Kaggle dengan dataset berjudul “Rice Leafs” yang bersumber dari UCI-Rice Disease (tautan: https://www.kaggle.com/datasets/shayanriyaz/riceleafs). Kedua, dari pengumpulan data lapangan di Kabupaten Bangkalan. Untuk dataset dari Kaggle akan dipilih beberapa untuk digunakan nantinya. Untuk rincian pada data ditunjukkan pada Tabel 1 sebagai berikut.
        </br>
        </div>
        """, unsafe_allow_html=True
    )

    st.table({
        "Jenis Penyakit": ["Brown Spot", "Leaf Blast", "Hispa"],
        "Kaggle": [300, 300, 300],
        "Bangkalan": [48, 48, 48],
        "Total": [348, 348, 348]
    })

    st.subheader("📂 Contoh Gambar Dataset")
    st.markdown(
        """
        <style>
        .img-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
            gap: 20px;
            margin-top: 25px;
        }

        .img-card {
            background: white;
            padding: 12px;
            border-radius: 12px;
            box-shadow: 0 4px 16px rgba(0,0,0,0.08);
            text-align: center;
            transition: 0.3s;
        }

        .img-card:hover {
            transform: translateY(-4px);
            box-shadow: 0 6px 20px rgba(0,0,0,0.10);
        }

        .img-title {
            font-weight: 600;
            margin-bottom: 10px;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    import streamlit as st
    from PIL import Image
    import os

    # --- Load images ---
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    img_paths = [
        os.path.join(BASE_DIR, "sample_images", "IMG_20190420_190305.jpg"),
        os.path.join(BASE_DIR, "sample_images", "IMG_5506.jpg"),
        os.path.join(BASE_DIR, "sample_images", "Screenshot 2025-12-01 132635.png"),
        os.path.join(BASE_DIR, "sample_images", "Screenshot 2025-12-01 132720.png"),
    ]

    labels = ["Brown Spot", "Leaf Blast", "Hispa", "Mask"]

    # --- Card CSS ---
    st.markdown("""
    <style>
    .card-title {
        font-weight: 700;
        font-size: 1em;
        text-align: center;
        margin-bottom: 12px;
        padding: 6px 0;
        border-radius: 10px;
        color: white;
        background: linear-gradient(135deg, #4A90E2, #9013FE);
    }
    </style>
    """, unsafe_allow_html=True)

    # --- GRID (4 kolom) ---
    cols = st.columns(4)

    for col, img_path, label in zip(cols, img_paths, labels):
        with col:
            st.markdown(f"<div class='card-title'>{label}</div>", unsafe_allow_html=True)

            img = Image.open(img_path)
            st.image(img, use_column_width=True)
            # st.image(img, use_container_width=True)

            st.markdown("</div>", unsafe_allow_html=True)




# ------------------------------------------------------------------------
# PAGE 3 — SEGMENTASI
# ------------------------------------------------------------------------
elif choice == "Segmentasi":
    
    # ============================
    # MODEL LOADER
    # ============================

    MODEL_PATH = hf_hub_download(repo_id="Chronos-png/mfbp-unet-adaptation", filename="model_mfbp-unet.pth")
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MFBP_UNet(in_ch=3, num_classes=2, base_ch=32)
    state = torch.load(MODEL_PATH, map_location="cpu")

    if "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
    else:
        model.load_state_dict(state)

    model.to(DEVICE)
    model.eval()

    # TRANSFORM
    inference_transform = album.Compose([
        album.Resize(512, 512),
        ToTensorV2()
    ])

    st.markdown('<div class="app-header"><h1>🧪 Segmentasi Daun Padi</h1><div class="small-muted">Unggah gambar untuk dianalisis menggunakan model deep learning</div></div>', unsafe_allow_html=True)

    def predict_mask(image_pil):
        image_np = np.array(image_pil)
        h, w = image_np.shape[:2]

        # Albumentations → output tensor harus float
        augmented = inference_transform(image=image_np)
        tensor = augmented["image"].float().unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            logits = model(tensor)

        # Binary segmentation
        if logits.shape[1] == 1:
            probs = torch.sigmoid(logits)
            mask = (probs > 0.5).squeeze().cpu().numpy().astype(np.uint8)

        # Multi-class segmentation
        else:
            mask = torch.argmax(logits, dim=1).squeeze().cpu().numpy().astype(np.uint8)

        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        return mask


    def create_overlay(image_pil, mask, color=(255, 0, 0), alpha=120):
        """
        Menempelkan mask ke image dengan warna transparan.
        image_pil : PIL.Image
        mask : numpy array (0/1)
        """
        image_np = np.array(image_pil)

        # buat image warna merah (atau custom)
        color_layer = np.zeros_like(image_np)
        color_layer[mask == 1] = color

        # blending
        overlay = cv2.addWeighted(image_np, 1.0, color_layer, alpha / 255.0, 0)

        return overlay

    def mask_to_bytes(mask):
        img_pil = Image.fromarray(mask)
        buf = io.BytesIO()
        img_pil.save(buf, format="PNG")
        buf.seek(0)
        return buf

    uploaded_file = st.file_uploader("Unggah gambar daun tanaman", type=["jpg", "png", "jpeg"])

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(image, caption="Input Image", width=300)
        st.markdown('</div>', unsafe_allow_html=True)

        st.subheader("Tekan tombol di bawah untuk memulai analisis:")
        run = st.button("🔍 Analisis Gambar")
        st.markdown('</div>', unsafe_allow_html=True)

        if run:
            with st.spinner("Memproses..."):
                # 🔥 PREDIKSI MENGGUNAKAN MFBP-UNET
                mask = predict_mask(image)
                mask = mask.astype(np.uint8)

            st.subheader("Hasil Segmentasi")
            r1, r2 = st.columns(2)

            with r1:
                overlay = create_overlay(image, mask, color=(255, 40, 80), alpha=120)
                st.image(overlay, caption="Overlay Mask", use_column_width=True)
                # st.image(overlay, caption="Overlay Mask",use_container_width=True)

            with r2:
                grayscale_mask = (mask * 255).astype('uint8')
                st.image(grayscale_mask, caption="Grayscale Mask",use_column_width=True)
                # st.image(grayscale_mask, caption="Grayscale Mask", use_container_width=True)

            # METRIK
            st.metric("Area Tersegmentasi", f"{mask.mean()*100:.2f}%")
            st.metric("Confidence (Demo)", "91%")

            # DOWNLOAD MASK
            buf = mask_to_bytes(grayscale_mask)
            st.download_button(
                label="Download Mask (PNG)",
                data=buf,
                file_name="mask.png",
                mime="image/png"
            )



# Sidebar Info -----------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.header("Tentang Aplikasi")
st.sidebar.info(
    "Aplikasi ini dibuat untuk demonstrasi segmentasi penyakit daun padi menggunakan arsitektur **MFBP-UNet**."
)
st.sidebar.write("Versi demo — 2025")
svg_github = """
<svg height="32" viewBox="0 0 16 16" version="1.1" width="32" aria-hidden="true">
  <path fill="#FFFF" fill-rule="evenodd"
    d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38
    0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52
    -.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64
    -.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82a7.6 7.6 0 012.01-.27c.68.003
    1.36.092 2.01.27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.28.82 2.15 0 3.07-1.87 3.75
    -3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.19 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/>
</svg>
"""
st.sidebar.markdown(
    f"""
    Kontak: rosyi.drey@gmail.com
    <br>
    Github : <a href="https://github.com/Chronos-png" target="_blank">{svg_github} Chronos-png</a> 
    """, unsafe_allow_html=True)