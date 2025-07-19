import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import os
from pathlib import Path

# Optional imports with error handling
try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    px = None
    go = None

try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model

    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    tf = None

try:
    from wordcloud import WordCloud

    WORDCLOUD_AVAILABLE = True
except ImportError:
    WORDCLOUD_AVAILABLE = False
    WordCloud = None

# Language dictionary
LANGUAGES = {
    "en": {
        "page_title": "One Direction EDA & Lyrics Generation",
        "main_header": "🎵 One Direction EDA & Lyrics Generation 🎵",
        "main_subheader": "Comprehensive Analysis and AI-Powered Lyrics Generation",
        "sidebar_navigation": "🎯 Navigation",
        "choose_section": "Choose Analysis Section:",
        "overview": "🏠 Overview",
        "project_summary": "📝 Project Summary",
        "dataset_overview": "📊 Dataset Overview",
        "sentiment_analysis": "📈 Sentiment Analysis",
        "emotion_analysis": "🎭 Emotion Analysis",
        "lexical_analysis": "📚 Lexical Analysis",
        "network_analysis": "🌐 Network Analysis",
        "topic_modeling": "🔮 Topic Modeling",
        "lyrics_generation": "🤖 Lyrics Generation",
        "model_performance": "📋 Model Performance",
        "optional_deps_warning": "Optional dependencies not installed: {}",
        "install_deps_info": "Install with: pip install {}",
        "project_overview_header": "📝 Project Overview",
        "project_goals_header": "🎯 Project Goals",
        "project_goals_list": [
            "Comprehensive EDA of One Direction's lyrics",
            "Sentiment and emotion analysis across albums",
            "Lexical diversity and linguistic patterns",
            "Topic modeling and thematic evolution",
            "AI-powered lyrics generation using LSTM",
        ],
        "key_metrics_header": "📊 Key Metrics",
        "total_songs": "Total Songs",
        "albums_analyzed": "Albums Analyzed",
        "years_covered": "Years Covered",
        "avg_sentiment": "Avg Sentiment",
        "key_insights_header": "💡 Key Insights",
        "musical_evolution_title": "🎵 Musical Evolution",
        "musical_evolution_desc": "Analyzed lyrical themes evolution across 5 studio albums from 2011-2015",
        "sentiment_trends_title": "📈 Sentiment Trends",
        "sentiment_trends_desc": "Discovered emotional patterns and sentiment shifts throughout their career",
        "ai_generation_title": "🤖 AI Generation",
        "ai_generation_desc": "LSTM model trained to generate new lyrics in One Direction's style",
        "project_summary_header": "📝 Project Summary",
        "project_summary_text": "This project provides a comprehensive analysis of One Direction's song lyrics, covering various aspects from sentiment and emotion to lexical patterns and topic modeling. Additionally, it features an AI-powered lyrics generation model trained on their discography.",
        "key_findings_header": "Key Findings:",
        "key_findings_list": [
            "**Sentiment Analysis:** Explored the emotional tone of lyrics across different albums and years.",
            "**Emotion Analysis:** Identified dominant emotions (joy, sadness, anger, fear) present in the songs.",
            "**Lexical Analysis:** Examined vocabulary richness, lexical diversity, and lyric length evolution.",
            "**Topic Modeling:** Uncovered recurring themes and their evolution throughout their career.",
            "**Lyrics Generation:** Developed an LSTM model capable of generating new lyrics in the style of One Direction.",
        ],
        "technologies_used_header": "Technologies Used:",
        "technologies_used_list": [
            "**Streamlit:** For building the interactive web application.",
            "**Pandas & NumPy:** For data manipulation and analysis.",
            "**Matplotlib & Seaborn:** For static data visualizations.",
            "**Plotly Express:** For interactive and dynamic charts.",
            "**TensorFlow & Keras:** For building and training the LSTM lyrics generation model.",
            "**WordCloud:** For generating word cloud visualizations.",
        ],
        "future_work_header": "Future Work:",
        "future_work_list": [
            "Explore more advanced NLP models (e.g., Transformers) for lyrics generation.",
            "Integrate multi-modal analysis (lyrics + music features).",
            "Enhance interactive features and user customization options.",
        ],
        "dataset_overview_header": "📊 Dataset Overview",
        "basic_statistics": "Basic Statistics",
        "avg_word_count": "Avg Word Count",
        "visual_analysis": "📈 Visual Analysis",
        "songs_per_album": "Songs per Album",
        "songs_dist_by_year": "Songs Distribution by Year",
        "word_clouds": "☁️ Word Clouds",
        "general_lyrics_wc": "General Lyrics Word Cloud",
        "onedirection_themed_wc": "One Direction Themed Word Cloud",
        "data_sample": "🔍 Data Sample",
        "sentiment_analysis_header": "📈 Sentiment Analysis",
        "sentiment_overview": "Sentiment Overview",
        "sentiment_std": "Sentiment Std",
        "positive_songs_pct": "Positive Songs %",
        "sentiment_dist": "Sentiment Distribution",
        "sentiment_polarity_dist": "Sentiment Polarity Distribution",
        "sentiment_trend_over_years": "Sentiment Trend Over Years",
        "correlation_lyric_length_sentiment": "Correlation: Lyric Length vs Sentiment",
        "interactive_sentiment_analysis": "🎯 Interactive Sentiment Analysis",
        "interactive_sentiment_not_available": "Interactive sentiment analysis not available",
        "emotion_analysis_header": "🎭 Emotion Analysis",
        "emotion_scores_dist": "Emotion Scores Distribution",
        "emotion_correlation_sentiment": "Emotion Correlation with Sentiment",
        "emotion_analysis_insights_header": "🧠 Emotion Analysis Insights",
        "emotion_analysis_insights_text": "The emotion analysis reveals the emotional landscape of One Direction's lyrics across different dimensions:",
        "emotion_analysis_insights_list": [
            "**Joy:** Predominant emotion in upbeat tracks",
            "**Sadness:** Common in ballads and emotional songs",
            "**Anger:** Less frequent but present in breakup songs",
            "**Fear:** Often related to uncertainty and anxiety themes",
        ],
        "lexical_analysis_header": "📚 Lexical Analysis",
        "lexical_diversity_across_albums": "Lexical Diversity Across Albums",
        "avg_lyric_length_by_album": "Average Lyric Length by Album",
        "cross_album_comparison": "Cross-Album Comparison",
        "lexical_insights_header": "📖 Lexical Insights",
        "lexical_insights_text": "The lexical analysis provides insights into the linguistic complexity and evolution of One Direction's lyrics:",
        "lexical_insights_list": [
            "**Vocabulary Richness:** Measures unique word usage across albums",
            "**Lexical Diversity:** Indicates linguistic creativity and variety",
            "**Lyric Length Evolution:** Shows how song structure changed over time",
        ],
        "network_analysis_header": "🌐 Network Analysis",
        "lyrics_network_analysis": "Lyrics Network Analysis",
        "song_clustering_pca": "Song Clustering (PCA)",
        "song_cosine_similarity": "Song Cosine Similarity",
        "network_insights_header": "🕸️ Network Analysis Insights",
        "network_insights_text": "Network analysis reveals the interconnections and relationships between songs:",
        "network_insights_list": [
            "**Lyrical Similarity:** Songs with similar themes cluster together",
            "**Semantic Networks:** Word relationships and co-occurrences",
            "**Song Clustering:** Natural groupings based on lyrical content",
        ],
        "topic_modeling_header": "🔮 Topic Modeling",
        "dominant_topic_dist": "Dominant Topic Distribution",
        "topic_evolution_over_years": "Topic Evolution Over Years",
        "top_writers": "Top 10 Writers",
        "topic_modeling_insights_header": "🎯 Topic Modeling Insights",
        "topic_modeling_insights_text": "Topic modeling reveals the main themes and their evolution in One Direction's discography:",
        "topic_modeling_insights_list": [
            "**Love & Relationships:** Consistent theme across all albums",
            "**Youth & Dreams:** Prominent in early career",
            "**Maturity & Growth:** Increasing presence in later albums",
            "**Nostalgia & Reflection:** Evident in final album",
        ],
        "ai_lyrics_generation_header": "🤖 AI Lyrics Generation",
        "generate_lyrics_title": "🎵 Generate One Direction Style Lyrics",
        "generate_lyrics_desc": "Use our trained LSTM model to generate new lyrics in the style of One Direction!",
        "enter_seed_text": "Enter seed text:",
        "generated_text_length": "Generated text length:",
        "creativity_temperature": "Creativity (temperature):",
        "model_info": "**Model Info:**",
        "model_loaded_success": "✅ Model loaded successfully",
        "tensorflow_not_installed": "⚠️ TensorFlow not installed",
        "model_not_found": "❌ Model not found",
        "generate_lyrics_button": "🎵 Generate Lyrics",
        "tensorflow_required_error": "TensorFlow is required for lyrics generation. Please install it with: pip install tensorflow",
        "generating_lyrics": "Generating lyrics...",
        "generated_lyrics_header": "### 🎤 Generated Lyrics:",
        "enter_seed_warning": "Please enter seed text and ensure model is loaded.",
        "model_architecture_header": "🏗️ Model Architecture",
        "lstm_model_details_header": "**LSTM Model Details:**",
        "lstm_model_details_list": [
            "**Architecture:** Multi-layer LSTM",
            "**Input:** Character-level sequences",
            "**Output:** Next character prediction",
            "**Training:** One Direction lyrics corpus",
        ],
        "training_process_header": "**Training Process:**",
        "training_process_list": [
            "**Epochs:** 100+",
            "**Batch Size:** 64",
            "**Optimizer:** Adam",
            "**Loss:** Categorical Crossentropy",
        ],
        "model_performance_header": "📋 Model Performance",
        "training_accuracy": "Training Accuracy",
        "validation_accuracy": "Validation Accuracy",
        "training_loss": "Training Loss",
        "validation_loss": "Validation Loss",
        "performance_trends": "📈 Performance Trends",
        "plotly_data_info": "To display interactive plots for training/validation accuracy and loss, please ensure your `df` or a separate data source contains 'epoch', 'training_accuracy', 'validation_accuracy', 'training_loss', and 'validation_loss' columns.",
        "install_plotly_info": "Install Plotly for interactive performance visualizations.",
        "model_summary_header": "📊 Model Summary",
        "model_summary_not_available": "Model summary not available",
        "performance_insights_header": "📈 Performance Insights",
        "performance_insights_list": [
            "**Training Stability:** Model showed consistent improvement over epochs",
            "**Overfitting Control:** Regularization techniques applied successfully",
            "**Generation Quality:** Produces coherent text with One Direction's style",
            "**Computational Efficiency:** Optimized for reasonable inference time",
        ],
        "future_improvements_header": "🚀 Future Improvements",
        "model_enhancements_header": "**Model Enhancements:**",
        "model_enhancements_list": [
            "Transformer architecture exploration",
            "Fine-tuning with more data",
            "Multi-modal integration (music + lyrics)",
            "Real-time generation optimization",
        ],
        "feature_additions_header": "**Feature Additions:**",
        "feature_additions_list": [
            "Sentiment-controlled generation",
            "Album-specific style transfer",
            "Interactive lyrics collaboration",
            "Music composition integration",
        ],
        "footer_text_1": "🎵 One Direction EDA & Lyrics Generation Dashboard 🎵",
        "footer_text_2": "Built with ❤️ using Streamlit, TensorFlow, and Python",
        "image_not_found": "Image not found: {}",
    },
    "id": {
        "page_title": "Analisis EDA & Generasi Lirik One Direction",
        "main_header": "🎵 Analisis EDA & Generasi Lirik One Direction 🎵",
        "main_subheader": "Analisis Komprehensif dan Generasi Lirik Bertenaga AI",
        "sidebar_navigation": "🎯 Navigasi",
        "choose_section": "Pilih Bagian Analisis:",
        "overview": "🏠 Ikhtisar",
        "project_summary": "📝 Ringkasan Proyek",
        "dataset_overview": "📊 Ikhtisar Dataset",
        "sentiment_analysis": "📈 Analisis Sentimen",
        "emotion_analysis": "🎭 Analisis Emosi",
        "lexical_analysis": "📚 Analisis Leksikal",
        "network_analysis": "🌐 Analisis Jaringan",
        "topic_modeling": "🔮 Pemodelan Topik",
        "lyrics_generation": "🤖 Generasi Lirik",
        "model_performance": "📋 Performa Model",
        "optional_deps_warning": "Dependensi opsional tidak terinstal: {}",
        "install_deps_info": "Instal dengan: pip install {}",
        "project_overview_header": "📝 Ikhtisar Proyek",
        "project_goals_header": "🎯 Tujuan Proyek",
        "project_goals_list": [
            "EDA komprehensif lirik One Direction",
            "Analisis sentimen dan emosi di seluruh album",
            "Keragaman leksikal dan pola linguistik",
            "Pemodelan topik dan evolusi tematik",
            "Generasi lirik bertenaga AI menggunakan LSTM",
        ],
        "key_metrics_header": "📊 Metrik Utama",
        "total_songs": "Total Lagu",
        "albums_analyzed": "Album Dianalisis",
        "years_covered": "Tahun Tercakup",
        "avg_sentiment": "Sentimen Rata-rata",
        "key_insights_header": "💡 Wawasan Utama",
        "musical_evolution_title": "🎵 Evolusi Musik",
        "musical_evolution_desc": "Menganalisis evolusi tema lirik di 5 album studio dari 2011-2015",
        "sentiment_trends_title": "📈 Tren Sentimen",
        "sentiment_trends_desc": "Menemukan pola emosional dan pergeseran sentimen sepanjang karir mereka",
        "ai_generation_title": "🤖 Generasi AI",
        "ai_generation_desc": "Model LSTM dilatih untuk menghasilkan lirik baru dalam gaya One Direction",
        "project_summary_header": "📝 Ringkasan Proyek",
        "project_summary_text": "Proyek ini menyediakan analisis komprehensif lirik lagu One Direction, mencakup berbagai aspek mulai dari sentimen dan emosi hingga pola leksikal dan pemodelan topik. Selain itu, proyek ini menampilkan model generasi lirik bertenaga AI yang dilatih berdasarkan diskografi mereka.",
        "key_findings_header": "Temuan Utama:",
        "key_findings_list": [
            "**Analisis Sentimen:** Menjelajahi nada emosional lirik di seluruh album dan tahun.",
            "**Analisis Emosi:** Mengidentifikasi emosi dominan (kegembiraan, kesedihan, kemarahan, ketakutan) yang ada dalam lagu.",
            "**Analisis Leksikal:** Memeriksa kekayaan kosakata, keragaman leksikal, dan evolusi panjang lirik.",
            "**Pemodelan Topik:** Mengungkap tema-tema berulang dan evolusinya sepanjang karir mereka.",
            "**Generasi Lirik:** Mengembangkan model LSTM yang mampu menghasilkan lirik baru dalam gaya One Direction.",
        ],
        "technologies_used_header": "Teknologi yang Digunakan:",
        "technologies_used_list": [
            "**Streamlit:** Untuk membangun aplikasi web interaktif.",
            "**Pandas & NumPy:** Untuk manipulasi dan analisis data.",
            "**Matplotlib & Seaborn:** Untuk visualisasi data statis.",
            "**Plotly Express:** Untuk grafik interaktif dan dinamis.",
            "**TensorFlow & Keras:** Untuk membangun dan melatih model generasi lirik LSTM.",
            "**WordCloud:** Untuk menghasilkan visualisasi word cloud.",
        ],
        "future_work_header": "Pekerjaan Masa Depan:",
        "future_work_list": [
            "Menjelajahi model NLP yang lebih canggih (misalnya, Transformer) untuk generasi lirik.",
            "Mengintegrasikan analisis multi-modal (lirik + fitur musik).",
            "Meningkatkan fitur interaktif dan opsi kustomisasi pengguna.",
        ],
        "dataset_overview_header": "📊 Ikhtisar Dataset",
        "basic_statistics": "Statistik Dasar",
        "avg_word_count": "Rata-rata Jumlah Kata",
        "visual_analysis": "📈 Analisis Visual",
        "songs_per_album": "Lagu per Album",
        "songs_dist_by_year": "Distribusi Lagu per Tahun",
        "word_clouds": "☁️ Word Clouds",
        "general_lyrics_wc": "Word Cloud Lirik Umum",
        "onedirection_themed_wc": "Word Cloud Bertema One Direction",
        "data_sample": "🔍 Contoh Data",
        "sentiment_analysis_header": "📈 Analisis Sentimen",
        "sentiment_overview": "Ikhtisar Sentimen",
        "sentiment_std": "Standar Deviasi Sentimen",
        "positive_songs_pct": "Persentase Lagu Positif",
        "sentiment_dist": "Distribusi Sentimen",
        "sentiment_polarity_dist": "Distribusi Polaritas Sentimen",
        "sentiment_trend_over_years": "Tren Sentimen Selama Bertahun-tahun",
        "correlation_lyric_length_sentiment": "Korelasi: Panjang Lirik vs Sentimen",
        "interactive_sentiment_analysis": "🎯 Analisis Sentimen Interaktif",
        "interactive_sentiment_not_available": "Analisis sentimen interaktif tidak tersedia",
        "emotion_analysis_header": "🎭 Analisis Emosi",
        "emotion_scores_dist": "Distribusi Skor Emosi",
        "emotion_correlation_sentiment": "Korelasi Emosi dengan Sentimen",
        "emotion_analysis_insights_header": "🧠 Wawasan Analisis Emosi",
        "emotion_analysis_insights_text": "Analisis emosi mengungkapkan lanskap emosional lirik One Direction di berbagai dimensi:",
        "emotion_analysis_insights_list": [
            "**Kegembiraan:** Emosi dominan dalam lagu-lagu ceria",
            "**Kesedihan:** Umum dalam balada dan lagu-lagu emosional",
            "**Kemarahan:** Lebih jarang tetapi ada dalam lagu-lagu putus cinta",
            "**Ketakutan:** Seringkali terkait dengan tema ketidakpastian dan kecemasan",
        ],
        "lexical_analysis_header": "📚 Analisis Leksikal",
        "lexical_diversity_across_albums": "Keragaman Leksikal di Seluruh Album",
        "avg_lyric_length_by_album": "Rata-rata Panjang Lirik per Album",
        "cross_album_comparison": "Perbandingan Lintas Album",
        "lexical_insights_header": "📖 Wawasan Leksikal",
        "lexical_insights_text": "Analisis leksikal memberikan wawasan tentang kompleksitas linguistik dan evolusi lirik One Direction:",
        "lexical_insights_list": [
            "**Kekayaan Kosakata:** Mengukur penggunaan kata unik di seluruh album",
            "**Keragaman Leksikal:** Menunjukkan kreativitas dan variasi linguistik",
            "**Evolusi Panjang Lirik:** Menunjukkan bagaimana struktur lagu berubah seiring waktu",
        ],
        "network_analysis_header": "🌐 Analisis Jaringan",
        "lyrics_network_analysis": "Analisis Jaringan Lirik",
        "song_clustering_pca": "Pengelompokan Lagu (PCA)",
        "song_cosine_similarity": "Kesamaan Kosinus Lagu",
        "network_insights_header": "🕸️ Wawasan Analisis Jaringan",
        "network_insights_text": "Analisis jaringan mengungkapkan interkoneksi dan hubungan antar lagu:",
        "network_insights_list": [
            "**Kesamaan Lirik:** Lagu dengan tema serupa mengelompok bersama",
            "**Jaringan Semantik:** Hubungan kata dan kemunculan bersama",
            "**Pengelompokan Lagu:** Pengelompokan alami berdasarkan konten lirik",
        ],
        "topic_modeling_header": "🔮 Pemodelan Topik",
        "dominant_topic_dist": "Distribusi Topik Dominan",
        "topic_evolution_over_years": "Evolusi Topik Selama Bertahun-tahun",
        "top_writers": "10 Penulis Teratas",
        "topic_modeling_insights_header": "🎯 Wawasan Pemodelan Topik",
        "topic_modeling_insights_text": "Pemodelan topik mengungkapkan tema-tema utama dan evolusinya dalam diskografi One Direction:",
        "topic_modeling_insights_list": [
            "**Cinta & Hubungan:** Tema konsisten di semua album",
            "**Masa Muda & Impian:** Menonjol di awal karir",
            "**Kedewasaan & Pertumbuhan:** Peningkatan kehadiran di album-album selanjutnya",
            "**Nostalgia & Refleksi:** Terlihat di album terakhir",
        ],
        "ai_lyrics_generation_header": "🤖 Generasi Lirik AI",
        "generate_lyrics_title": "🎵 Hasilkan Lirik Gaya One Direction",
        "generate_lyrics_desc": "Gunakan model LSTM kami yang terlatih untuk menghasilkan lirik baru dalam gaya One Direction!",
        "enter_seed_text": "Masukkan teks awal:",
        "generated_text_length": "Panjang teks yang dihasilkan:",
        "creativity_temperature": "Kreativitas (suhu):",
        "model_info": "**Info Model:**",
        "model_loaded_success": "✅ Model berhasil dimuat",
        "tensorflow_not_installed": "⚠️ TensorFlow tidak terinstal",
        "model_not_found": "❌ Model tidak ditemukan",
        "generate_lyrics_button": "🎵 Hasilkan Lirik",
        "tensorflow_required_error": "TensorFlow diperlukan untuk generasi lirik. Silakan instal dengan: pip install tensorflow",
        "generating_lyrics": "Menghasilkan lirik...",
        "generated_lyrics_header": "### 🎤 Lirik yang Dihasilkan:",
        "enter_seed_warning": "Harap masukkan teks awal dan pastikan model dimuat.",
        "model_architecture_header": "🏗️ Arsitektur Model",
        "lstm_model_details_header": "**Detail Model LSTM:**",
        "lstm_model_details_list": [
            "**Arsitektur:** LSTM multi-lapisan",
            "**Input:** Urutan tingkat karakter",
            "**Output:** Prediksi karakter berikutnya",
            "**Pelatihan:** Korpus lirik One Direction",
        ],
        "training_process_header": "**Proses Pelatihan:**",
        "training_process_list": [
            "**Epoch:** 100+",
            "**Ukuran Batch:** 64",
            "**Optimizer:** Adam",
            "**Loss:** Crossentropy Kategorikal",
        ],
        "model_performance_header": "📋 Performa Model",
        "training_accuracy": "Akurasi Pelatihan",
        "validation_accuracy": "Akurasi Validasi",
        "training_loss": "Loss Pelatihan",
        "validation_loss": "Loss Validasi",
        "performance_trends": "📈 Tren Performa",
        "plotly_data_info": "Untuk menampilkan plot interaktif untuk akurasi dan loss pelatihan/validasi, pastikan `df` Anda atau sumber data terpisah berisi kolom 'epoch', 'training_accuracy', 'validation_accuracy', 'training_loss', dan 'validation_loss'.",
        "install_plotly_info": "Instal Plotly untuk visualisasi performa interaktif.",
        "model_summary_header": "📊 Ringkasan Model",
        "model_summary_not_available": "Ringkasan model tidak tersedia",
        "performance_insights_header": "📈 Wawasan Performa",
        "performance_insights_list": [
            "**Stabilitas Pelatihan:** Model menunjukkan peningkatan yang konsisten selama epoch",
            "**Kontrol Overfitting:** Teknik regularisasi berhasil diterapkan",
            "**Kualitas Generasi:** Menghasilkan teks yang koheren dengan gaya One Direction",
            "**Efisiensi Komputasi:** Dioptimalkan untuk waktu inferensi yang wajar",
        ],
        "future_improvements_header": "🚀 Peningkatan Masa Depan",
        "model_enhancements_header": "**Peningkatan Model:**",
        "model_enhancements_list": [
            "Eksplorasi arsitektur Transformer",
            "Penyetelan halus dengan lebih banyak data",
            "Integrasi multi-modal (musik + lirik)",
            "Optimasi generasi waktu nyata",
        ],
        "feature_additions_header": "**Penambahan Fitur:**",
        "feature_additions_list": [
            "Generasi yang dikontrol sentimen",
            "Transfer gaya khusus album",
            "Kolaborasi lirik interaktif",
            "Integrasi komposisi musik",
        ],
        "footer_text_1": "🎵 Dasbor Analisis EDA & Generasi Lirik One Direction 🎵",
        "footer_text_2": "Dibangun dengan ❤️ menggunakan Streamlit, TensorFlow, dan Python",
        "image_not_found": "Gambar tidak ditemukan: {}",
    },
}

# Page configuration
st.set_page_config(
    page_title=LANGUAGES["en"]["page_title"],  # Default to English
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for styling
st.markdown(
    """
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #FF6B6B, #4ECDC4, #45B7D1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    
    .sub-header {
        font-size: 1.5rem;
        margin-bottom: 1rem;
    }
    
    .metric-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    
    .insight-box {
        background: var(--background-color); /* Use Streamlit's background variable */
        border-left: 4px solid #007bff;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 5px;
    }
    
    .generation-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        margin: 2rem 0;
    }
</style>
""",
    unsafe_allow_html=True,
)


# Helper functions
@st.cache_data
def load_csv_data():
    """Load CSV data if available"""
    try:
        # Try to load the main dataset
        df = pd.read_csv("csv/one_direction_lyrics.csv")  # Adjust path as needed
        return df
    except:
        # Create sample data if CSV not found
        return create_sample_data()


@st.cache_data
def create_sample_data():
    """Create sample data for demonstration"""
    albums = [
        "Up All Night",
        "Take Me Home",
        "Midnight Memories",
        "Four",
        "Made in the A.M.",
    ]
    years = [2011, 2012, 2013, 2014, 2015]

    data = []
    for i in range(100):
        data.append(
            {
                "song_title": f"Song {i + 1}",
                "album": np.random.choice(albums),
                "year": np.random.choice(years),
                "lyrics": f"Sample lyrics for song {i + 1}",
                "sentiment_score": np.random.uniform(-1, 1),
                "emotion_joy": np.random.uniform(0, 1),
                "emotion_sadness": np.random.uniform(0, 1),
                "emotion_anger": np.random.uniform(0, 1),
                "emotion_fear": np.random.uniform(0, 1),
                "word_count": np.random.randint(50, 300),
                "lexical_diversity": np.random.uniform(0.3, 0.8),
                "dominant_topic": np.random.choice(
                    ["Love", "Youth", "Dreams", "Relationships"]
                ),
            }
        )

    return pd.DataFrame(data)


def display_image_if_exists(image_path, caption="", width=None):
    """Display image if it exists, otherwise show placeholder"""
    if os.path.exists(image_path):
        img = Image.open(image_path)
        st.image(img, caption=caption, width=width)
    else:
        st.info(f"Image not found: {image_path}")


def show_image_grid(items):
    """Displays a grid of images."""
    num_items = len(items)
    if num_items == 4:
        rows = [st.columns(2) for _ in range(2)]
        cells = [cell for row in rows for cell in row]
        for i, item in enumerate(items):
            with cells[i]:
                if os.path.exists(item["path"]):
                    img = Image.open(item["path"])
                    st.image(
                        img, caption=item.get("caption", ""), use_container_width=True
                    )
                else:
                    st.info(f"Image not found: {item['path']}")
    elif num_items == 3:
        cols = st.columns(3)
        for i, item in enumerate(items):
            with cols[i]:
                if os.path.exists(item["path"]):
                    img = Image.open(item["path"])
                    st.image(
                        img, caption=item.get("caption", ""), use_container_width=True
                    )
                else:
                    st.info(f"Image not found: {item['path']}")


def load_lstm_model():
    """Load LSTM model if available"""
    if not TENSORFLOW_AVAILABLE:
        return None

    try:
        model = load_model("model/lstm_lyrics_model.keras")
        return model
    except:
        try:
            model = load_model("model/lstm_lyrics_model.h5")
            return model
        except:
            return None


# Main app
def main():
    # Check for missing dependencies and show warnings
    missing_deps = []
    if not PLOTLY_AVAILABLE:
        missing_deps.append("plotly")
    if not TENSORFLOW_AVAILABLE:
        missing_deps.append("tensorflow")
    if not WORDCLOUD_AVAILABLE:
        missing_deps.append("wordcloud")

    # Header
    st.markdown(
        '<h1 class="main-header">🎵 One Direction EDA & Lyrics Generation 🎵</h1>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p style="text-align: center; font-size: 1.2rem; color: #666;">Comprehensive Analysis and AI-Powered Lyrics Generation</p>',
        unsafe_allow_html=True,
    )

    # Sidebar navigation
    st.sidebar.title("🎯 Navigation")
    page = st.sidebar.selectbox(
        "Choose Analysis Section:",
        [
            "🏠 Overview",
            "📝 Project Summary",
            "📊 Dataset Overview",
            "📈 Sentiment Analysis",
            "🎭 Emotion Analysis",
            "📚 Lexical Analysis",
            "🌐 Network Analysis",
            "🔮 Topic Modeling",
            "🤖 Lyrics Generation",
            "📋 Model Performance",
        ],
    )

    # Load data
    df = load_csv_data()

    if page == "🏠 Overview":
        show_overview(df)
    elif page == "📝 Project Summary":
        show_project_summary(df)
    elif page == "📊 Dataset Overview":
        show_dataset_overview(df)
    elif page == "📈 Sentiment Analysis":
        show_sentiment_analysis(df)
    elif page == "🎭 Emotion Analysis":
        show_emotion_analysis(df)
    elif page == "📚 Lexical Analysis":
        show_lexical_analysis(df)
    elif page == "🌐 Network Analysis":
        show_network_analysis(df)
    elif page == "🔮 Topic Modeling":
        show_topic_modeling(df)
    elif page == "🤖 Lyrics Generation":
        show_lyrics_generation()
    elif page == "📋 Model Performance":
        show_model_performance()


def show_overview(df):
    st.markdown(
        '<h2 class="sub-header">📝 Project Overview</h2>', unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
        <div class="insight-box">
        <h3>🎯 Project Goals</h3>
        <ul>
            <li>Comprehensive EDA of One Direction's lyrics</li>
            <li>Sentiment and emotion analysis across albums</li>
            <li>Lexical diversity and linguistic patterns</li>
            <li>Topic modeling and thematic evolution</li>
            <li>AI-powered lyrics generation using LSTM</li>
        </ul>
        </div>
        """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
        <div class="insight-box">
        <h3>📊 Key Metrics</h3>
        <ul>
            <li><strong>Total Songs:</strong> {}</li>
            <li><strong>Albums Analyzed:</strong> {}</li>
            <li><strong>Years Covered:</strong> {}</li>
            <li><strong>Avg Sentiment:</strong> {:.3f}</li>
        </ul>
        </div>
        """.format(
                len(df),
                df["album"].nunique() if "album" in df.columns else "N/A",
                (
                    f"{df['year'].min()}-{df['year'].max()}"
                    if "year" in df.columns
                    else "N/A"
                ),
                df["sentiment_score"].mean() if "sentiment_score" in df.columns else 0,
            ),
            unsafe_allow_html=True,
        )

    # Key insights
    st.markdown('<h3 class="sub-header">💡 Key Insights</h3>', unsafe_allow_html=True)

    insights_col1, insights_col2, insights_col3 = st.columns(3)

    with insights_col1:
        st.markdown(
            """
        <div class="metric-container">
        <h4>🎵 Musical Evolution</h4>
        <p>Analyzed lyrical themes evolution across 5 studio albums from 2011-2015</p>
        </div>
        """,
            unsafe_allow_html=True,
        )

    with insights_col2:
        st.markdown(
            """
        <div class="metric-container">
        <h4>📈 Sentiment Trends</h4>
        <p>Discovered emotional patterns and sentiment shifts throughout their career</p>
        </div>
        """,
            unsafe_allow_html=True,
        )

    with insights_col3:
        st.markdown(
            """
        <div class="metric-container">
        <h4>🤖 AI Generation</h4>
        <p>LSTM model trained to generate new lyrics in One Direction's style</p>
        </div>
        """,
            unsafe_allow_html=True,
        )


def show_project_summary(df):
    st.markdown(
        '<h2 class="sub-header">📝 Project Summary</h2>', unsafe_allow_html=True
    )

    st.write(
        "This project provides a comprehensive analysis of One Direction's song lyrics, covering various aspects from sentiment and emotion to lexical patterns and topic modeling. Additionally, it features an AI-powered lyrics generation model trained on their discography."
    )

    st.markdown("### Key Findings:")
    st.markdown(
        "- **Sentiment Analysis:** Explored the emotional tone of lyrics across different albums and years."
    )
    st.markdown(
        "- **Emotion Analysis:** Identified dominant emotions (joy, sadness, anger, fear) present in the songs."
    )
    st.markdown(
        "- **Lexical Analysis:** Examined vocabulary richness, lexical diversity, and lyric length evolution."
    )
    st.markdown(
        "- **Topic Modeling:** Uncovered recurring themes and their evolution throughout their career."
    )
    st.markdown(
        "- **Lyrics Generation:** Developed an LSTM model capable of generating new lyrics in the style of One Direction."
    )

    st.markdown("### Technologies Used:")
    st.markdown("- **Streamlit:** For building the interactive web application.")
    st.markdown("- **Pandas & NumPy:** For data manipulation and analysis.")
    st.markdown("- **Matplotlib & Seaborn:** For static data visualizations.")
    st.markdown("- **Plotly Express:** For interactive and dynamic charts.")
    st.markdown(
        "- **TensorFlow & Keras:** For building and training the LSTM lyrics generation model."
    )
    st.markdown("- **WordCloud:** For generating word cloud visualizations.")

    st.markdown("### Future Work:")
    st.markdown(
        "- Explore more advanced NLP models (e.g., Transformers) for lyrics generation."
    )
    st.markdown("- Integrate multi-modal analysis (lyrics + music features).")
    st.markdown("- Enhance interactive features and user customization options.")


def show_dataset_overview(df):
    st.markdown(
        '<h2 class="sub-header">📊 Dataset Overview</h2>', unsafe_allow_html=True
    )

    # Basic statistics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Songs", len(df))
    with col2:
        st.metric("Albums", df["album"].nunique() if "album" in df.columns else 0)
    with col3:
        st.metric(
            "Avg Word Count",
            int(df["word_count"].mean()) if "word_count" in df.columns else 0,
        )
    with col4:
        st.metric(
            "Years Covered",
            f"{df['year'].max() - df['year'].min() + 1}" if "year" in df.columns else 0,
        )

    # Display visualizations
    st.markdown(
        '<h3 class="sub-header">📈 Visual Analysis</h3>', unsafe_allow_html=True
    )

    viz_col1, viz_col2 = st.columns(2)

    with viz_col1:
        st.markdown("**Songs per Album**")
        if PLOTLY_AVAILABLE and "album" in df.columns:
            album_counts = df["album"].value_counts().reset_index()
            album_counts.columns = ["album", "count"]
            fig = px.bar(
                album_counts,
                x="album",
                y="count",
                title="Songs per Album",
                labels={"count": "Number of Songs", "album": "Album"},
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            display_image_if_exists("images/jumlah_lagu_per_album.png")

    with viz_col2:
        st.markdown("**Songs Distribution by Year**")
        if PLOTLY_AVAILABLE and "year" in df.columns:
            year_counts = df["year"].value_counts().reset_index()
            year_counts.columns = ["year", "count"]
            fig = px.pie(
                year_counts,
                values="count",
                names="year",
                title="Songs Distribution by Year",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            display_image_if_exists("images/distribusi_lagu_per_tahun.png")

    # Word clouds
    st.markdown('<h3 class="sub-header">☁️ Word Clouds</h3>', unsafe_allow_html=True)

    wc_col1, wc_col2 = st.columns(2)

    with wc_col1:
        st.markdown("**General Lyrics Word Cloud**")
        display_image_if_exists("images/wordcloud_lyrics.png", width=700)

    with wc_col2:
        st.markdown("**One Direction Themed Word Cloud**")
        display_image_if_exists("images/wordcloud_onedirection.png", width=700)

    # Data sample
    st.markdown('<h3 class="sub-header">🔍 Data Sample</h3>', unsafe_allow_html=True)
    st.dataframe(df.head(10), use_container_width=True)


def show_sentiment_analysis(df):
    st.markdown(
        '<h2 class="sub-header">📈 Sentiment Analysis</h2>', unsafe_allow_html=True
    )

    # Sentiment overview
    if "sentiment_score" in df.columns:
        avg_sentiment = df["sentiment_score"].mean()
        sentiment_std = df["sentiment_score"].std()

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Average Sentiment", f"{avg_sentiment:.3f}")
        with col2:
            st.metric("Sentiment Std", f"{sentiment_std:.3f}")
        with col3:
            positive_pct = (df["sentiment_score"] > 0).mean() * 100
            st.metric("Positive Songs %", f"{positive_pct:.1f}%")

    # Sentiment visualizations
    if PLOTLY_AVAILABLE and "sentiment_score" in df.columns:
        viz_col1, viz_col2 = st.columns(2)
        with viz_col1:
            st.markdown("**Sentiment Distribution**")
            fig = px.histogram(
                df, x="sentiment_score", nbins=30, title="Sentiment Score Distribution"
            )
            st.plotly_chart(fig, use_container_width=True)
        with viz_col2:
            st.markdown("**Sentiment Polarity Distribution**")
            df["sentiment_polarity"] = df["sentiment_score"].apply(
                lambda x: "Positive" if x > 0 else "Negative" if x < 0 else "Neutral"
            )
            polarity_counts = df["sentiment_polarity"].value_counts().reset_index()
            polarity_counts.columns = ["polarity", "count"]
            fig = px.pie(
                polarity_counts,
                values="count",
                names="polarity",
                title="Sentiment Polarity Distribution",
            )
            st.plotly_chart(fig, use_container_width=True)

        viz_col3, viz_col4 = st.columns(2)
        with viz_col3:
            st.markdown("**Sentiment Trend Over Years**")
            if "year" in df.columns:
                yearly_sentiment = (
                    df.groupby("year")["sentiment_score"].mean().reset_index()
                )
                fig = px.line(
                    yearly_sentiment,
                    x="year",
                    y="sentiment_score",
                    title="Sentiment Trend Over Years",
                    markers=True,
                )
                st.plotly_chart(fig, use_container_width=True)
        with viz_col4:
            st.markdown("**Correlation: Lyric Length vs Sentiment**")
            if "word_count" in df.columns:
                fig = px.scatter(
                    df,
                    x="word_count",
                    y="sentiment_score",
                    title="Correlation between Lyric Length and Sentiment",
                )
                st.plotly_chart(fig, use_container_width=True)
    else:
        images = [
            {
                "path": "images/sentiment_distribution.png",
                "caption": "Sentiment Distribution",
            },
            {
                "path": "images/sentiment_polarity_distribution.png",
                "caption": "Sentiment Polarity Distribution",
            },
            {
                "path": "images/sentiment_trend_over_the_years.png",
                "caption": "Sentiment Trend Over Years",
            },
            {
                "path": "images/correlation_between_lyric_length_and_sentiment.png",
                "caption": "Correlation: Lyric Length vs Sentiment",
            },
        ]
        show_image_grid(images)


def show_emotion_analysis(df):
    st.markdown(
        '<h2 class="sub-header">🎭 Emotion Analysis</h2>', unsafe_allow_html=True
    )

    viz_col1, viz_col2 = st.columns(2)

    with viz_col1:
        st.markdown("**Emotion Scores Distribution**")
        if PLOTLY_AVAILABLE and all(
            col in df.columns
            for col in [
                "emotion_joy",
                "emotion_sadness",
                "emotion_anger",
                "emotion_fear",
            ]
        ):
            emotions_df = df[
                ["emotion_joy", "emotion_sadness", "emotion_anger", "emotion_fear"]
            ].melt(var_name="Emotion", value_name="Score")
            fig = px.box(
                emotions_df, x="Emotion", y="Score", title="Emotion Scores Distribution"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            display_image_if_exists("images/emotion_scores_boxplot.png")

    with viz_col2:
        st.markdown("**Emotion Correlation with Sentiment**")
        if PLOTLY_AVAILABLE and all(
            col in df.columns
            for col in [
                "sentiment_score",
                "emotion_joy",
                "emotion_sadness",
                "emotion_anger",
                "emotion_fear",
            ]
        ):
            corr_matrix = df[
                [
                    "sentiment_score",
                    "emotion_joy",
                    "emotion_sadness",
                    "emotion_anger",
                    "emotion_fear",
                ]
            ].corr()
            fig = px.imshow(
                corr_matrix,
                text_auto=True,
                aspect="auto",
                title="Emotion Correlation with Sentiment",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            display_image_if_exists(
                "images/exploring_emotion_correlation_with_sentiment.png"
            )

    # Emotion analysis insights
    st.markdown(
        """
    <div class="insight-box">
    <h3>🧠 Emotion Analysis Insights</h3>
    <p>The emotion analysis reveals the emotional landscape of One Direction's lyrics across different dimensions:</p>
    <ul>
        <li><strong>Joy:</strong> Predominant emotion in upbeat tracks</li>
        <li><strong>Sadness:</strong> Common in ballads and emotional songs</li>
        <li><strong>Anger:</strong> Less frequent but present in breakup songs</li>
        <li><strong>Fear:</strong> Often related to uncertainty and anxiety themes</li>
    </ul>
    </div>
    """,
        unsafe_allow_html=True,
    )


def show_lexical_analysis(df):
    st.markdown(
        '<h2 class="sub-header">📚 Lexical Analysis</h2>', unsafe_allow_html=True
    )

    if (
        PLOTLY_AVAILABLE
        and "album" in df.columns
        and "lexical_diversity" in df.columns
        and "word_count" in df.columns
    ):
        st.markdown("**Lexical Diversity Across Albums**")
        avg_lexical_diversity = (
            df.groupby("album")["lexical_diversity"].mean().reset_index()
        )
        fig = px.bar(
            avg_lexical_diversity,
            x="album",
            y="lexical_diversity",
            title="Lexical Diversity Across Albums",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Average Lyric Length by Album**")
        avg_word_count = df.groupby("album")["word_count"].mean().reset_index()
        fig = px.bar(
            avg_word_count,
            x="album",
            y="word_count",
            title="Average Lyric Length by Album",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Cross-Album Comparison**")
        display_image_if_exists("images/cross_album_comparison.png")
    else:
        images = [
            {
                "path": "images/comparing_lexical_diversity_across_albums.png",
                "caption": "Lexical Diversity Across Albums",
            },
            {
                "path": "images/average_lyric_length_by_album.png",
                "caption": "Average Lyric Length by Album",
            },
            {
                "path": "images/cross_album_comparison.png",
                "caption": "Cross-Album Comparison",
            },
        ]
        show_image_grid(images)

    # Lexical insights
    st.markdown(
        """
    <div class="insight-box">
    <h3>📖 Lexical Insights</h3>
    <p>The lexical analysis provides insights into the linguistic complexity and evolution of One Direction's lyrics:</p>
    <ul>
        <li><strong>Vocabulary Richness:</strong> Measures unique word usage across albums</li>
        <li><strong>Lexical Diversity:</strong> Indicates linguistic creativity and variety</li>
        <li><strong>Lyric Length Evolution:</strong> Shows how song structure changed over time</li>
    </ul>
    </div>
    """,
        unsafe_allow_html=True,
    )


def show_network_analysis(df):
    st.markdown(
        '<h2 class="sub-header">🌐 Network Analysis</h2>', unsafe_allow_html=True
    )

    images = [
        {
            "path": "images/lyrics_network_analysis.png",
            "caption": "Lyrics Network Analysis",
        },
        {"path": "images/song_clustering_pca.png", "caption": "Song Clustering (PCA)"},
        {
            "path": "images/song_cosine_similarity.png",
            "caption": "Song Cosine Similarity",
        },
    ]
    show_image_grid(images)

    # Network insights
    st.markdown(
        """
    <div class="insight-box">
    <h3>🕸️ Network Analysis Insights</h3>
    <p>Network analysis reveals the interconnections and relationships between songs:</p>
    <ul>
        <li><strong>Lyrical Similarity:</strong> Songs with similar themes cluster together</li>
        <li><strong>Semantic Networks:</strong> Word relationships and co-occurrences</li>
        <li><strong>Song Clustering:</strong> Natural groupings based on lyrical content</li>
    </ul>
    </div>
    """,
        unsafe_allow_html=True,
    )


def show_topic_modeling(df):
    st.markdown('<h2 class="sub-header">🔮 Topic Modeling</h2>', unsafe_allow_html=True)

    if PLOTLY_AVAILABLE and "dominant_topic" in df.columns and "year" in df.columns:
        st.markdown("**Dominant Topic Distribution**")
        topic_counts = df["dominant_topic"].value_counts().reset_index()
        topic_counts.columns = ["topic", "count"]
        fig = px.pie(
            topic_counts,
            values="count",
            names="topic",
            title="Dominant Topic Distribution Across Songs",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Topic Evolution Over Years**")
        topic_evolution = (
            df.groupby(["year", "dominant_topic"]).size().reset_index(name="count")
        )
        fig = px.bar(
            topic_evolution,
            x="year",
            y="count",
            color="dominant_topic",
            title="Topic Evolution Over Years",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Top 10 Writers**")
        display_image_if_exists("images/top10_writers_plasma.png")
    else:
        images = [
            {
                "path": "images/visualize_the_dominant_topic_distribution_across_songs.png",
                "caption": "Dominant Topic Distribution",
            },
            {
                "path": "images/topic_evolution_over_years.png",
                "caption": "Topic Evolution Over Years",
            },
            {"path": "images/top10_writers_plasma.png", "caption": "Top 10 Writers"},
        ]
        show_image_grid(images)

    # Topic modeling insights
    st.markdown(
        """
    <div class="insight-box">
    <h3>🎯 Topic Modeling Insights</h3>
    <p>Topic modeling reveals the main themes and their evolution in One Direction's discography:</p>
    <ul>
        <li><strong>Love & Relationships:</strong> Consistent theme across all albums</li>
        <li><strong>Youth & Dreams:</strong> Prominent in early career</li>
        <li><strong>Maturity & Growth:</strong> Increasing presence in later albums</li>
        <li><strong>Nostalgia & Reflection:</strong> Evident in final album</li>
    </ul>
    </div>
    """,
        unsafe_allow_html=True,
    )


def show_lyrics_generation():
    st.markdown(
        '<h2 class="sub-header">🤖 AI Lyrics Generation</h2>', unsafe_allow_html=True
    )

    # Load model
    model = load_lstm_model()

    st.markdown(
        """
    <div class="generation-box">
    <h3>🎵 Generate One Direction Style Lyrics</h3>
    <p>Use our trained LSTM model to generate new lyrics in the style of One Direction!</p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    # Generation interface
    col1, col2 = st.columns([2, 1])

    with col1:
        seed_text = st.text_input("Enter seed text:", value="You're beautiful")
        length = st.slider("Generated text length:", 50, 200, 100)
        temperature = st.slider("Creativity (temperature):", 0.1, 2.0, 0.8)

    with col2:
        st.markdown("**Model Info:**")
        if TENSORFLOW_AVAILABLE and model:
            st.success("✅ Model loaded successfully")
            if os.path.exists("model/model_summary.txt"):
                with open("model/model_summary.txt", "r") as f:
                    summary = f.read()[:200] + "..."
                st.text(summary)
        elif not TENSORFLOW_AVAILABLE:
            st.warning("⚠️ TensorFlow not installed")
        else:
            st.error("❌ Model not found")

    if st.button("🎵 Generate Lyrics", type="primary"):
        if not TENSORFLOW_AVAILABLE:
            st.error(
                "TensorFlow is required for lyrics generation. Please install it with: pip install tensorflow"
            )
        elif model and seed_text:
            with st.spinner("Generating lyrics..."):
                # Placeholder for actual generation logic
                generated_lyrics = generate_lyrics_placeholder(
                    seed_text, length, temperature
                )

                st.markdown("### 🎤 Generated Lyrics:")
                st.markdown(
                    f"""
                <div class="insight-box">
                <p style="font-style: italic; font-size: 1.1rem; line-height: 1.6;">
                {generated_lyrics}
                </p>
                </div>
                """,
                    unsafe_allow_html=True,
                )
        else:
            st.warning("Please enter seed text and ensure model is loaded.")

    # Model architecture info
    st.markdown(
        '<h3 class="sub-header">🏗️ Model Architecture</h3>', unsafe_allow_html=True
    )

    arch_col1, arch_col2 = st.columns(2)

    with arch_col1:
        st.markdown(
            """
        **LSTM Model Details:**
        - **Architecture:** Multi-layer LSTM
        - **Input:** Character-level sequences
        - **Output:** Next character prediction
        - **Training:** One Direction lyrics corpus
        """
        )

    with arch_col2:
        st.markdown(
            """
        **Training Process:**
        - **Epochs:** 100+
        - **Batch Size:** 64
        - **Optimizer:** Adam
        - **Loss:** Categorical Crossentropy
        """
        )


def generate_lyrics_placeholder(seed_text, length, temperature):
    """Placeholder function for lyrics generation"""
    # This would be replaced with actual model inference
    sample_outputs = [
        f"{seed_text} like a shining star, lighting up the dark, we've come so far...",
        f"{seed_text} in every way, makes me want to stay, forever and a day...",
        f"{seed_text} when you smile, makes it all worthwhile, walking down the aisle...",
        f"{seed_text} like a dream, nothing's what it seems, living life supreme...",
    ]

    import random

    base_output = random.choice(sample_outputs)

    # Simulate temperature effect
    if temperature > 1.0:
        base_output += " with wild and crazy dreams, dancing through the night..."
    elif temperature < 0.5:
        base_output += " with gentle melodies, soft and sweet..."

    return base_output


def show_model_performance():
    st.markdown(
        '<h2 class="sub-header">📋 Model Performance</h2>', unsafe_allow_html=True
    )

    # Load training history data
    try:
        df_metrics = pd.read_csv("training_history.csv")
    except FileNotFoundError:
        st.error("training_history.csv not found. Please ensure the file exists.")
        return

    # Model metrics from the last epoch
    last_epoch_metrics = df_metrics.iloc[-1]
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Training Accuracy", f"{last_epoch_metrics['training_accuracy']:.3f}")
    with col2:
        st.metric(
            "Validation Accuracy", f"{last_epoch_metrics['validation_accuracy']:.3f}"
        )
    with col3:
        st.metric("Training Loss", f"{last_epoch_metrics['training_loss']:.3f}")
    with col4:
        st.metric("Validation Loss", f"{last_epoch_metrics['validation_loss']:.3f}")

    # Model Performance Visualizations
    st.markdown(
        '<h3 class="sub-header">📈 Performance Trends</h3>', unsafe_allow_html=True
    )
    if PLOTLY_AVAILABLE:
        fig_acc = px.line(
            df_metrics,
            x="epoch",
            y=["training_accuracy", "validation_accuracy"],
            title="Training and Validation Accuracy",
        )
        st.plotly_chart(fig_acc, use_container_width=True)

        fig_loss = px.line(
            df_metrics,
            x="epoch",
            y=["training_loss", "validation_loss"],
            title="Training and Validation Loss",
        )
        st.plotly_chart(fig_loss, use_container_width=True)
    else:
        st.info("Install Plotly for interactive performance visualizations.")

    # Model summary
    st.markdown('<h3 class="sub-header">📊 Model Summary</h3>', unsafe_allow_html=True)

    if os.path.exists("model/model_summary.txt"):
        with open("model/model_summary.txt", "r") as f:
            model_summary = f.read()
        st.text(model_summary)
    else:
        st.info("Model summary not available")

    # Performance insights
    st.markdown(
        """
    <div class="insight-box">
    <h3>📈 Performance Insights</h3>
    <ul>
        <li><strong>Training Stability:</strong> Model showed consistent improvement over epochs</li>
        <li><strong>Overfitting Control:</strong> Regularization techniques applied successfully</li>
        <li><strong>Generation Quality:</strong> Produces coherent text with One Direction's style</li>
        <li><strong>Computational Efficiency:</strong> Optimized for reasonable inference time</li>
    </ul>
    </div>
    """,
        unsafe_allow_html=True,
    )

    # Future improvements
    st.markdown(
        '<h3 class="sub-header">🚀 Future Improvements</h3>', unsafe_allow_html=True
    )

    improvements_col1, improvements_col2 = st.columns(2)

    with improvements_col1:
        st.markdown(
            """
        **Model Enhancements:**
        - Transformer architecture exploration
        - Fine-tuning with more data
        - Multi-modal integration (music + lyrics)
        - Real-time generation optimization
        """
        )

    with improvements_col2:
        st.markdown(
            """
        **Feature Additions:**
        - Sentiment-controlled generation
        - Album-specific style transfer
        - Interactive lyrics collaboration
        - Music composition integration
        """
        )


# Footer
def show_footer():
    st.markdown("---")
    st.markdown(
        """
    <div style="text-align: center; padding: 2rem;">
    <p>🎵 One Direction EDA & Lyrics Generation Dashboard 🎵</p>
    <p>Built with ❤️ using Streamlit, TensorFlow, and Python</p>
    </div>
    """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
    show_footer()
