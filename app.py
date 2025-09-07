import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from keras.models import load_model
from tensorflow.keras.preprocessing import image
import requests
import json

# Simple custom CSS for clean look
st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
    .stApp { background-color: #ffffff; }
    .title { 
        background: linear-gradient(90deg, #4CAF50, #2196F3);
        color: white;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        margin-bottom: 20px;
    }
    .result-box {
        background: white;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #4CAF50;
        margin: 10px 0;
    }
    .remedy-box {
        background: #e3f2fd;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# Translation function using MyMemory API (free, no API key needed)
def translate_text(text, target_lang):
    """Translate text using MyMemory API"""
    if target_lang == 'en':
        return text
    
    try:
        url = f"https://api.mymemory.translated.net/get"
        params = {
            'q': text,
            'langpair': f'en|{target_lang}'
        }
        response = requests.get(url, params=params, timeout=5)
        if response.status_code == 200:
            data = response.json()
            if data['responseStatus'] == 200:
                return data['responseData']['translatedText']
    except:
        pass
    
    return text  # Return original if translation fails

# Load model
@st.cache_resource
def load_skin_model():
    try:
        return load_model("my_model.keras")
    except:
        st.error("Model file not found!")
        return None

model = load_skin_model()

# Disease data
diseases = {
    'Actinic keratosis': [
        'Use sunscreen daily',
        'Apply moisturizer regularly',
        'Avoid direct sunlight',
        'See a dermatologist',
        'Use prescribed creams'
    ],
    'Atopic Dermatitis': [
        'Use gentle moisturizers',
        'Take cool baths',
        'Avoid harsh soaps',
        'Use prescribed medications',
        'Identify triggers'
    ],
    'Benign keratosis': [
        'Monitor for changes',
        'Keep area clean',
        'Avoid scratching',
        'Use moisturizer',
        'Consult doctor if needed'
    ],
    'Dermatofibroma': [
        'No treatment needed usually',
        'Avoid picking or scratching',
        'Apply cold compress if itchy',
        'Monitor for changes',
        'See doctor if painful'
    ],
    'Melanocytic nevus': [
        'Check regularly for changes',
        'Use sunscreen',
        'Avoid UV exposure',
        'Annual skin checkups',
        'Follow ABCDE rule'
    ],
    'Melanoma': [
        'SEE DOCTOR IMMEDIATELY',
        'Urgent medical attention needed',
        'Follow treatment plan',
        'Regular checkups',
        'Protect from sun'
    ],
    'Squamous cell carcinoma': [
        'Medical treatment required',
        'See oncologist',
        'Use high SPF sunscreen',
        'Regular follow-ups',
        'Avoid tanning'
    ],
    'Tinea Ringworm Candidiasis': [
        'Use antifungal cream',
        'Keep area dry',
        'Wash hands often',
        'Complete treatment course',
        'Avoid sharing items'
    ],
    'Vascular lesion': [
        'Protect from injury',
        'Use gentle moisturizer',
        'Monitor for changes',
        'Consult dermatologist',
        'Consider laser treatment'
    ]
}

# Language options
languages = {
    "English": "en",
    "Spanish": "es", 
    "French": "fr",
    "German": "de",
    "Hindi": "hi",
    "Tamil": "ta",
    "Telugu": "te",
    "Malayalam": "ml",
    "Bengali": "bn",
    "Chinese": "zh",
    "Japanese": "ja",
    "Korean": "ko",
    "Arabic": "ar",
    "Russian": "ru",
    "Portuguese": "pt",
    "Italian": "it"
}

# Get selected language
selected_language = st.selectbox("Select Language / भाषा चुनें", list(languages.keys()))
target_lang = languages[selected_language]

# Translation cache to avoid repeated API calls
if 'translations' not in st.session_state:
    st.session_state.translations = {}

def get_translation(text, lang_code):
    """Get translation with caching"""
    cache_key = f"{text}_{lang_code}"
    if cache_key not in st.session_state.translations:
        st.session_state.translations[cache_key] = translate_text(text, lang_code)
    return st.session_state.translations[cache_key]

# Title
title_text = get_translation("AI Skin Disease Classifier", target_lang)
st.markdown(f'<div class="title"><h1>{title_text}</h1></div>', unsafe_allow_html=True)

# Instructions
instruction_text = get_translation("Upload an image of skin condition to get diagnosis and treatment suggestions", target_lang)
st.write(instruction_text)

# File uploader
upload_text = get_translation("Choose a skin image", target_lang)
uploaded_file = st.file_uploader(upload_text, type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Display image
    st.image(uploaded_file, caption=get_translation("Uploaded Image", target_lang), width=300)
    
    if model is not None:
        # Process image
        img = image.load_img(uploaded_file, target_size=(224, 224))
        img_array = np.array(img) / 255.0
        img_array = img_array.reshape(1, 224, 224, 3)
        
        # Predict
        progress_text = get_translation("Analyzing image...", target_lang)
        with st.spinner(progress_text):
            predictions = model.predict(img_array, verbose=0)
            predicted_index = np.argmax(predictions)
            disease_names = list(diseases.keys())
            predicted_disease = disease_names[predicted_index]
            confidence = predictions[0][predicted_index] * 100
        
        # Show results
        result_title = get_translation("Diagnosis Result", target_lang)
        st.markdown(f'<div class="result-box"><h3>{result_title}</h3></div>', unsafe_allow_html=True)
        
        # Translate disease name
        translated_disease = get_translation(predicted_disease, target_lang)
        st.write(f"**{get_translation('Disease', target_lang)}:** {translated_disease}")
        st.write(f"**{get_translation('Confidence', target_lang)}:** {confidence:.1f}%")
        
        # Treatment recommendations
        treatment_title = get_translation("Treatment Recommendations", target_lang)
        st.markdown(f'<div class="remedy-box"><h4>{treatment_title}</h4></div>', unsafe_allow_html=True)
        
        remedies = diseases[predicted_disease]
        for i, remedy in enumerate(remedies, 1):
            translated_remedy = get_translation(remedy, target_lang)
            st.write(f"{i}. {translated_remedy}")
        
        # Simple chart
        chart_title = get_translation("Confidence Scores", target_lang)
        st.subheader(chart_title)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        disease_names_translated = [get_translation(name, target_lang) for name in disease_names]
        probabilities = predictions[0] * 100
        
        bars = ax.barh(disease_names_translated, probabilities)
        bars[predicted_index].set_color('#4CAF50')
        
        ax.set_xlabel(get_translation('Probability (%)', target_lang))
        ax.set_title(get_translation('Disease Probability Scores', target_lang))
        
        plt.tight_layout()
        st.pyplot(fig)
        
        # Warning
        warning_text = get_translation("Warning: This is for educational purposes only. Consult a doctor for proper medical advice.", target_lang)
        st.warning(warning_text)

# Footer
footer_text = get_translation("Always consult healthcare professionals for medical advice", target_lang)
st.info(footer_text)