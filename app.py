import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import os

# Configuração da página
st.set_page_config(page_title="Classificador de Cervejas", page_icon="🍺")

# Carregar o modelo (usando cache para otimizar a nuvem)
@st.cache_resource
def load_model():
    model_path = 'modelo_cervejas_finetuned.keras'
    if not os.path.exists(model_path):
        st.error(f"Erro: O arquivo {model_path} não foi encontrado!")
        return None
    return tf.keras.models.load_model(model_path)

model = load_model()
classes = ['IPA', 'Lager', 'Weiss']

st.title("🍺 Classificador de Cervejas Artesanais")
st.write("Faça o upload de uma foto do copo para identificar o estilo.")

uploaded_file = st.file_uploader("Escolher imagem...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None and model is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Imagem carregada', use_column_width=True)
    
    # Processamento e Predição
    with st.spinner('Analisando as características da cerveja...'):
        img = image.resize((224, 224))
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
        
        prediction = model.predict(img_array)
        score = tf.nn.softmax(prediction[0])
        
        st.write("---")
        result = classes[np.argmax(score)]
        confidence = 100 * np.max(score)
        
        st.success(f"### Estilo identificado: {result}")
        st.progress(float(np.max(score)))
        st.write(f"**Confiança:** {confidence:.2f}%")