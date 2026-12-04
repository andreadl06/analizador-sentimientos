import streamlit as st
import joblib
import re
import html
import numpy as np

# Configuración de la página
st.set_page_config(
    page_title="Analizador de Sentimientos",
    page_icon="👤",
    layout="centered"
)

# Cargar modelo entrenado
@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_sentimientos.joblib")

modelo = cargar_modelo()

# Función de limpieza de texto
def limpiar_texto(texto):
    texto = html.unescape(str(texto))
    texto = texto.lower()
    texto = re.sub(r"<[^>]+>", " ", texto)
    texto = re.sub(r"http\S+|www\S+", " ", texto)
    texto = re.sub(r"[^a-z\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto

# Interfaz de la aplicación
st.title("💗 Analizador de Sentimientos")
st.subheader("Servicio web de análisis de opiniones mediante NLP")

st.write(
    "Escribe una reseña o comentario para identificar "
    "si su sentimiento es positivo, negativo o neutral."
)

# Área de texto
texto = st.text_area(
    "Escribe tu reseña:",
    placeholder="Ejemplo: This product is amazing!",
    height=150
)

# Botón de análisis
if st.button("Analizar Sentimiento", use_container_width=True):

    if not texto.strip():
        st.warning("Por favor, escribe una reseña antes de analizar.")

    else:
        texto_limpio = limpiar_texto(texto)

        if not texto_limpio:
            st.warning("No se encontraron palabras válidas para analizar.")

        else:
            # Realizar predicción
            prediccion = modelo.predict([texto_limpio])[0]

            # Calcular confianza estimada
            probabilidades = modelo.predict_proba([texto_limpio])[0]
            confianza = np.max(probabilidades) * 100

            st.divider()

            st.subheader("Resultado del análisis")

            if prediccion == "Positivo":
                st.success("Sentimiento: Positivo")

            elif prediccion == "Negativo":
                st.error("Sentimiento: Negativo")

            else:
                st.info("Sentimiento: Neutral")

            st.metric(
                label="Confianza estimada",
                value=f"{confianza:.2f}%"
            )

            st.caption(
                "El porcentaje representa la probabilidad "
                "estimada por el modelo para la categoría predicha."
            )

# Información adicional
st.divider()

st.caption(
    "Clasificación de sentimientos mediante TF-IDF y Logistic Regression."
)