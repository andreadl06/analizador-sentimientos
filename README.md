
# Analizador de Sentimientos NLP

## Información del proyecto

- **Estudiante:** Andrea Nicolle Durón Lobo
- **Asignatura:** Computación en la Nube
- **Docente:** Ing. Asalia Zavala

## Descripción

El Analizador de Sentimientos es un servicio web desarrollado mediante técnicas de Procesamiento de Lenguaje Natural (NLP) y Machine Learning.

Su función principal es analizar reseñas y comentarios de clientes para clasificarlos automáticamente en tres categorías: Positivo, Negativo y Neutral.

El modelo fue entrenado utilizando Scikit-Learn, TF-IDF y Logistic Regression.

## Tecnologías utilizadas

- Python
- Google Colab
- Pandas
- Scikit-Learn
- TF-IDF
- Logistic Regression
- Joblib
- GitHub
- Streamlit

## Dataset

Amazon Fine Food Reviews.

**Enlace:** https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews

## Entrenamiento del modelo

El entrenamiento se realizó en Google Colab mediante limpieza de datos, clasificación de sentimientos, balanceo de registros y evaluación del modelo.

## Aplicación web

La aplicación permite ingresar reseñas y obtener una clasificación del sentimiento junto con el porcentaje de confianza estimado.

**Enlace de Streamlit:** https://github.com/andreadl06/analizador-sentimientos.git

## Evidencias

### Evaluación del modelo en Google Colab

![Métricas y matriz de confusión](evidencias/metricas-colab.png)

### Aplicación funcionando en Streamlit

![Clasificador de sentimientos](evidencias/streamlit.png)

## Archivos del proyecto

- `app.py`: código de la aplicación web.
- `requirements.txt`: dependencias necesarias.
- `modelo_sentimientos.joblib`: modelo entrenado.
- `entrenamiento.ipynb`: notebook de entrenamiento.
- `README.md`: documentación del proyecto.
