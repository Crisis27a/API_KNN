
import streamlit as st
import requests

# Configuración de la página
st.set_page_config(
    page_title="Predicción de Vehículos KNN",
    page_icon="🚗",
    layout="centered"
)

# Título
st.title("🚗 Clasificación de Vehículos")
st.write(
    "Sistema predictivo basado en el algoritmo "
    "K-Nearest Neighbors (KNN)"
)

st.divider()

# Formulario
st.subheader("Características del vehículo")

with st.form("formulario_vehiculo"):

    buying = st.selectbox(
        "Precio de compra",
        ["low", "med", "high", "vhigh"],
        format_func=lambda x: {
            "low": "Bajo",
            "med": "Medio",
            "high": "Alto",
            "vhigh": "Muy alto"
        }[x]
    )

    maint = st.selectbox(
        "Costo de mantenimiento",
        ["low", "med", "high", "vhigh"],
        format_func=lambda x: {
            "low": "Bajo",
            "med": "Medio",
            "high": "Alto",
            "vhigh": "Muy alto"
        }[x]
    )

    doors = st.selectbox(
        "Cantidad de puertas",
        ["2", "3", "4", "5"]
    )

    persons = st.selectbox(
        "Capacidad de pasajeros",
        ["2", "4", "more"],
        format_func=lambda x: {
            "2": "2 pasajeros",
            "4": "4 pasajeros",
            "more": "Más de 4 pasajeros"
        }[x]
    )

    lug_boot = st.selectbox(
        "Tamaño del maletero",
        ["small", "med", "big"],
        format_func=lambda x: {
            "small": "Pequeño",
            "med": "Mediano",
            "big": "Grande"
        }[x]
    )

    safety = st.selectbox(
        "Nivel de seguridad",
        ["low", "med", "high"],
        format_func=lambda x: {
            "low": "Bajo",
            "med": "Medio",
            "high": "Alto"
        }[x]
    )

    enviar = st.form_submit_button(
        "🔍 Realizar predicción",
        use_container_width=True
    )

# Procesar predicción
if enviar:

    datos = {
        "buying": buying,
        "maint": maint,
        "doors": doors,
        "persons": persons,
        "lug_boot": lug_boot,
        "safety": safety
    }

    try:

        API_URL = "https://api-knn.onrender.com/predecir"

        respuesta = requests.post(
            API_URL,
            json=datos,
            timeout=60
)

        respuesta.raise_for_status()

        resultado = respuesta.json()

        nombres = {
            "unacc": "No aceptable",
            "acc": "Aceptable",
            "good": "Bueno",
            "vgood": "Muy bueno"
        }

        st.divider()
        st.subheader("Resultado de la predicción")

        clase = resultado["prediccion"]

        st.success(
            f"Clasificación del vehículo: {nombres[clase]}"
        )

        st.metric(
            "Mejor valor de K",
            resultado["mejor_k"]
        )

        st.subheader("Probabilidades por clase")

        probabilidades = resultado["probabilidades"]

        for codigo, valor in probabilidades.items():
            st.write(f"**{nombres[codigo]}: {valor}%**")
            st.progress(float(valor) / 100)

    except requests.exceptions.RequestException as error:

        st.error(
            "No se pudo conectar con la API. "
            "Verifica que FastAPI esté ejecutándose."
        )
        st.caption(str(error))
