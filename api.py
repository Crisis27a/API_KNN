
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Literal
import pandas as pd
import joblib

# Crear la API
app = FastAPI(
    title="API Predictiva KNN",
    description="API para clasificar vehículos mediante KNN",
    version="1.0"
)

# Cargar el modelo y sus componentes
paquete = joblib.load("modelo_knn.pkl")

modelo = paquete["modelo"]
escalador = paquete["escalador"]
mejor_k = paquete["mejor_k"]
columnas = paquete["columnas"]
mapas = paquete["mapas"]

# Definir los datos que recibirá la API
class Vehiculo(BaseModel):

    buying: Literal["low", "med", "high", "vhigh"]
    maint: Literal["low", "med", "high", "vhigh"]
    doors: Literal["2", "3", "4", "5"]
    persons: Literal["2", "4", "more"]
    lug_boot: Literal["small", "med", "big"]
    safety: Literal["low", "med", "high"]


# Página principal
@app.get("/")
def inicio():
    return {
        "mensaje": "API KNN funcionando correctamente",
        "algoritmo": "K-Nearest Neighbors",
        "mejor_k": mejor_k
    }


# Endpoint para realizar predicciones
@app.post("/predecir")
def predecir(vehiculo: Vehiculo):

    # Convertir los datos recibidos
    datos = {
        "buying": mapas["buying_maint"][vehiculo.buying],
        "maint": mapas["buying_maint"][vehiculo.maint],
        "doors": mapas["doors"][vehiculo.doors],
        "persons": mapas["persons"][vehiculo.persons],
        "lug_boot": mapas["lug_boot"][vehiculo.lug_boot],
        "safety": mapas["safety"][vehiculo.safety]
    }

    # Crear DataFrame respetando el orden original
    entrada = pd.DataFrame([datos], columns=columnas)

    # Estandarizar los datos
    entrada_escalada = escalador.transform(entrada)

    # Realizar predicción
    prediccion = modelo.predict(entrada_escalada)[0]

    # Obtener probabilidades
    probabilidades = modelo.predict_proba(entrada_escalada)[0]

    # Organizar las probabilidades por clasificación
    detalle = {
        str(clase): round(float(probabilidad) * 100, 2)
        for clase, probabilidad in zip(
            modelo.classes_, probabilidades
        )
    }

    return {
        "algoritmo": "KNN",
        "mejor_k": mejor_k,
        "prediccion": str(prediccion),
        "probabilidades": detalle
    }
