# Migración neta en América Latina y el Caribe · WPP 2024
#
# Qué hace este script (proyecto DataQuest 2026)
# Estudia la tasa neta de migración (CNMR: migrantes netos por cada 1.000 habitantes) de 50 países y territorios de
# América Latina y el Caribe, con los datos de la ONU (WPP 2024, escenario medio), y propone una proyección hasta 2050.
# La propuesta se arma en cinco etapas, en este orden:
#   Etapa 1 · Regresión lineal: qué variables del año anterior ayudan a explicar la migración de este año y cuáles se descartan.
#   Etapa 2 · Proyección bayesiana: regresión jerárquica con bandas de incertidumbre hasta 2050.
#   Etapa 3 · Machine learning: Random Forest y XGBoost, comparados con la regresión lineal, Bayes y la persistencia
#             (repetir la migración del año anterior). Se mide el error en validación, en prueba y en un backtest recursivo.
#   Etapa 4 · ¿Nuestros modelos o la ONU?: backtest de vintages. Se toma la revisión de 2022 de la ONU (migration.txt), se mide
#             cuánto se equivocó frente a lo que hoy dice WPP 2024 y se compara con nuestros modelos en las mismas condiciones.
#             Esto se resuelve antes de mirar el futuro: primero hay que saber si los modelos son mejores o peores que la ONU.
#             (Las etapas 2 y 3 no pueden incluir a la ONU: WPP 2024 da 2019–2023 como estimación, no como proyección, y
#             compararla con "lo observado" sería compararla consigo misma. La única comparación válida es con una revisión pasada.)
#   Etapa 5 · Proyección 2024–2050 y mapa interactivo, con todos los modelos y la ONU lado a lado y ninguno como referencia.
# La ONU es un método más desde el principio: su proyección de WPP 2024 se carga junto con los datos (diccionario `proyecciones`)
# y entra con los modelos en las tablas y figuras de las etapas 4 y 5 (lista METODOS).
# Las proyecciones de los modelos son recursivas (cada año usa la CNMR predicha del año anterior) y con reversión a la media
# (la CNMR se acerca poco a poco al nivel de largo plazo de cada país). Ninguna se alimenta con datos proyectados por la ONU.
#
# Supuestos y limitaciones (para tenerlos presentes al leer los resultados)
# 1. Los datos de 1950 a 2023 son estimaciones de la ONU (WPP 2024), no conteos directos de migrantes: lo que aquí se
#    llama "observado" es esa serie estimada.
# 2. El script mide el error a un año adelante (validación y prueba), a cinco años recursivos (backtest 2019–2023) y a cuatro
#    años en el vintage (2020–2023), pero las proyecciones llegan a 2050. Un buen error a corto plazo no garantiza buenas
#    proyecciones a 27 años.
# 3. Con un solo predictor, los cinco modelos son cinco formas de usar CNMR_lag1: recta, recta con dispersión por país, o
#    árboles. Los hiperparámetros de Random Forest y XGBoost se fijaron de antemano y no se afinaron (solo las rondas de
#    XGBoost se eligen en validación; con un solo predictor, mtry queda en 1).
# 4. La validación (2014–2018) y la prueba (2019–2023) son solo 5 años cada una, con un único corte, y ese periodo incluye
#    el pico de 2018 de Colombia y la caída de Venezuela que se ven en la figura 09.
# 5. El RMSE no pondera por población: lo dominan territorios pequeños del Caribe con tasas extremas. Por eso el RMSE y el
#    MAE no dan el mismo ganador. POB_MIN_MILES = 0 los deja todos.
# 6. La regresión lineal y Bayes asumen la misma persistencia para todos los países y errores con forma de campana. Las
#    bandas bayesianas solo recogen la incertidumbre de la CNMR dentro de ese modelo, no la del escenario, y el ruido anual de
#    cada país tiene un piso (BAYES_ESCALA): en países estables como Brasil o México las bandas quedan mucho más anchas que su historia.
# 7. El descarte prueba una variable a la vez, con un solo año de rezago y relación lineal: puede dejar fuera variables
#    útiles con rezagos más largos o relaciones no lineales.
# 8. La ONU es otro modelo con sus propios supuestos. En la etapa 4 se mide contra lo que hoy dice WPP 2024, que también
#    es una estimación y puede cambiar en futuras revisiones. Hay una sola revisión (WPP 2022) con cuatro años (2020–2023) y 38
#    países, así que el veredicto es indicativo, no concluyente, y el "horizonte" h es en realidad el año calendario (h = 1 es
#    2020, ..., h = 4 es 2023): el efecto del horizonte y el del año (covid, flujo venezolano) no se pueden separar. Además
#    migration.txt es quinquenal: la proyección de la ONU queda plana dentro de cada quinquenio y la historia con la que se
#    entrenan los modelos en esa etapa es escalonada, a diferencia de la serie anual de las etapas 1 a 3.
# 9. Random Forest y XGBoost dependen de la semilla (SEMILLA = 2026); no se probaron otras.
# 10. En la reversión a la media, el nivel de largo plazo de cada país es la mediana de su CNMR histórica y la fuerza se
#    elige con 5 años de validación desde un solo origen: otro nivel o otra fuerza darían otras proyecciones.
# 11. La regresión lineal, Random Forest y XGBoost no tienen efecto por país (un solo modelo para todos): lo único que distingue
#    a un país de otro en sus proyecciones es su CNMR de partida y su nivel de largo plazo (la reversión a la media).
# Guía rápida
# Requisitos: Python 3 con numpy, pandas, matplotlib, statsmodels, scikit-learn, xgboost y plotly.
# Archivos de entrada (en CARPETA_DATOS): "Copia de WPP2024_Demographic_Indicators_Medium_csv.gz" (WPP 2024, escenario medio) y
# migration.txt (migración neta quinquenal de WPP 2022, solo para la etapa 4).
# Cómo correrlo: ajusta CARPETA_DATOS y ejecuta el archivo completo. Cada figura abre una ventana; al cerrarla sigue la siguiente.
# Salidas: tablas en consola, 10 figuras y el mapa interactivo (HTML, se abre en el navegador). Con GUARDAR_SALIDAS = True se
# guardan en CARPETA_SALIDA (tablas CSV, figuras PNG y PDF y el mapa). Los colores se eligen con PALETA.
# Figuras: 00 tabla de países incluidos · 01 importancia de las variables · 02 regresión lineal final · 03 bandas bayesianas · 04 error de los modelos e
# importancia por permutación · 05 error de población del backtest · 06 error frente a WPP 2024 por revisión de la ONU · 07 error
# por horizonte y efecto de la reversión · 08 error acumulado de migrantes de la región · 09 proyecciones por país · 10 migrantes
# netos acumulados 2024–2050.
# Glosario: CNMR = migrantes netos por cada 1.000 habitantes (positivo = llegan más de los que salen) · lag1 = valor del año
# anterior · persistencia = repetir la CNMR del año anterior · RMSE y MAE = error típico y error promedio sin signo (en puntos de
# CNMR) · R² = parte de la variación que explica el modelo · p-valor y Holm = prueba de significancia y su corrección por probar
# muchas variables · VIF = qué tan repetida está una variable con las demás · recursivo = cada año usa la predicción del anterior ·
# reversión a la media (lambda) = acercar la proyección al nivel de largo plazo del país (1 = sin reversión) · backtest = proyectar
# un pasado ya conocido para medir el error · vintage = revisión pasada de la ONU (WPP 2022) · WPP = World Population Prospects.
# %% CONFIGURACIÓN ----------------------------------------------------------
import gc
import json
import math
import tempfile
import warnings
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
plt.rcParams["figure.dpi"] = 110
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 200)

# Rutas
CARPETA_DATOS = Path("C:/Users/mttpd/OneDrive/Documents/FOLDER FOR BMO")
ARCHIVO_WPP = CARPETA_DATOS / "Copia de WPP2024_Demographic_Indicators_Medium_csv.gz"
CARPETA_SALIDA = CARPETA_DATOS / "salidas_LAC"

# Periodo
ANIO_INICIO = 1950  # primer año de la base
ANIO_CORTE = 2023  # último año observado
ANIO_FINAL = 2050  # último año que se proyecta

# Territorio
SUBREGIONES_LAC = ["Caribbean", "Central America", "South America"]
POB_MIN_MILES = 0  # 0 = todos; 100 = solo territorios con más de 100 mil habitantes

# Etapa 1: descarte de variables
ALPHA = 0.05  # una variable pasa si su p-valor es menor a esto
UMBRAL_VIF = 5  # un VIF mayor a esto significa que la variable está repetida
ERRORES_CLUSTER = True  # errores estándar agrupados por país
MEJORA_MIN = 0.005  # una variable entra a la selección si baja el RMSE de validación al menos 0.5 %
DESCARTE_TODAS = True  # True: la etapa 1 usa todas las variables numéricas de la base
MIN_COMPLETO = 0.9  # proporción mínima de datos no vacíos para entrar al descarte
# No entran al descarte: identificadores y códigos, la dependiente y las que ya traen la migración dentro
EXCLUIR_DESCARTE = ["LocID", "ParentID", "Time", "SDMX_code", "SortOrder", "LocTypeID", "VarID",
                    "CNMR", "NetMigrations", "PopChange", "PopGrowthRate", "DoublingTime"]
# Lista corta, solo si DESCARTE_TODAS = False
CANDIDATAS_CNMR = ["LEx", "LE15", "LE65", "LE80", "CDR", "MAC", "SRB",
                   "IMR", "Q5", "Q0040", "Q0060", "Q1550", "Q1560"]

# Etapa 3: machine learning
ANIO_TRAIN_HASTA = 2013  # entrenamiento: 1951–2013
ANIO_VALID_HASTA = 2018  # validación: 2014–2018; prueba: 2019–2023
SEMILLA = 2026  # fija el azar para que los resultados se repitan
PAISES_GRAFICO = ["COL", "MEX", "VEN", "BRA"]  # países que se dibujan en las figuras de proyección
ORDEN_MODELOS = ["Persistencia", "Regresión lineal", "Bayes", "Random Forest", "XGBoost"]
MODELOS_REVERSION = [m for m in ORDEN_MODELOS if m != "Persistencia"]  # la persistencia queda pura, como referencia mínima
METODOS = ["ONU"] + ORDEN_MODELOS  # la ONU es un método más en las etapas 4 y 5
SIN_REV = [f"{m} (sin reversión)" for m in MODELOS_REVERSION]  # los mismos modelos sin reversión (etapa 4)
# Nombres de los modelos tal como salen en las figuras (las figuras van en inglés)
EN_MODELO = {"Persistencia": "Persistence", "Regresión lineal": "Linear regression", "Bayes": "Bayesian",
             "Random Forest": "Random Forest", "XGBoost": "XGBoost", "ONU": "UN"}
EN_MODELO.update({f"{m} (sin reversión)": f"{EN_MODELO[m]} (no reversion)" for m in MODELOS_REVERSION})

# Reversión a la media: cada año la CNMR proyectada se acerca al nivel de largo plazo del país. Fracción de la distancia a ese
# nivel que se conserva cada año: valores que se prueban (1 = sin reversión). Se elige con la validación.
LAMBDAS_REVERSION = (0.95, 0.9, 0.8, 0.7, 0.6, 0.5)

# Etapa 4: revisiones pasadas de la ONU, como {año de la revisión: (archivo, último año que se toma como historia)}.
# migration.txt: migración neta quinquenal en miles de personas, con una columna por periodo ("2015-2020", ...); se convierte a
# CNMR anual con leer_migration_periodos. Corresponde a WPP 2022: la historia se corta en 2019, el último quinquenio completo
# estimado, y de 2020 en adelante se toma como la proyección de esa revisión (se evalúa contra 2020–2023).
# VERIFICAR: el control de alineación de la etapa 4 imprime Colombia 2020–2023 ≈ −3.5 por mil, es decir ≈ −0.9 millones por
# quinquenio, y no los −198 mil que decía el comentario anterior de este archivo; confirma las unidades y la fila de migration.txt.
ARCHIVOS_VINTAGE = {2022: (CARPETA_DATOS / "migration.txt", 2019)}
POB_GRANDE_MILES = 1000  # "países grandes" del RMSE: al menos 1 millón de habitantes en 2023 (la población va en miles)

# Etapa 2: regresión bayesiana
BAYES_TAU_BETA = 1.0  # qué tan abierto es el prior de los coeficientes
BAYES_GRID_ALFA = (0.1, 0.3, 1.0, 3.0, 10.0)  # qué tan distintos pueden ser los países entre sí: valores que se prueban
BAYES_SIMULACIONES = 2000  # trayectorias que se simulan
BAYES_ESCALA = (0.25, 4.0)  # mínimo y máximo de la escala de ruido de cada país, relativa al error típico global

# Paleta de colores: elige una con PALETA. Cada una define los colores de los métodos (líneas y barras), el color de acento y el
# neutro de las barras, el par de barras de validación y prueba, las subregiones, las siete clases del mapa (de mucha emigración
# a mucha inmigración) y el fondo, el mar y la tierra del mapa. Para una paleta propia, copia una y cambia los colores.
PALETA = "verde"  # "verde", "original", "daltonico" (segura para daltonismo), "sobrio", "vivo" o "tierra"
PALETAS = {
    "verde": dict(
        modelos={"ONU": "#12372A", "Persistencia": "#9AAE9F", "Regresión lineal": "#E3B23C", "Bayes": "#3B7EA1",
                 "Random Forest": "#2E9E6B", "XGBoost": "#D9694A"},
        acento="#2F8F5B", neutro="#B7C4BB", barras2=("#BFE3CF", "#2E9E6B"),
        sub={"Caribbean": "#D9694A", "Central America": "#E3B23C", "South America": "#2E9E6B"},
        mapa=["#7A2E1F", "#C4553A", "#F0B9A0", "#F4F1E8", "#B5DEC4", "#3FA06E", "#14573A"],
        fondo="#F8F7F0", mar="#E3EEEA", tierra="#D8D6C7"),
    "original": dict(
        modelos={"ONU": "#1F2933", "Persistencia": "#8a929b", "Regresión lineal": "#EDAE49", "Bayes": "#6C4AB6",
                 "Random Forest": "#00798C", "XGBoost": "#D1495B"},
        acento="#2E75B6", neutro="#B3B3B3", barras2=("#9FD3D6", "#00798C"),
        sub={"Caribbean": "#D1495B", "Central America": "#EDAE49", "South America": "#00798C"},
        mapa=["#7A1F2B", "#D1495B", "#F2B5A7", "#F6F1E7", "#9FD3D6", "#00798C", "#00495A"],
        fondo="#FBF9F4", mar="#E4ECEF", tierra="#D9D4C7"),
    "daltonico": dict(
        modelos={"ONU": "#222222", "Persistencia": "#999999", "Regresión lineal": "#E69F00", "Bayes": "#0072B2",
                 "Random Forest": "#009E73", "XGBoost": "#D55E00"},
        acento="#0072B2", neutro="#B3B3B3", barras2=("#56B4E9", "#0072B2"),
        sub={"Caribbean": "#D55E00", "Central America": "#E69F00", "South America": "#0072B2"},
        mapa=["#7F3B08", "#E08214", "#FDB863", "#F7F7F7", "#B2ABD2", "#8073AC", "#2D004B"],
        fondo="#FBF9F4", mar="#E4ECEF", tierra="#D9D4C7"),
    "sobrio": dict(
        modelos={"ONU": "#1B263B", "Persistencia": "#9AA5B1", "Regresión lineal": "#2E86AB", "Bayes": "#7B6D8D",
                 "Random Forest": "#3C8D78", "XGBoost": "#C26D4D"},
        acento="#3E6D8E", neutro="#BDBDBD", barras2=("#BFD3D8", "#5F95A3"),
        sub={"Caribbean": "#C26D4D", "Central America": "#C9A66B", "South America": "#3C8D78"},
        mapa=["#6B2D3A", "#B5616F", "#E3BFC1", "#F4F1EC", "#BFD3D8", "#5F95A3", "#2F5D6B"],
        fondo="#FAF8F5", mar="#E6ECEF", tierra="#DAD6CC"),
    "vivo": dict(
        modelos={"ONU": "#14213D", "Persistencia": "#8D99AE", "Regresión lineal": "#FCA311", "Bayes": "#7209B7",
                 "Random Forest": "#118AB2", "XGBoost": "#EF476F"},
        acento="#118AB2", neutro="#B3B3B3", barras2=("#9BD3E6", "#118AB2"),
        sub={"Caribbean": "#EF476F", "Central America": "#FFD166", "South America": "#118AB2"},
        mapa=["#8E0B3A", "#EF476F", "#FFB3C1", "#F8F4EC", "#9ADCF0", "#118AB2", "#064663"],
        fondo="#FBF9F4", mar="#E4ECEF", tierra="#D9D4C7"),
    "tierra": dict(
        modelos={"ONU": "#2B2118", "Persistencia": "#9C8F80", "Regresión lineal": "#C8963E", "Bayes": "#8A5A83",
                 "Random Forest": "#4F7F6B", "XGBoost": "#B5523B"},
        acento="#3F6C7D", neutro="#BDB5A8", barras2=("#B9CFC2", "#4F7F6B"),
        sub={"Caribbean": "#B5523B", "Central America": "#C8963E", "South America": "#4F7F6B"},
        mapa=["#5C2A1D", "#B5523B", "#E9BFA8", "#F5EFE4", "#B9CFC2", "#4F7F6B", "#2C4A3E"],
        fondo="#F7F1E6", mar="#DDE6E3", tierra="#D8CDB8"),
}
assert PALETA in PALETAS, f"PALETA debe ser una de {list(PALETAS)}"
P = {**PALETAS[PALETA], "texto": "#1F2933", "texto2": "#4a5560", "texto3": "#8a929b", "linea": "#C9C3B5"}
COLOR_MODELO, COLOR_SUB, PALETA_MAPA = P["modelos"], P["sub"], P["mapa"]
AZUL, GRIS = P["acento"], P["neutro"]

# Salidas
GUARDAR_SALIDAS = False  # True guarda figuras, tablas y mapa en CARPETA_SALIDA
DPI_FIGURAS = 300  # solo si se guarda
GUARDAR_PDF = True  # solo si se guarda
ABRIR_MAPA = True  # abre el mapa en el navegador al terminar

ETIQ_SUB = {"Caribbean": "Caribbean", "Central America": "Central America (incl. Mexico)",
            "South America": "South America"}  # etiquetas de las figuras (en inglés)

# Mapa
CORTES_MAPA = (2, 5, 10)  # límites de las clases de color (migración por cada 1.000 habitantes)

# %% DATOS · América Latina y el Caribe --------------------------------------------------------

# Deja solo los países y territorios de América Latina y el Caribe.
# Toma la base completa de WPP, se queda con el escenario medio entre 1950 y 2050, busca la subregión de cada país
# (Caribbean, Central America o South America) y marca cada año como "Estimación" (hasta 2023) o "Proyección".
# Si POB_MIN_MILES > 0 también quita los territorios pequeños.
def construir_lac(base):
    nombre_por_id = base.drop_duplicates("LocID").set_index("LocID")["Location"]

    filas = (base["ISO3_code"].notna() & (base["Variant"] == "Medium")
             & base["Time"].between(ANIO_INICIO, ANIO_FINAL))
    d = base[filas].copy()

    d["Subregion"] = d["ParentID"].map(nombre_por_id)
    d = d[d["Subregion"].isin(SUBREGIONES_LAC)].copy()
    if d.empty:
        subs = sorted(base.loc[base["LocTypeName"] == "Subregion", "Location"].unique())
        raise ValueError(f"No encontré subregiones de América Latina. Subregiones en la base: {subs}")

    if POB_MIN_MILES > 0:
        pob = d[d["Time"] == ANIO_CORTE].set_index("ISO3_code")["TPopulation1July"]
        d = d[d["ISO3_code"].isin(pob[pob >= POB_MIN_MILES].index)].copy()

    d["Etapa"] = np.where(d["Time"] > ANIO_CORTE, "Proyección", "Estimación")
    return d.sort_values(["ISO3_code", "Time"]).reset_index(drop=True)

# Arma la tabla para predecir: a cada país-año le pone la CNMR y los predictores del año anterior (los rezagos).
# El rezago solo cuenta si el año anterior existe. Con solo_completas = True deja únicamente las filas sin vacíos; con False
# conserva todas las que tengan CNMR y CNMR del año anterior. Devuelve la tabla y los nombres de las columnas que se usan
# para predecir (CNMR_lag1 y los predictores terminados en _lag1).
def preparar_ml(df, predictores, solo_completas=True):
    d = df.sort_values(["ISO3_code", "Time"]).copy()
    g = d.groupby("ISO3_code")
    consecutivo = (d["Time"] - g["Time"].shift(1)) == 1
    columnas = ["CNMR"] + predictores
    for c in columnas:
        d[f"{c}_lag1"] = g[c].shift(1).where(consecutivo)
    features = [f"{c}_lag1" for c in columnas]
    obligatorias = ["CNMR"] + (features if solo_completas else ["CNMR_lag1"])
    return d.dropna(subset=obligatorias).copy(), features

# Convierte una columna de la base en una tabla con los años en las filas y los países en las columnas.
def matriz_anio_pais(df, columna, anios):
    return df.pivot(index="Time", columns="ISO3_code", values=columna).reindex(list(anios))

# Lo contrario: pasa una tabla años × países a una lista de tres columnas (año, país, valor).
# Sirve para guardar resultados y para unir tablas.
def a_largo(df, valor):
    d = df.copy()
    d.index.name, d.columns.name = "Time", "ISO3_code"
    return d.stack().dropna().rename(valor).reset_index()

# Calcula las predicciones de un modelo sobre una tabla. Le pone el código del país como índice porque el modelo
# bayesiano necesita saber de qué país es cada fila.
def predecir(f, df, features):
    X = df[features].copy()
    X.index = df["ISO3_code"].to_numpy()
    return np.asarray(f(X), float)

# Guarda una tabla en CARPETA_SALIDA solo si GUARDAR_SALIDAS = True; si no, no hace nada.
def guardar_csv(df, nombre, **kw):
    if GUARDAR_SALIDAS:
        CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
        kw.setdefault("encoding", "utf-8-sig")
        df.to_csv(CARPETA_SALIDA / nombre, **kw)

# Guarda una figura (PNG y PDF) en CARPETA_SALIDA solo si GUARDAR_SALIDAS = True; si no, no hace nada.
def guardar(fig, nombre):
    if GUARDAR_SALIDAS:
        CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
        fig.savefig(CARPETA_SALIDA / f"{nombre}.png", dpi=DPI_FIGURAS, bbox_inches="tight")
        if GUARDAR_PDF:
            fig.savefig(CARPETA_SALIDA / f"{nombre}.pdf", bbox_inches="tight")

# Muestra las figuras abiertas y las cierra del todo. Sin el cierre, tkinter intenta borrar las imágenes de las figuras desde otro
# hilo (el de Random Forest con n_jobs = -1) y sale "RuntimeError: main thread is not in main loop".
def mostrar():
    plt.show()
    plt.close("all")
    gc.collect()

# Estilo común de los gráficos: cuadrícula suave y sin bordes.
def estilo(ax):
    ax.set_axisbelow(True)
    ax.grid(color="#E5E5E5", linewidth=0.8)
    ax.tick_params(length=0)
    for lado in ax.spines.values():
        lado.set_visible(False)

# Lee el archivo de WPP 2024 (escenario medio) y se queda con América Latina y el Caribe.
# lac_est son solo los años observados (hasta 2023): con eso se entrena y se prueba todo.
if not ARCHIVO_WPP.exists():
    raise FileNotFoundError(f"No encuentro {ARCHIVO_WPP}. Revisa CARPETA_DATOS en la configuración.")
base = pd.read_csv(ARCHIVO_WPP, compression="gzip", encoding="utf-8",
                   na_values=["", "NA"], keep_default_na=False, low_memory=False)
lac = construir_lac(base)
lac_est = lac[lac["Etapa"] == "Estimación"]

# Revisión rápida: cuántos países quedaron, en qué subregión están y que estén Colombia, México y Brasil
print(f"{lac['ISO3_code'].nunique()} países/territorios · {lac['Time'].min()}–{lac['Time'].max()}")
print(lac[lac["Time"] == ANIO_CORTE].groupby("Subregion")["Location"].apply(list).to_string())
assert {"COL", "MEX", "BRA"} <= set(lac["ISO3_code"]), "Falta Colombia, México o Brasil"
# RESULTADO:
# Quedan 50 países y territorios con datos de 1950 a 2050, repartidos en Caribe, Centroamérica (con México) y Sudamérica.
# Colombia, México y Brasil están en la base.

guardar_csv(lac, "LAC_base.csv", index=False, na_rep="NA")

# Tabla de los países y territorios que usa el análisis: código ISO3, nombre, subregión y población de ANIO_CORTE (miles).
# Sale directo de `lac`, así que respeta SUBREGIONES_LAC y POB_MIN_MILES: si cambias esos ajustes, la tabla cambia con ellos.
tabla_paises = (lac[lac["Time"] == ANIO_CORTE]
                .loc[:, ["ISO3_code", "Location", "Subregion", "TPopulation1July"]]
                .rename(columns={"ISO3_code": "ISO3", "Location": "País / territorio", "Subregion": "Subregión",
                                 "TPopulation1July": f"Población {ANIO_CORTE} (miles)"})
                .sort_values(["Subregión", "País / territorio"])
                .reset_index(drop=True))
tabla_paises.index += 1  # que la numeración empiece en 1
print(f"\nPaíses y territorios incluidos ({len(tabla_paises)}):")
print(tabla_paises.to_string(float_format=lambda v: f"{v:,.1f}"))
guardar_csv(tabla_paises, "LAC_paises.csv", index_label="N")

# Dibuja la tabla de países como figura (00): una tabla por subregión, una al lado de la otra.
def grafico_tabla_paises(tabla):
    subs = [sr for sr in SUBREGIONES_LAC if sr in set(tabla["Subregión"])]
    col_pob = tabla.columns[3]
    n_max = max((tabla["Subregión"] == sr).sum() for sr in subs)
    # Las figuras van en inglés, así que los títulos y encabezados quedan en inglés
    fig, ejes = plt.subplots(1, len(subs), figsize=(5.4 * len(subs), 1.8 + 0.28 * n_max))
    ejes = np.atleast_1d(ejes)
    for ax, sr in zip(ejes, subs):
        t = tabla[tabla["Subregión"] == sr]
        ax.axis("off")
        ax.set_title(f"{sr} ({len(t)})", fontsize=12, fontweight="bold", pad=8)
        celdas = [[r["ISO3"], r["País / territorio"], f"{r[col_pob]:,.0f}"] for _, r in t.iterrows()]
        tb = ax.table(cellText=celdas, colLabels=["ISO3", "Country / territory", f"Pop. {ANIO_CORTE} (thousands)"],
                      colWidths=[0.14, 0.52, 0.34], loc="upper center", cellLoc="left")
        tb.auto_set_font_size(False)
        tb.set_fontsize(8.5)
        tb.scale(1, 1.3)
        for (fila, col), celda in tb.get_celld().items():
            celda.set_edgecolor("#E5E5E5")
            if col == 2:
                celda.set_text_props(ha="right")
                celda._loc = "right"
            if fila == 0:
                celda.set_text_props(fontweight="bold")
                celda.set_facecolor("#EEF2F4")
    fig.suptitle(f"Countries and territories in the analysis ({len(tabla)})", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig

fig_paises = grafico_tabla_paises(tabla_paises)
guardar(fig_paises, "00_countries_table")
mostrar()

# Tablas año × país de la CNMR: real = lo observado hasta 2023, onu = la proyección de la ONU 2024–2050
real = matriz_anio_pais(lac[lac["Time"] <= ANIO_CORTE], "CNMR", range(ANIO_INICIO, ANIO_CORTE + 1))
onu = matriz_anio_pais(lac[lac["Time"] > ANIO_CORTE], "CNMR", range(ANIO_CORTE + 1, ANIO_FINAL + 1))
proyecciones = {"ONU": onu}  # proyecciones 2024–2050 por método (años × países): la ONU entra desde el inicio y la etapa 5 suma los modelos
nombres_iso = lac.drop_duplicates("ISO3_code").set_index("ISO3_code")["Location"].to_dict()

# Población de cada país (miles) a mitad y a comienzo de año. Llega hasta 2050: se usa la observada (hasta 2023) para
# convertir migración en número de personas y toda la serie para convertir la migración neta quinquenal de migration.txt
# en CNMR anual.
_pob = base[base["ISO3_code"].isin(real.columns) & (base["Variant"] == "Medium")
            & base["Time"].between(ANIO_INICIO, ANIO_FINAL + 1)]
pop_julio = matriz_anio_pais(_pob, "TPopulation1July", range(ANIO_INICIO, ANIO_FINAL + 2))
pop_enero = matriz_anio_pais(_pob, "TPopulation1Jan", range(ANIO_INICIO, ANIO_FINAL + 2))

# %% ETAPA 1 · REGRESIÓN LINEAL ----------------------------------------------------------------

# Regresión lineal (OLS) de y contra una o varias variables.
# fijos: variables que siempre van en el modelo (aquí, la CNMR del año anterior). efecto_anio = True agrega un efecto por
# año, para que las tendencias comunes a todos los países no se confundan con el efecto de la variable.
# Con ERRORES_CLUSTER = True los p-valores se calculan agrupando por país, porque las filas de un mismo país no son
# independientes entre sí. Devuelve el modelo ajustado (statsmodels).
def ajustar_ols(df, y, xs, grupo="ISO3_code", cluster=None, fijos=None, efecto_anio=False):
    cluster = ERRORES_CLUSTER if cluster is None else cluster
    cols = list(fijos or []) + list(xs)
    d = df[[y] + cols + [grupo] + (["Time"] if efecto_anio else [])].dropna()
    X = d[cols].astype(float)
    if efecto_anio:
        X = pd.concat([X, pd.get_dummies(d["Time"], prefix="anio", drop_first=True, dtype=float)], axis=1)
    modelo = sm.OLS(d[y].astype(float), sm.add_constant(X))
    if cluster:
        return modelo.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d[grupo])[0]})
    return modelo.fit()

# Una regresión por variable: y contra esa variable, con los controles de fijos y efecto_anio.
# Devuelve el coeficiente, el p-valor y r2, que es lo que la variable agrega al R² del modelo que solo tiene los controles.
def tabla_simple(df, y, variables, cluster=None, fijos=None, efecto_anio=False):
    filas = []
    for v in variables:
        if v not in df.columns:
            continue
        d = df.dropna(subset=[y, v] + list(fijos or []))
        if len(d) < 30:
            continue
        m = ajustar_ols(d, y, [v], cluster=cluster, fijos=fijos, efecto_anio=efecto_anio)
        solo_controles = ajustar_ols(d, y, [], cluster=False, fijos=fijos, efecto_anio=efecto_anio)
        filas.append({"dependiente": y, "variable": v, "n": int(m.nobs), "coeficiente": m.params[v],
                      "r2": m.rsquared - solo_controles.rsquared, "p_valor": m.pvalues[v]})
    if not filas:
        raise ValueError("Ninguna candidata tiene datos suficientes")
    t = pd.DataFrame(filas)
    t["significativa"] = t["p_valor"] < ALPHA
    t["menos_log10_p"] = -np.log10(np.maximum(t["p_valor"], 1e-300))
    return t.sort_values("r2", ascending=False).reset_index(drop=True)

# Calcula el VIF de cada variable: qué tan bien se puede explicar con las demás.
# Un VIF alto (mayor a UMBRAL_VIF) quiere decir que esa variable está repetida.
def vif_manual(X):
    vif = {}
    for v in X.columns:
        y = X[v].to_numpy(float)
        A = np.column_stack([np.ones(len(y)), X.drop(columns=v).to_numpy(float)])
        res = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
        with np.errstate(divide="ignore"):
            vif[v] = ((y - y.mean()) @ (y - y.mean())) / (res @ res)
    return pd.Series(vif)

# Quita las variables repetidas. Mientras alguna tenga VIF alto, saca la de menor R² entre las que pasan del
# umbral y vuelve a calcular. Devuelve las que quedan y las quitadas con su VIF.
def depurar_vif(df, variables, importancia, umbral=UMBRAL_VIF):
    X = df[variables].dropna().astype(float)
    if X.empty:
        raise ValueError("No quedan filas completas para calcular el VIF; sube MIN_COMPLETO")
    print(f"VIF con {len(X)} filas completas y {X.shape[1]} variables")
    quitadas = []
    while X.shape[1] > 1:
        v = vif_manual(X)
        if v.max() <= umbral:
            break
        malas = v.index[v > umbral]
        peor = importancia[malas].idxmin()
        quitadas.append((peor, round(float(v[peor]), 1)))
        X = X.drop(columns=peor)
    return list(X.columns), quitadas

# Ajusta el modelo múltiple y, si alguna variable no es significativa, quita la de mayor p-valor y vuelve a ajustar.
# Se detiene cuando todas tienen p < ALPHA. Devuelve el modelo, las variables que quedaron y las quitadas.
def eliminacion_hacia_atras(df, y, xs, alpha=ALPHA, fijos=None, efecto_anio=False):
    xs, quitadas = list(xs), []
    while True:
        modelo = ajustar_ols(df, y, xs, fijos=fijos, efecto_anio=efecto_anio)
        p = modelo.pvalues[xs]
        if (p < alpha).all() or len(xs) == 1:
            return modelo, xs, quitadas
        peor = p.idxmax()
        quitadas.append(peor)
        xs.remove(peor)

# Todo el descarte para una variable dependiente: regresiones una a una → se dejan las significativas →
# se quitan las repetidas (VIF) → modelo múltiple quitando por p-valor. Devuelve un diccionario con la tabla, el modelo
# y las listas de variables que se quedaron o se descartaron (y por qué).
def modelo_final(df, y, candidatas, fijos=None, efecto_anio=False):
    tabla = tabla_simple(df, y, candidatas, fijos=fijos, efecto_anio=efecto_anio)
    sig = tabla[tabla["significativa"]]
    fuera_sig = list(tabla.loc[~tabla["significativa"], "variable"])
    if sig.empty:
        print(f"[{y}] Ninguna variable candidata es significativa (p < {ALPHA}).")
        return {"y": y, "tabla": tabla, "modelo": None, "xs": [], "fuera_sig": fuera_sig,
                "fuera_vif": [], "fuera_p": []}
    importancia = sig.set_index("variable")["r2"]
    xs_vif, fuera_vif = depurar_vif(df, list(sig["variable"]), importancia)
    modelo, xs, fuera_p = eliminacion_hacia_atras(df, y, xs_vif, fijos=fijos, efecto_anio=efecto_anio)
    return {"y": y, "tabla": tabla, "modelo": modelo, "xs": xs, "fuera_sig": fuera_sig,
            "fuera_vif": fuera_vif, "fuera_p": fuera_p}

# Elige, de a una, las variables que bajan el error de validación. Parte de un modelo lineal con solo la CNMR del año
# anterior (persistencia) y agrega la variable que más baje el RMSE de validación (2014–2018, entrenando hasta 2013);
# se detiene cuando ninguna lo baja al menos MEJORA_MIN. Al final mide el RMSE en 2019–2023 (entrenando hasta 2018) con
# y sin las elegidas, sin usarlo para elegir. Devuelve las elegidas, la tabla de pasos y el RMSE de prueba.
def seleccion_por_validacion(d, candidatas):
    d = d.dropna(subset=["CNMR", "CNMR_lag1"] + candidatas)
    train = d[d["Time"] <= ANIO_TRAIN_HASTA]
    valid = d[(d["Time"] > ANIO_TRAIN_HASTA) & (d["Time"] <= ANIO_VALID_HASTA)]
    trainval = d[d["Time"] <= ANIO_VALID_HASTA]
    test = d[d["Time"] > ANIO_VALID_HASTA]
    if min(len(train), len(valid), len(test)) == 0:
        raise ValueError("No quedan filas para entrenar, validar o probar; revisa MIN_COMPLETO")

    def rmse(entrena, evalua, cols):
        m = LinearRegression().fit(entrena[cols], entrena["CNMR"])
        return float(np.sqrt(((evalua["CNMR"] - m.predict(evalua[cols])) ** 2).mean()))

    solo_lag, elegidas = ["CNMR_lag1"], []
    actual = rmse(train, valid, solo_lag)
    historial = [{"paso": "solo CNMR_lag1", "rmse_validacion": actual}]
    while len(elegidas) < len(candidatas):
        pruebas = {v: rmse(train, valid, solo_lag + elegidas + [v]) for v in candidatas if v not in elegidas}
        mejor = min(pruebas, key=pruebas.get)
        if pruebas[mejor] > actual * (1 - MEJORA_MIN):
            break
        elegidas.append(mejor)
        actual = pruebas[mejor]
        historial.append({"paso": f"+ {mejor}", "rmse_validacion": actual})
    prueba = {"solo CNMR_lag1": rmse(trainval, test, solo_lag),
              "con las elegidas": rmse(trainval, test, solo_lag + elegidas)}
    return elegidas, pd.DataFrame(historial), prueba

# Barras con el R² y el −log10(p) de cada regresión simple; azul si pasa el ALPHA, gris si no.
# Hace una figura por dependiente (en las dos barras cada variable está en la misma fila) y las devuelve en un diccionario.
def grafico_importancia(tabla):
    figuras = {}
    for dep in tabla["dependiente"].unique():
        t = tabla[tabla["dependiente"] == dep].sort_values("r2")
        color = [AZUL if x else GRIS for x in t["significativa"]]
        alto = min(11, max(4.5, 0.2 * len(t) + 1.8))
        fig, ejes = plt.subplots(1, 2, figsize=(13, alto), sharey=True)
        ejes[0].barh(t["variable"], t["r2"], color=color)
        ejes[0].set_title(f"{dep} · R² added by the variable", fontsize=10)
        ejes[1].barh(t["variable"], t["menos_log10_p"], color=color)
        ejes[1].axvline(-np.log10(ALPHA), linestyle="--", color="red")
        ejes[1].set_title(f"{dep} · −log10(p-value)  (red line: p = {ALPHA})", fontsize=10)
        ejes[0].tick_params(axis="y", labelsize=7 if len(t) > 25 else 10)
        for ax in ejes:
            estilo(ax)
        fig.suptitle(f"Importance of each variable (blue: p < {ALPHA}; gray: not significant)",
                     x=0.01, ha="left", fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        figuras[dep] = fig
    return figuras

# Tres paneles del modelo múltiple: coeficientes estandarizados con su intervalo,
# observado contra ajustado, y residuos contra ajustado.
def grafico_regresion_multiple(df, y, xs, modelo, nombre):
    d = df[[y] + xs + ["ISO3_code", "Subregion"]].dropna()
    d = d.loc[modelo.fittedvalues.index]

    cols = [y] + xs
    z = (d[cols] - d[cols].mean()) / d[cols].std()
    z["ISO3_code"] = d["ISO3_code"]
    m_z = ajustar_ols(z, y, xs)
    coef = m_z.params.drop("const")
    ci = m_z.conf_int().drop("const")
    lo, hi = ci.iloc[:, 0].to_numpy(), ci.iloc[:, 1].to_numpy()

    ajustados, residuos = modelo.fittedvalues, modelo.resid
    fig, ejes = plt.subplots(1, 3, figsize=(16, 5))

    ax = ejes[0]
    pos = np.arange(len(coef))
    ax.errorbar(coef.to_numpy(), pos, xerr=[coef.to_numpy() - lo, hi - coef.to_numpy()],
                fmt="o", color=AZUL, capsize=4)
    ax.axvline(0, linestyle="--", color="red")
    ax.set_yticks(pos)
    ax.set_yticklabels(coef.index)
    ax.set_title("Standardized coefficients (95 % CI)", fontsize=10)

    ax = ejes[1]
    for sub, color in COLOR_SUB.items():
        m = (d["Subregion"] == sub).to_numpy()
        ax.scatter(ajustados[m], d[y][m], s=8, alpha=0.3, color=color, label=ETIQ_SUB[sub])
    lim = [min(ajustados.min(), d[y].min()), max(ajustados.max(), d[y].max())]
    ax.plot(lim, lim, linestyle="--", color="red")
    ax.set_xlabel(f"{y} fitted")
    ax.set_ylabel(f"{y} observed")
    ax.set_title(f"Observed vs fitted (R² = {modelo.rsquared:.3f})", fontsize=10)
    ax.legend(frameon=False, fontsize=8, markerscale=2)

    ax = ejes[2]
    for sub, color in COLOR_SUB.items():
        m = (d["Subregion"] == sub).to_numpy()
        ax.scatter(ajustados[m], residuos[m], s=8, alpha=0.3, color=color)
    ax.axhline(0, linestyle="--", color="red")
    ax.set_xlabel(f"{y} fitted")
    ax.set_ylabel("Residual")
    ax.set_title("Residuals vs fitted", fontsize=10)

    for ax in ejes:
        estilo(ax)
    fig.suptitle(f"Multiple linear regression: {y} ~ " + " + ".join(xs), x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    guardar(fig, nombre)
    return fig

# 1.0 Variables candidatas
# Decide qué variables entran al descarte. Con DESCARTE_TODAS = True entran todas las numéricas de la base, menos las
# excluidas y las que tienen muchos vacíos.
if DESCARTE_TODAS:
    numericas = lac_est.select_dtypes("number")
    candidatas = [c for c in numericas.columns if c not in EXCLUIR_DESCARTE
                  and numericas[c].notna().mean() >= MIN_COMPLETO and numericas[c].nunique() > 1]
else:
    candidatas = CANDIDATAS_CNMR
print(f"Candidatas: {len(candidatas)}")
print(candidatas)

# 1.1 Tabla con el año anterior
# Cada variable pasa a ser su valor del año anterior (_lag1), que es lo que usan los modelos para predecir.
# La CNMR del año anterior siempre va en el modelo, así se mide lo que la variable agrega a la persistencia.
d_lag, _ = preparar_ml(lac_est, candidatas, solo_completas=False)
cand_lag = [f"{c}_lag1" for c in candidatas]
fijos = ["CNMR_lag1"]

# 1.2 Descarte
# CNMR de este año ~ CNMR del año anterior + variable del año anterior + efecto del año. Pasan las que dan p < ALPHA;
# después se quitan las repetidas (VIF) y se arma el modelo múltiple quitando por p-valor.
res = modelo_final(d_lag, "CNMR", cand_lag, fijos=fijos, efecto_anio=True)
tabla_importancia = res["tabla"]
print("\n=== CNMR ~ CNMR del año anterior + variable del año anterior + año (una variable a la vez) ===")
print(tabla_importancia.round(5))
# Comprobación por comparaciones múltiples: como se prueban 49 variables, algunas salen significativas por azar. La
# corrección de Holm ajusta los p-valores por ese hecho y dice cuántas siguen siendo significativas. Solo se imprime como
# verificación del descarte: no cambia qué variables pasan.
p_holm = multipletests(tabla_importancia["p_valor"], method="holm")[1]
print(f"\nVariables con p < {ALPHA}: {int((tabla_importancia['p_valor'] < ALPHA).sum())} de {len(tabla_importancia)} "
      f"· con la corrección de Holm: {int((p_holm < ALPHA).sum())} · menor p ajustado: {p_holm.min():.3f}")
# RESULTADO:
# Se probaron 49 variables, cada una con 3.650 filas país-año. Con errores agrupados por país pasan cinco (p < 0.05):
# CBR_lag1 (p = 0.012), TFR_lag1 (0.021), NatChangeRT_lag1 (0.021), MedianAgePop_lag1 (0.023) y NRR_lag1 (0.026). Todas
# agregan muy poco al R²: entre 0.0005 y 0.0008. MedianAgePop tiene coeficiente positivo (+0.10) y las otras cuatro
# negativo (por ejemplo TFR −0.41 y NRR −1.12): más fecundidad el año anterior va con menos migración neta, y un país más
# viejo con más. Las demás 44 (mortalidad, esperanza de vida, población, muertes) no pasan. PopDensity se queda cerca
# (p = 0.091). Como se hicieron 49 pruebas, con α = 0.05 se esperan ≈ 2.5 falsas alarmas: con la corrección de Holm el
# menor p ajustado es ≈ 0.58 (0.0119 × 49) y ninguna de las cinco sobrevive.

print("\nVariables que se quedan                    :", res["xs"])
print("No significativas (p >= ALPHA)             :", res["fuera_sig"])
print("Descartadas por colinealidad (variable, VIF):", res["fuera_vif"])
print("Descartadas por p en el modelo múltiple     :", res["fuera_p"])
if res["modelo"] is not None:
    m = res["modelo"]
    coef = pd.DataFrame({"coef": m.params, "ee": m.bse, "p": m.pvalues})
    print(coef[~coef.index.str.startswith("anio_")].round(4))
    print(f"R² = {m.rsquared:.4f} · n = {int(m.nobs)}")
    if len(res["xs"]) > 1:
        print("\nVIF finales:\n", vif_manual(d_lag[res["xs"]].dropna()).round(2))
# RESULTADO:
# De las cinco, TFR (VIF 51.4), NatChangeRT (24.3) y CBR (11.8) se quitan por repetidas, porque miden casi lo mismo.
# NRR sale por p en el modelo múltiple. Se queda solo MedianAgePop_lag1. El modelo es
# CNMR = −2.32 + 0.852·CNMR_lag1 + 0.100·MedianAgePop_lag1, con R² = 0.7404 y n = 3.650 (incluye el efecto de año, por eso
# no es comparable directo con el R² de 0.730 de la figura 02). La CNMR del año anterior pesa muchísimo (p < 0.0001,
# error estándar 0.046) y MedianAgePop apenas entra (p = 0.023).

# 1.3 Selección por validación
# De las que sobrevivieron, se quedan solo las que bajan el error de validación (regresión lineal, entrenando hasta 2013
# y validando 2014–2018). El RMSE de 2019–2023 se muestra al final, pero no se usa para elegir.
elegidas, historial, prueba = seleccion_por_validacion(d_lag, res["xs"])
print("\n=== Selección por validación ===")
print(historial.round(4))
print("RMSE de prueba:", {k: round(v, 4) for k, v in prueba.items()})
print("Variables elegidas:", elegidas)
# RESULTADO:
# Con solo CNMR_lag1 el RMSE de validación (2014–2018) es 17.912. Agregar MedianAgePop_lag1 no lo baja al menos 0.5 %, así
# que no entra y `elegidas` queda vacío. En 2019–2023 el RMSE de prueba es 15.9985 en los dos casos, porque es el mismo
# modelo. MedianAgePop es significativa dentro de la muestra, pero no ayuda a predecir fuera de ella.

# Variables que elige la etapa 1 (sin el sufijo _lag1). Quedan como resultado del descarte; las etapas 2 y 3 no las usan
# (ver 2.0).
VARIABLES_MODELO = [v[:-5] for v in elegidas]
guardar_csv(tabla_importancia, "regresiones_simples_LAC.csv", index=False)
guardar_csv(historial, "seleccion_por_validacion_LAC.csv", index=False)
guardar_csv(pd.DataFrame({"variable": VARIABLES_MODELO}), "variables_seleccionadas_LAC.csv", index=False)

# 1.4 Gráficos
# 01 importancia de las variables · 02 modelo lineal final
for dep, fig in grafico_importancia(tabla_importancia).items():
    guardar(fig, f"01_variable_importance_{dep}")
mostrar()
# RESULTADO (figura 01):
# Cinco variables salen significativas (p < 0.05): MedianAgePop_lag1, NRR_lag1, CBR_lag1, TFR_lag1 y NatChangeRT_lag1,
# con p entre 0.012 y 0.026. Todas son de fecundidad y estructura de edad, así que dicen casi lo mismo. Aun así, lo que
# cada una agrega al R² es menos de 0.0009 (0.09 %): ser significativa no la vuelve útil. Las otras 44 variables
# (mortalidad, esperanza de vida, población y muertes) no se distinguen de cero. Con tantas pruebas a la vez, un par de
# significativas por puro azar es de esperarse.

modelo_lineal = ajustar_ols(d_lag, "CNMR", fijos + elegidas)
_ = grafico_regresion_multiple(d_lag, "CNMR", fijos + elegidas, modelo_lineal, "02_multiple_regression_CNMR")
mostrar()
# RESULTADO (figura 02):
# El modelo final es CNMR ~ CNMR_lag1 y tiene R² = 0.730. El coeficiente estandarizado está cerca de 0.85 (IC 95 %
# aproximado de 0.77 a 0.94): la mayor parte de la migración de este año se explica con la del año anterior. Observado vs
# ajustado sigue bien la diagonal en el centro, pero hay puntos muy lejos, sobre todo del Caribe. Los residuos no tienen
# varianza constante: se abren cuando el ajustado está cerca de 0, que es donde están los territorios chicos y volátiles.

# %% ETAPA 2 · PROYECCIÓN BAYESIANA ------------------------------------------------------------

# Proyecta hacia adelante año por año: para predecir el año t usa la CNMR predicha en t−1 (el único predictor es la CNMR del
# año anterior). Si se da `media` y lam < 1, cada predicción se acerca al nivel de largo plazo del país:
# nueva = media + lam × (predicción − media). Devuelve una tabla años × países.
def proyectar_recursivo(predictor, cnmr_inicial, anio_ini, anio_fin, media=None, lam=1.0):
    estado, salida = cnmr_inicial.copy(), {}
    for a in range(anio_ini, anio_fin + 1):
        X = estado.rename("CNMR_lag1").dropna().to_frame()
        pred = pd.Series(predictor(X), index=X.index)
        if media is not None and lam < 1:
            m = media.reindex(pred.index)
            pred = (m + lam * (pred - m)).fillna(pred)
        salida[a] = pred
        estado = pred
    return pd.DataFrame(salida).T

# Nivel de largo plazo de cada país: la mediana de su CNMR hasta el año dado. Es el nivel al que se acercan las proyecciones.
def media_pais(d, hasta):
    return d[d["Time"] <= hasta].groupby("ISO3_code")["CNMR"].median()

# Raíz del error cuadrático medio de una tabla o serie de errores
def rmse_serie(x):
    return float(np.sqrt((np.asarray(x, float) ** 2).mean()))

# Elige cuánta reversión a la media usar. Proyecta de forma recursiva los años de validación (los siguientes a `anio_train`,
# hasta `anio_valid`) con cada valor de lambda y se queda con el de menor RMSE contra lo observado (`real_mat`, años ×
# países). Entre los valores se incluye 1.0 (sin reversión): si ninguna reversión ayuda, gana 1.0. Devuelve el valor elegido y
# el RMSE de cada opción.
def elegir_lambda(predictor, d, anio_train, anio_valid, real_mat):
    media = media_pais(d, anio_train)
    origen = d[d["Time"] == anio_train].set_index("ISO3_code")["CNMR"]
    anios = list(range(anio_train + 1, anio_valid + 1))
    rmse_por_lam = {}
    for lam in (1.0,) + tuple(LAMBDAS_REVERSION):
        p = proyectar_recursivo(predictor, origen, anios[0], anios[-1], media, lam)
        rmse_por_lam[lam] = rmse_serie((p - real_mat.loc[anios].reindex(columns=p.columns)).stack())
    return min(rmse_por_lam, key=rmse_por_lam.get), rmse_por_lam

# Regresión bayesiana. CNMR de este año = nivel global + nivel propio del país + efecto de cada variable
# del año anterior + ruido. Los niveles de los países se "encogen" hacia el promedio (jerárquico), más cuando el país
# tiene pocos datos. No usa MCMC: la posterior sale con fórmulas cerradas, así que es rápido. Los países más
# ruidosos pesan menos.
class BayesJerarquico:

    def __init__(self, features, tau_beta=None, grid_alfa=None, a0=2.0, b0=1.0):
        self.features = list(features)
        self.tau_beta = BAYES_TAU_BETA if tau_beta is None else tau_beta
        self.grid_alfa = BAYES_GRID_ALFA if grid_alfa is None else grid_alfa
        self.a0, self.b0 = a0, b0

    # Prueba varios valores de qué tan distintos pueden ser los países entre sí (BAYES_GRID_ALFA), se queda con el que
    # mejor explica los datos y calcula la posterior.
    def _posterior(self, D, y, w):
        Dw, yw = D * w[:, None], y * w
        G, b, yy, n = Dw.T @ Dw, Dw.T @ yw, yw @ yw, len(y)
        an = self.a0 + n / 2
        mejor = None
        for tau_a in self.grid_alfa:
            prec0 = np.r_[1 / 100.0, np.full(self._p, 1 / self.tau_beta ** 2), np.full(self._C, 1 / tau_a ** 2)]
            Lam = np.diag(prec0) + G
            mu = np.linalg.solve(Lam, b)
            bn = self.b0 + 0.5 * (yy - b @ mu)
            logml = (-0.5 * n * math.log(2 * math.pi) + 0.5 * (np.log(prec0).sum() - np.linalg.slogdet(Lam)[1])
                     + self.a0 * math.log(self.b0) - an * math.log(bn) + math.lgamma(an) - math.lgamma(self.a0))
            if mejor is None or logml > mejor["logml"]:
                mejor = {"logml": logml, "tau_alfa": tau_a, "mu": mu, "Lam": Lam, "an": an, "bn": bn}
        return mejor

    # Ajusta en dos pasadas: la primera mide qué tan ruidoso es cada país y la segunda vuelve a ajustar dándole
    # menos peso a los más ruidosos.
    def fit(self, df):
        X, y = df[self.features].to_numpy(float), df["CNMR"].to_numpy(float)
        self.paises = sorted(df["ISO3_code"].unique())
        self.idx = {c: i for i, c in enumerate(self.paises)}
        self._p, self._C = X.shape[1], len(self.paises)
        self.mu_x, self.sd_x = X.mean(0), np.where(X.std(0) > 0, X.std(0), 1.0)
        c = df["ISO3_code"].map(self.idx).to_numpy()
        D = np.zeros((len(y), 1 + self._p + self._C))
        D[:, 0] = 1.0
        D[:, 1:1 + self._p] = (X - self.mu_x) / self.sd_x
        D[np.arange(len(y)), 1 + self._p + c] = 1.0

        post = self._posterior(D, y, np.ones(len(y)))
        resid = y - D @ post["mu"]
        r = np.ones(self._C)
        for k in range(self._C):
            if (c == k).sum() >= 5:
                r[k] = resid[c == k].std()
        r = np.clip(r / np.sqrt((resid ** 2).mean()), *BAYES_ESCALA)
        post = self._posterior(D, y, 1 / r[c])

        self.r = {pais: r[i] for i, pais in enumerate(self.paises)}
        self.tau_alfa, self.mu, self.an, self.bn = post["tau_alfa"], post["mu"], post["an"], post["bn"]
        self.Sigma = np.linalg.inv(post["Lam"])
        return self

    # Predicción puntual con la media de la posterior. Si el país no estaba en el entrenamiento usa solo el nivel global.
    def predict(self, X):
        Z = (X[self.features].to_numpy(float) - self.mu_x) / self.sd_x
        alfa = np.array([self.mu[1 + self._p + self.idx[c]] if c in self.idx else 0.0 for c in X.index])
        return self.mu[0] + Z @ self.mu[1:1 + self._p] + alfa

    # Saca S combinaciones posibles de parámetros de la posterior (sirven para dibujar la incertidumbre).
    def muestrear(self, S, rng):
        sigma2 = self.bn / rng.gamma(self.an, size=S)
        L = np.linalg.cholesky(self.Sigma)
        beta = self.mu + np.sqrt(sigma2)[:, None] * (rng.standard_normal((S, self.mu.size)) @ L.T)
        return np.sqrt(sigma2), beta

    # Tabla con el efecto de cada variable: media, desviación, intervalo de credibilidad del 95 % y probabilidad de que sea positivo.
    def resumen(self, S=4000, semilla=None):
        rng = np.random.default_rng(SEMILLA if semilla is None else semilla)
        sigma, beta = self.muestrear(S, rng)
        b = beta[:, :1 + self._p]
        return pd.DataFrame({"media": b.mean(0), "sd": b.std(0),
                             "IC95_inf": np.quantile(b, 0.025, axis=0), "IC95_sup": np.quantile(b, 0.975, axis=0),
                             "P(coef>0)": (b > 0).mean(0)},
                            index=["intercepto global"] + self.features)

# Proyecta la CNMR año por año muchas veces (S trayectorias). Cada trayectoria usa unos parámetros distintos
# sacados de la posterior y le suma ruido anual, así se ve cuánto puede variar el resultado. Si se da `mu_largo` y lam < 1,
# el valor esperado de cada año se acerca al nivel de largo plazo del país (reversión a la media). Solo contempla la CNMR del
# año anterior como predictor. Devuelve un arreglo (trayectorias × años × países) y la lista de países.
def simular_bayes(modelo, cnmr_inicial, anio_ini, anio_fin, S, semilla, mu_largo=None, lam=1.0):
    assert modelo._p == 1, "la simulación solo contempla CNMR_lag1 como predictor"
    rng = np.random.default_rng(semilla)
    sigma, beta = modelo.muestrear(S, rng)
    paises = [c for c in cnmr_inicial.index if c in modelo.idx]
    alfa = beta[:, 2 + np.array([modelo.idx[c] for c in paises])]
    escala = np.array([modelo.r[c] for c in paises])
    mu = mu_largo.reindex(paises).to_numpy(float)[None, :] if mu_largo is not None else None
    estado = np.tile(cnmr_inicial.reindex(paises).to_numpy(float), (S, 1))
    salida = np.empty((S, anio_fin - anio_ini + 1, len(paises)))
    for k in range(anio_fin - anio_ini + 1):
        zs = (estado - modelo.mu_x[0]) / modelo.sd_x[0]
        media = beta[:, [0]] + beta[:, [1]] * zs + alfa
        if mu is not None and lam < 1:
            media = np.where(np.isnan(mu), media, mu + lam * (media - mu))
        estado = media + sigma[:, None] * escala[None, :] * rng.standard_normal(media.shape)
        salida[:, k, :] = estado
    return salida, paises

# Proyección bayesiana por país: mediana, bandas del 80 % y 95 % y observado.
def grafico_bandas(real, bandas, paises, nombres, nombre):
    n = len(paises)
    fig, ejes = plt.subplots(int(np.ceil(n / 2)), min(2, n), figsize=(13, 4 * int(np.ceil(n / 2))), squeeze=False)
    c = COLOR_MODELO["Bayes"]
    for ax, iso in zip(ejes.ravel(), paises):
        ax.plot(real.loc[1990:].index, real.loc[1990:, iso], color="black", linewidth=1.6, label="Observed")
        ax.fill_between(bandas[0.5].index, bandas[0.025][iso], bandas[0.975][iso], color=c, alpha=0.12, label="95 % interval")
        ax.fill_between(bandas[0.5].index, bandas[0.1][iso], bandas[0.9][iso], color=c, alpha=0.25, label="80 % interval")
        ax.plot(bandas[0.5].index, bandas[0.5][iso], color=c, linewidth=1.8, label="Bayesian (median)")
        ax.axvline(ANIO_CORTE + 0.5, color=P["linea"], linestyle=":")
        ax.axhline(0, color=P["linea"], linewidth=0.8)
        ax.set_title(nombres.get(iso, iso), fontsize=11)
        ax.set_ylabel("CNMR (per 1,000 pop.)")
        estilo(ax)
    for ax in ejes.ravel()[n:]:
        ax.set_visible(False)
    handles, labels = ejes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.suptitle("Bayesian projection of net migration with credible intervals (mean reversion included)",
                 x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    guardar(fig, nombre)
    return fig

# Entrena los cinco modelos: Persistencia (repite el valor del año anterior), regresión lineal, Bayes,
# Random Forest y XGBoost. Si se le da `valid`, XGBoost elige cuántas rondas usar parando cuando deja de mejorar en
# validación; si no, usa las rondas que ya se eligieron. Devuelve una función de predicción por modelo,
# los modelos ajustados y las rondas de XGBoost.
def ajustar_modelos(train, features, rondas_xgb=None, valid=None):
    X, y = train[features], train["CNMR"]
    lin = LinearRegression().fit(X, y)
    bayes = BayesJerarquico(features).fit(train)
    rf = RandomForestRegressor(n_estimators=400, max_features=min(3, len(features)),
                               min_samples_leaf=10, random_state=SEMILLA, n_jobs=-1).fit(X, y)
    if valid is not None:
        xgb = XGBRegressor(objective="reg:squarederror", learning_rate=0.05, max_depth=3,
                           subsample=0.85, colsample_bytree=0.9, n_estimators=600,
                           early_stopping_rounds=30, random_state=SEMILLA, n_jobs=2)
        xgb.fit(X, y, eval_set=[(valid[features], valid["CNMR"])], verbose=False)
        rondas_xgb = int(xgb.best_iteration) + 1
    else:
        xgb = XGBRegressor(objective="reg:squarederror", learning_rate=0.05, max_depth=3,
                           subsample=0.85, colsample_bytree=0.9, n_estimators=rondas_xgb,
                           random_state=SEMILLA, n_jobs=2).fit(X, y)
    predictores = {"Persistencia": lambda Z: Z["CNMR_lag1"].to_numpy(float),
                   "Regresión lineal": lin.predict, "Bayes": bayes.predict,
                   "Random Forest": rf.predict, "XGBoost": xgb.predict}
    return predictores, {"lin": lin, "bayes": bayes, "rf": rf, "xgb": xgb}, rondas_xgb

# 2.0 Datos para las etapas 2 a 5
# Los modelos predicen la CNMR de este año solo con la CNMR del año anterior, sin otras variables. Crea los rezagos y
# separa por años: entrenamiento hasta 2013, validación 2014–2018 y prueba 2019–2023.
if VARIABLES_MODELO:
    print("AVISO: la etapa 1 eligió", VARIABLES_MODELO, "pero no se usan: para proyectar después de 2023 harían falta sus "
          "valores futuros, y los únicos que existen son proyecciones de la ONU.")
print("Predictores usados en las etapas 2 a 5: ninguno, solo CNMR_lag1")
# RESULTADO:
# Las etapas 2 a 5 usan un solo predictor, CNMR_lag1 (la migración del año anterior). Esto se decidió con lo que mostró
# la etapa 1:
# 1) Casi nada explica la migración más allá de la del año anterior: CNMR_lag1 sola explica R² ≈ 0.73 y cada una de las
#    cinco variables significativas agrega menos de 0.0009.
# 2) La significancia no se sostiene: de 49 variables, solo 5 pasan p < 0.05 con errores agrupados por país; y con la
#    corrección de Holm por probar 49 variables ninguna sobrevive (menor p ajustado ≈ 0.58).
# 3) Las cinco son casi la misma señal (fecundidad y edad): TFR, NatChangeRT y CBR tenían VIF de 51.4, 24.3 y 11.8 y NRR
#    salió por p en el modelo múltiple. Solo quedó MedianAgePop_lag1.
# 4) MedianAgePop_lag1 no mejora fuera de la muestra: no baja el RMSE de validación (17.912) al menos 0.5 %.
# 5) Aunque alguna hubiera servido, proyectar 2024–2050 con ella exigiría su valor futuro, y el único que existe es la
#    proyección de la ONU: el modelo dejaría de ser independiente de la ONU, justo lo que la etapa 4 quiere comparar.
# Ninguna proyección usa datos de la ONU: todas arrancan de la CNMR observada en 2023.

ml, features = preparar_ml(lac_est, [])
train = ml[ml["Time"] <= ANIO_TRAIN_HASTA]
valid = ml[(ml["Time"] > ANIO_TRAIN_HASTA) & (ml["Time"] <= ANIO_VALID_HASTA)]
test = ml[ml["Time"] > ANIO_VALID_HASTA]
print(f"Filas -> entrenamiento: {len(train)} | validación: {len(valid)} | prueba: {len(test)}")

# Los cinco modelos entrenados con 1951–2013 (XGBoost elige aquí sus rondas con la validación 2014–2018). Se usan en 2.1 (la
# reversión a la media de Bayes) y en la etapa 3.
pred_val, modelos_val, rondas_xgb = ajustar_modelos(train, features, valid=valid)

# cnmr_2023: la última CNMR observada, de donde parten todas las proyecciones.
cnmr_2023 = lac[lac["Time"] == ANIO_CORTE].set_index("ISO3_code")["CNMR"]
anios_proy = list(range(ANIO_CORTE + 1, ANIO_FINAL + 1))

# 2.1 Ajuste bayesiano
# Ajusta el modelo con todos los datos observados e imprime el efecto de cada variable (por cada desviación estándar)
# con su intervalo de credibilidad.
bayes = BayesJerarquico(features).fit(ml)
tabla_bayes = bayes.resumen()
print("\n=== Regresión bayesiana jerárquica ===")
print(f"sd a priori de los interceptos por país elegida por verosimilitud marginal: {bayes.tau_alfa}")
if bayes.tau_alfa in (min(BAYES_GRID_ALFA), max(BAYES_GRID_ALFA)):
    print("AVISO: el valor elegido está en el borde de BAYES_GRID_ALFA")
print(tabla_bayes.round(3))
# RESULTADO:
# El intercepto global es −1.59 (IC 95 % de −1.82 a −1.37). El coeficiente de CNMR_lag1 es 14.62 (IC 95 % de 14.44 a 14.80,
# P(coef > 0) = 1): la CNMR de este año sube ≈ 14.6 por cada desviación estándar de la del año anterior (el predictor va
# estandarizado, por eso no se compara directo con el 0.852 de la regresión lineal). La sd a priori de los interceptos por
# país quedó en 0.1, el valor más bajo que se probó: los datos no piden diferencias de nivel entre países una vez se
# controla por la CNMR del año anterior, y el modelo funciona casi como una sola regresión con dispersión propia por país.
# Por eso salta el aviso del borde de BAYES_GRID_ALFA.

# Reversión a la media del modelo bayesiano: con el modelo entrenado hasta 2013, proyecta de forma recursiva 2014–2018 con cada
# valor de lambda (1 = sin reversión) y se queda con el de menor RMSE contra lo observado. La tabla de RMSE por lambda de todos
# los modelos se imprime en 3.1.
lam_bayes, rmse_lam_bayes = elegir_lambda(pred_val["Bayes"], ml, ANIO_TRAIN_HASTA, ANIO_VALID_HASTA, real)
print(f"\nReversión a la media (Bayes): lambda elegido = {lam_bayes}")
# RESULTADO:
# Con el modelo entrenado hasta 2013, la reversión casi no cambia el error de 2014–2018: el RMSE pasa de 16.145 (lambda = 1, sin
# reversión) a 16.072 con lambda = 0.95, el mejor (−0.5 %). Con más reversión empeora (lambda = 0.5: 17.245). La curva es plana
# entre 0.9 y 1, así que el lambda elegido está poco definido con solo 5 años de validación.

# 2.2 Simulación de trayectorias
# Simula BAYES_SIMULACIONES trayectorias de la CNMR hasta 2050, con reversión a la media, y calcula las bandas
# (2.5 %, 10 %, 50 %, 90 % y 97.5 %).
mu_fin = media_pais(ml, ANIO_CORTE)
sim, paises_sim = simular_bayes(bayes, cnmr_2023, ANIO_CORTE + 1, ANIO_FINAL, BAYES_SIMULACIONES, SEMILLA, mu_fin, lam_bayes)
niveles_q = (0.025, 0.1, 0.5, 0.9, 0.975)
bandas = {q: pd.DataFrame(np.nanquantile(sim, q, axis=0), index=anios_proy, columns=paises_sim) for q in niveles_q}

# 2.3 Figuras
# Guarda las tablas (si GUARDAR_SALIDAS = True) y dibuja las bandas por país (03).
guardar_csv(tabla_bayes, "bayes_coeficientes_LAC.csv")
guardar_csv(pd.concat([a_largo(bandas[q], "CNMR").assign(cuantil=q) for q in niveles_q]),
            "bayes_bandas_CNMR_LAC.csv", index=False)

_ = grafico_bandas(real, bandas, [p for p in PAISES_GRAFICO if p in paises_sim], nombres_iso, "03_bayes_bands_by_country")
mostrar()
# RESULTADO (figura 03):
# Mediana y bandas de la CNMR proyectada con Bayes (reversión a la media incluida). Colombia: parte de ≈ 2.5 en 2024, cruza 0
# hacia 2036 y llega a ≈ −0.7 en 2050 (banda del 80 %: de ≈ −5.5 a +4; del 95 %: de ≈ −8 a +7). México: baja de ≈ −0.9 a ≈ −2.7
# (80 %: de ≈ −7.5 a +2): la reversión lo lleva hacia su mediana histórica y lo aleja de lo reciente. Venezuela: de ≈ −3.6 a ≈ −2
# con bandas enormes (80 %: de ≈ −11 a +7). Brasil: de ≈ −1 a ≈ −0.5 (80 %: de ≈ −5.4 a +4). Las bandas tienen casi el mismo
# ancho en los cuatro países, también en los estables: desde 1990 Brasil se movió entre −1.4 y +0.1 y aun así su banda del 80 %
# cubre ≈ ±5. Parece venir del piso de la escala de ruido (BAYES_ESCALA = 0.25 veces el error típico global, que dominan los
# territorios del Caribe): las bandas dicen más sobre ese piso que sobre la incertidumbre propia de cada país. Con un piso menor
# (por ejemplo 0.05) saldrían bandas más ajustadas en los países estables; no se probó y cambiaría todos los resultados bayesianos.

# %% ETAPA 3 · MACHINE LEARNING ----------------------------------------------------------------

# Tres medidas de error de un modelo: RMSE (error típico), MAE (error promedio sin signo) y R².
# El R² usa la media del propio conjunto que se está evaluando.
def metricas(y, pred, nombre):
    # R² fuera de muestra: usa la media del propio subconjunto evaluado
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    sse = ((y - pred) ** 2).sum()
    return {"modelo": nombre, "RMSE": np.sqrt(sse / len(y)), "MAE": np.abs(y - pred).mean(),
            "R2": 1 - sse / ((y - y.mean()) ** 2).sum()}

# Pasa una proyección de migración a población en el backtest. Parte de la población final observada y le suma las
# personas de más o de menos que migrarían según el modelo:
# (CNMR del modelo − CNMR de la referencia) × población / 1000, sumado por año. Es una aproximación: no cuenta los hijos
# ni las muertes de esos migrantes.
def poblacion_implicita(cnmr_modelo, cnmr_ref, pop_julio, pop_final_ref):
    anios, paises = cnmr_modelo.index, cnmr_modelo.columns
    dif = (cnmr_modelo - cnmr_ref.loc[anios, paises]) * pop_julio.loc[anios, paises] / 1000
    return pop_final_ref.reindex(paises) + dif.sum(min_count=len(anios))

# Migrantes netos acumulados 2024–2050 de cada país (miles de personas): suma de CNMR × población de 2023 / 1000. Se usa la
# misma población observada de 2023 para todas las proyecciones, así que sus diferencias salen solo de la tasa de migración.
# Es una aproximación de primer orden: la población se deja fija en el valor de 2023 y no cuenta los hijos ni las muertes de
# los migrantes. Dejar la población fija subestima los migrantes de los países que crecen, pero lo hace igual para todas.
def migrantes_acumulados(cnmr, pop_base):
    return (cnmr * pop_base.reindex(cnmr.columns) / 1000).sum(min_count=len(cnmr))

# Resume el error de población de cada modelo en el backtest: error neto de la región, suma de los errores absolutos por país
# y error porcentual medio por país (MAPE).
def resumen_poblacion(pob_modelo, pob_ref):
    dif = pob_modelo.sub(pob_ref.reindex(pob_modelo.index), axis=0)
    return pd.DataFrame({
        "poblacion_total_LAC_miles": pob_modelo.sum(),
        "dif_neta_miles": dif.sum(),
        "dif_neta_pct": 100 * dif.sum() / pob_ref.reindex(pob_modelo.index).sum(),
        "suma_abs_paises_miles": dif.abs().sum(),
        "MAPE_paises_pct": (100 * dif.abs().div(pob_ref.reindex(pob_modelo.index), axis=0)).mean()})

# Izquierda: RMSE de validación y prueba por modelo. Derecha: importancia de cada predictor por permutación.
def grafico_metricas_ml(tabla_valid, tabla_test, importancias, nombre):
    fig, ejes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = ejes[0]
    x, w = np.arange(len(ORDEN_MODELOS)), 0.38
    v = tabla_valid.set_index("modelo").loc[ORDEN_MODELOS, "RMSE"]
    t = tabla_test.set_index("modelo").loc[ORDEN_MODELOS, "RMSE"]
    ax.bar(x - w / 2, v, w, color=P["barras2"][0], label=f"Validation {ANIO_TRAIN_HASTA + 1}–{ANIO_VALID_HASTA}")
    ax.bar(x + w / 2, t, w, color=P["barras2"][1], label=f"Test {ANIO_VALID_HASTA + 1}–{ANIO_CORTE}")
    ax.set_xticks(x)
    ax.set_xticklabels([EN_MODELO[m] for m in ORDEN_MODELOS], rotation=15)
    ax.set_ylabel("CNMR RMSE (per 1,000 pop.)")
    ax.set_title("One-year-ahead forecast error (lower is better)", fontsize=10)
    ax.legend(frameon=False)
    ax = ejes[1]
    pos, h = np.arange(len(importancias)), 0.38
    ax.barh(pos - h / 2, importancias["Random Forest"], h, color=COLOR_MODELO["Random Forest"], label="Random Forest")
    ax.barh(pos + h / 2, importancias["XGBoost"], h, color=COLOR_MODELO["XGBoost"], label="XGBoost")
    ax.set_yticks(pos)
    ax.set_yticklabels(importancias.index)
    ax.set_xlabel("RMSE increase when the variable is shuffled")
    ax.set_title("Permutation importance (validation)", fontsize=10)
    ax.legend(frameon=False)
    for a in ejes:
        estilo(a)
    fig.tight_layout()
    guardar(fig, nombre)
    return fig

# Proyección de la CNMR por país con todos los modelos y la ONU, lado a lado.
def grafico_proyecciones(real, proyecciones, paises, nombres, nombre):
    n = len(paises)
    fig, ejes = plt.subplots(int(np.ceil(n / 2)), min(2, n), figsize=(13, 4 * int(np.ceil(n / 2))), squeeze=False)
    for ax, iso in zip(ejes.ravel(), paises):
        ax.plot(real.loc[1990:].index, real.loc[1990:, iso], color="black", linewidth=1.6, label="Observed")
        for m, df in proyecciones.items():
            if iso in df.columns:
                ax.plot(df.index, df[iso], color=COLOR_MODELO.get(m, "#888888"),
                        linewidth=2.6 if m == "ONU" else 1.6, linestyle="-" if m == "ONU" else "--",
                        label=EN_MODELO.get(m, m))
        ax.axvline(ANIO_CORTE + 0.5, color=P["linea"], linestyle=":")
        ax.axhline(0, color=P["linea"], linewidth=0.8)
        ax.set_title(nombres.get(iso, iso), fontsize=11)
        ax.set_ylabel("CNMR (per 1,000 pop.)")
        estilo(ax)
    for ax in ejes.ravel()[n:]:
        ax.set_visible(False)
    handles, labels = ejes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.suptitle("Projected net migration rate: our models and the UN projection", x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    guardar(fig, nombre)
    return fig

# Error de población del backtest: diferencia neta (los países se compensan) y suma de diferencias absolutas por país.
def grafico_poblacion(res_bt, nombre):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    x, w = np.arange(len(res_bt)), 0.38
    ax.bar(x - w / 2, res_bt["dif_neta_miles"] / 1000, w, color=AZUL, label="Net difference (countries offset each other)")
    ax.bar(x + w / 2, res_bt["suma_abs_paises_miles"] / 1000, w, color=GRIS, label="Sum of absolute differences by country")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([EN_MODELO[m] for m in res_bt.index], rotation=15)
    ax.set_ylabel("Millions of people")
    ax.set_title(f"Backtest {ANIO_VALID_HASTA + 1}–{ANIO_CORTE}: population error on 1 Jan {ANIO_CORTE + 1}\n(vs. observed)",
                 fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    estilo(ax)
    fig.tight_layout()
    guardar(fig, nombre)
    return fig

# Migrantes netos acumulados de la región según cada proyección (la ONU es una más, sin ser referencia de nadie).
def grafico_acumulados(mig_total, nombre):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    metodos = list(mig_total.index)
    ax.bar(range(len(metodos)), mig_total.to_numpy() / 1000, color=[COLOR_MODELO[m] for m in metodos])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(range(len(metodos)))
    ax.set_xticklabels([EN_MODELO[m] for m in metodos], rotation=15)
    ax.set_ylabel("Millions of people")
    ax.set_title(f"Cumulative net migrants {ANIO_CORTE + 1}–{ANIO_FINAL} by projection\n"
                 "(region total; negative = net emigration)", fontsize=10)
    estilo(ax)
    fig.tight_layout()
    guardar(fig, nombre)
    return fig

# 3.1 Validación 2014–2018
# Con los modelos entrenados en 2.0 (1951–2013), mide el error de cada modelo prediciendo un año adelante en 2014–2018.
# XGBoost eligió en 2.0 cuántas rondas usar con esta misma validación.
tabla_valid = pd.DataFrame([metricas(valid["CNMR"], predecir(f, valid, features), m) for m, f in pred_val.items()])
print(f"\nRondas de XGBoost elegidas en validación: {rondas_xgb}")
print("\n=== Validación (un año adelante) ===")
print(tabla_valid.round(3))
# RESULTADO:
# Entrenando hasta 2013 y prediciendo un año adelante en 2014–2018, XGBoost tiene el menor RMSE (16.188), seguido de Random
# Forest (17.187), regresión lineal (17.912), Bayes (18.014) y persistencia (18.288). Solo XGBoost (R² = 0.153) y Random
# Forest (0.045) mejoran a predecir el promedio. Ojo con el MAE: XGBoost tiene el más alto (6.58 contra ≈ 5.45 de los
# demás), o sea que acierta mejor los casos extremos pero se equivoca más en los países normales.

# Importancia por permutación: cuánto sube el error al desordenar una variable (mientras más sube, más importante)
importancias = pd.DataFrame({
    nombre_: pd.Series(permutation_importance(modelos_val[k], valid[features], valid["CNMR"], n_repeats=20,
                                              random_state=SEMILLA,
                                              scoring="neg_root_mean_squared_error").importances_mean,
                       index=features)
    for nombre_, k in [("Random Forest", "rf"), ("XGBoost", "xgb")]}).sort_values("Random Forest")

# Reversión a la media de los demás modelos: igual que en Bayes (etapa 2). Cada modelo, entrenado hasta 2013, proyecta de
# forma recursiva 2014–2018 con cada valor de lambda y se elige el de menor RMSE contra lo observado. La persistencia
# queda sin reversión, como referencia mínima.
lam_modelo = {"Persistencia": 1.0, "Bayes": lam_bayes}
rmse_lam = {"Bayes": rmse_lam_bayes}
for m in ["Regresión lineal", "Random Forest", "XGBoost"]:
    lam_modelo[m], rmse_lam[m] = elegir_lambda(pred_val[m], ml, ANIO_TRAIN_HASTA, ANIO_VALID_HASTA, real)
tabla_lambda = pd.DataFrame(rmse_lam)[MODELOS_REVERSION].rename_axis("lambda (1 = sin reversión)")
print(f"\n=== Reversión a la media: RMSE de la proyección recursiva {ANIO_TRAIN_HASTA + 1}–{ANIO_VALID_HASTA} ===")
print(tabla_lambda.round(3))
print("lambda elegido:", {m: lam_modelo[m] for m in MODELOS_REVERSION})
# RESULTADO:
# Con 2014–2018 de validación, la mejor reversión es lambda = 0.95 para la regresión lineal (RMSE 15.944 frente a 15.991 sin
# reversión), Bayes (16.072 frente a 16.145) y Random Forest (15.776 frente a 16.014), y 0.8 para XGBoost (16.584 frente a
# 16.804). Las mejoras son pequeñas (0.3 %, 0.5 %, 1.5 % y 1.3 %) y con lambda = 0.5 todos empeoran frente a no usar reversión,
# así que en validación la reversión ayuda poco. En la validación de la etapa 4 (otro periodo, historia quinquenal) ningún
# modelo la usa: gana lambda = 1 en los cuatro.

# 3.2 Prueba 2019–2023
# Reentrena con 1951–2018 y mide el error en 2019–2023, años que el modelo nunca vio.
pred_2018, _, _ = ajustar_modelos(ml[ml["Time"] <= ANIO_VALID_HASTA], features, rondas_xgb)
tabla_test = pd.DataFrame([metricas(test["CNMR"], predecir(f, test, features), m) for m, f in pred_2018.items()])
print("\n=== Prueba (un año adelante) ===")
print(tabla_test.sort_values("RMSE").round(3))
# RESULTADO:
# En 2019–2023, años que ningún modelo vio, el orden por RMSE se mantiene: XGBoost 12.280, Random Forest 14.262, regresión
# lineal 15.999, Bayes 16.518 y persistencia 17.124. XGBoost baja el error de la persistencia en un 28 % y es el único con
# un R² claramente positivo (0.260); la lineal, Bayes y la persistencia quedan con R² negativo (−0.26, −0.34 y −0.44), es
# decir, peor que predecir el promedio. Por MAE, en cambio, la regresión lineal es la mejor (5.027) y XGBoost queda en
# 5.170: el RMSE lo mueven unos pocos territorios con tasas extremas.

# 3.3 Backtest recursivo 2019–2023
# Proyecta 2019–2023 desde 2018 como si fuera el futuro (cada año usa la predicción del anterior, con reversión a la media)
# y lo compara con lo que de verdad pasó, en tasa y en población.
ini_bt = ANIO_VALID_HASTA + 1
cnmr_origen = lac[lac["Time"] == ini_bt - 1].set_index("ISO3_code")["CNMR"]
media_bt = media_pais(ml, ANIO_VALID_HASTA)
bt = {m: proyectar_recursivo(f, cnmr_origen, ini_bt, ANIO_CORTE, media_bt if m in MODELOS_REVERSION else None, lam_modelo[m])
      for m, f in pred_2018.items()}
real_bt = matriz_anio_pais(lac, "CNMR", range(ini_bt, ANIO_CORTE + 1))

# Cuánta población implica cada modelo a 1 de enero de 2024, frente a la observada
pob_real_fin = pop_enero.loc[ANIO_CORTE + 1]
pob_bt = pd.DataFrame({m: poblacion_implicita(df, real_bt, pop_julio, pob_real_fin) for m, df in bt.items()})
res_bt = resumen_poblacion(pob_bt, pob_real_fin).loc[ORDEN_MODELOS]
res_bt.insert(0, "RMSE_CNMR", [np.sqrt(((bt[m] - real_bt.reindex(columns=bt[m].columns)) ** 2).stack().mean())
                               for m in res_bt.index])
print(f"\n=== Backtest {ini_bt}–{ANIO_CORTE}: error en la población a 1 ene {ANIO_CORTE + 1} (miles de personas) ===")
print(res_bt.round(2))
# RESULTADO:
# Proyectando 2019–2023 de forma recursiva desde 2018, el RMSE de la CNMR es 13.48 para XGBoost, 19.51 para Random Forest, 19.58
# para la regresión lineal, 21.35 para Bayes y 26.87 para la persistencia, que no tiene reversión y queda última. Los cinco
# subestiman la población de la región a 1 de enero de 2024 (−0.07 % a −0.58 %: −0.45 M la regresión lineal, −0.52 M la
# persistencia, −1.03 M Bayes, −1.37 M XGBoost y −3.81 M Random Forest), pero esos errores netos son pequeños porque los países
# se compensan: la suma de los errores absolutos por país es de 4.5 a 11.5 millones. Por esa suma y por el error porcentual medio
# de los países (MAPE), XGBoost es el mejor (4.46 M y 2.54 %), seguido de la regresión lineal (5.19 M y 3.66 %); Random Forest
# tiene la suma más alta (11.53 M), por encima incluso de la persistencia (10.34 M).

# 3.4 Figuras
# Guarda las tablas (si GUARDAR_SALIDAS = True) y dibuja las figuras 04 y 05.
guardar_csv(res_bt, "resumen_backtest_poblacion_LAC.csv")
guardar_csv(tabla_lambda, "reversion_media_lambda_LAC.csv")
guardar_csv(pd.concat([tabla_valid.assign(conjunto="validación"), tabla_test.assign(conjunto="prueba")]),
            "metricas_ml_LAC.csv", index=False)

_ = grafico_metricas_ml(tabla_valid, tabla_test, importancias, "04_ml_metrics_and_importance")
mostrar()
# RESULTADO (figura 04):
# A un año, XGBoost es el que menos se equivoca, tanto en validación 2014–2018 (RMSE ≈ 16.2) como en la prueba 2019–2023
# (≈ 12.3), seguido de Random Forest (≈ 17.2 y ≈ 14.3). La regresión lineal (≈ 17.9 y ≈ 16.0), Bayes (≈ 18.0 y ≈ 16.5) y
# la persistencia (≈ 18.3 y ≈ 17.1, que es repetir el dato del año pasado) quedan más atrás. En la prueba, XGBoost le gana
# a la persistencia por un 28 % más o menos. Todos los RMSE son altos (12 a 18 por mil) por los territorios con tasas
# extremas. A la derecha: el único predictor es CNMR_lag1 (la migración del año pasado) y desordenarla sube el error ≈ 4.1
# en Random Forest y ≈ 2.6 en XGBoost. Como es la única variable, las diferencias entre modelos salen de cómo usa cada
# uno la migración del año anterior (los árboles pueden captar relaciones que la recta no).
_ = grafico_poblacion(res_bt, "05_backtest_population_error")
mostrar()
# RESULTADO (figura 05):
# Barras azules: diferencia neta de población (los países se compensan); grises: suma de las diferencias absolutas por país.
# Todas las diferencias netas son negativas y menores a 4 millones (de ≈ −0.5 M la regresión lineal y la persistencia a ≈ −3.8 M
# Random Forest) sobre una población de ≈ 660 millones. Las barras grises son entre 3 y 20 veces mayores que las azules: el
# error neto de la región esconde errores grandes y de signo opuesto entre países. XGBoost y la regresión lineal tienen las
# barras grises más bajas (≈ 4.5 y 5.2 M); Random Forest y la persistencia, las más altas (≈ 11.5 y 10.3 M).

# %% ETAPA 4 · ¿NUESTROS MODELOS O LA ONU? BACKTEST DE VINTAGES --------------------------------
# Antes de mirar el futuro hay que saber si nuestros modelos son mejores o peores que la ONU. Para eso se toma cada revisión
# pasada de la ONU (WPP 2022), se toma la proyección que hizo entonces y se compara con lo que hoy dice
# WPP 2024 que ocurrió (los años posteriores a esa revisión, hasta 2023). Los modelos del script proyectan en las mismas
# condiciones: se entrenan solo con la historia que existía en esa revisión, parten del mismo último valor que la ONU y se
# evalúan en los mismos países y años. Tanto la ONU como los modelos se miden contra lo observado, nunca uno contra otro.

# Lee migration.txt (migración neta por periodos de 5 años, en miles de personas) y la convierte a CNMR anual:
# reparte el total de cada periodo en partes iguales entre sus 5 años (total/5) y divide por la población
# del 1 de julio de ese año (CNMR = migrantes_miles / poblacion_miles * 1000, por cada 1000 habitantes).
# La historia llega hasta el año B y de B + 1 en adelante se toma como la proyección de esa revisión (con B = 2019 los modelos se
# evalúan contra 2020–2023). Los países se unen por el código numérico de la ONU (country_code), que no cambia entre revisiones.
# Devuelve la CNMR histórica (ISO3_code, Time, CNMR) y la proyección de la ONU (años × países).
def leer_migration_periodos(ruta, B, mapa_loc, pop_julio):
    t = pd.read_csv(ruta, sep="\t", na_values=["", "NA"], keep_default_na=False, encoding="utf-8-sig",
                    encoding_errors="replace")
    if "country_code" not in t.columns:
        raise ValueError(f"No reconozco el formato de {Path(ruta).name}. Columnas: {list(t.columns)}")
    periodos = [c for c in t.columns if isinstance(c, str) and len(c) >= 9 and c[:4].isdigit() and c[4] == "-"]
    if not periodos:
        raise ValueError(f"No encuentro columnas de periodo (por ejemplo 2015-2020) en {Path(ruta).name}")
    t = t[pd.to_numeric(t["country_code"], errors="coerce").notna()].copy()
    t["LocID"] = t["country_code"].astype(int)
    t["ISO3_code"] = t["LocID"].map(mapa_loc)
    t = t.dropna(subset=["ISO3_code"])
    anios_validos = set(pop_julio.index)
    filas = []
    for _, fila in t.iterrows():
        for c in periodos:
            total = pd.to_numeric(fila[c], errors="coerce")
            if pd.isna(total):
                continue
            a = int(c[:4])
            for y in (a, a + 1, a + 2, a + 3, a + 4):
                if y in anios_validos:
                    filas.append((fila["ISO3_code"], y, total / 5))
    m = pd.DataFrame(filas, columns=["ISO3_code", "Time", "mig_miles"]).drop_duplicates(["ISO3_code", "Time"])
    pop = pop_julio.stack().rename("pop").reset_index()[["Time", "ISO3_code", "pop"]]
    m = m.merge(pop, on=["ISO3_code", "Time"], how="left")
    m = m[m["pop"].notna() & (m["pop"] > 0)]
    m["CNMR"] = m["mig_miles"] / m["pop"] * 1000
    historia = m[m["Time"] <= B][["ISO3_code", "Time", "CNMR"]]
    proyeccion = m[m["Time"] > B].pivot(index="Time", columns="ISO3_code", values="CNMR")
    print(f"  {Path(ruta).name}: quinquenal convertido a CNMR anual · corte de la historia en B = {B} · "
          f"{historia['ISO3_code'].nunique()} países de LAC")
    return historia, proyeccion

# Dibuja el RMSE de cada revisión (izquierda) y el ranking con todas las revisiones juntas (derecha).
def grafico_vintages_rmse(tabla_rmse, rmse_global, nombre):
    fig, ejes = plt.subplots(1, 2, figsize=(15, 6))
    ax = ejes[0]
    metodos = list(tabla_rmse.columns)
    ancho = 0.8 / len(metodos)
    for k, m in enumerate(metodos):
        ax.bar(np.arange(len(tabla_rmse)) + (k - (len(metodos) - 1) / 2) * ancho, tabla_rmse[m], ancho,
               color=COLOR_MODELO[m], label=EN_MODELO[m])
    ax.set_xticks(range(len(tabla_rmse)))
    ax.set_xticklabels([f"WPP {v}" for v in tabla_rmse.index])
    ax.set_ylabel("CNMR RMSE (per 1,000 pop.)")
    ax.set_title("Error vs. what WPP 2024 says happened, by UN revision (lower is better)", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax = ejes[1]
    orden = rmse_global.sort_values(ascending=False)
    ax.barh([EN_MODELO[m] for m in orden.index], orden.to_numpy(), color=[COLOR_MODELO[m] for m in orden.index])
    ax.set_xlabel("CNMR RMSE (per 1,000 pop.)")
    ax.set_title("All revisions pooled", fontsize=10)
    for a in ejes:
        estilo(a)
    fig.tight_layout()
    guardar(fig, nombre)
    return fig

# Izquierda: cómo crece el RMSE con los años de horizonte. Derecha: efecto de la reversión a la media en cada modelo.
def grafico_vintages_horizonte(tabla_h, efecto_rev, nombre):
    fig, ejes = plt.subplots(1, 2, figsize=(15, 6))
    ax = ejes[0]
    for m in tabla_h.columns:
        ax.plot(tabla_h.index, tabla_h[m], marker="o", color=COLOR_MODELO[m], label=EN_MODELO[m],
                linewidth=2.4 if m == "ONU" else 1.6)
    ax.set_xlabel("Years after the last estimated year")
    ax.set_ylabel("CNMR RMSE (per 1,000 pop.)")
    ax.set_title("Error by forecast horizon (all revisions pooled)", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax = ejes[1]
    x, w = np.arange(len(efecto_rev)), 0.38
    ax.bar(x - w / 2, efecto_rev["sin_reversion"], w, color=GRIS, label="No mean reversion")
    ax.bar(x + w / 2, efecto_rev["con_reversion"], w, color=AZUL, label="With mean reversion")
    ax.set_xticks(x)
    ax.set_xticklabels([EN_MODELO[m] for m in efecto_rev.index], rotation=15)
    ax.set_ylabel("CNMR RMSE (per 1,000 pop.)")
    ax.set_title("Effect of mean reversion (all revisions pooled)", fontsize=10)
    ax.legend(frameon=False)
    for a in ejes:
        estilo(a)
    fig.tight_layout()
    guardar(fig, nombre)
    return fig

# Error acumulado de migrantes netos de la región en cada revisión.
def grafico_vintages_acumulado(tabla_acum, nombre):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    metodos = list(tabla_acum.columns)
    ancho = 0.8 / len(metodos)
    for k, m in enumerate(metodos):
        ax.bar(np.arange(len(tabla_acum)) + (k - (len(metodos) - 1) / 2) * ancho, tabla_acum[m], ancho,
               color=COLOR_MODELO[m], label=EN_MODELO[m])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(range(len(tabla_acum)))
    ax.set_xticklabels([f"WPP {v}" for v in tabla_acum.index])
    ax.set_ylabel("Millions of people (projection − observed)")
    ax.set_title("Cumulative net-migrant error of the region, by UN revision\n(negative = more emigration projected than observed)",
                 fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    estilo(ax)
    fig.tight_layout()
    guardar(fig, nombre)
    return fig

# 4.1 Proyectar cada revisión
# Para cada revisión: lee el archivo, entrena los modelos con su historia (entrenamiento hasta B−5 y validación en los 5 años
# siguientes, con B = último año estimado), elige la reversión a la media con esa misma validación y proyecta de forma
# recursiva hasta 2023. También proyecta cada modelo sin reversión para ver si ayuda.
mapa_loc = lac.drop_duplicates("LocID").assign(LocID=lambda d: d["LocID"].astype(int)).set_index("LocID")["ISO3_code"]
pob_2023 = pop_julio.loc[ANIO_CORTE]
paises_grandes = set(pob_2023[pob_2023 >= POB_GRANDE_MILES].index)
errores, acumulados, revisiones, lambdas_v = [], [], [], []
print("\n=== Etapa 4: backtest de vintages ===")
for v, (ruta, B) in ARCHIVOS_VINTAGE.items():
    if not Path(ruta).exists():
        print(f"AVISO: no encuentro el archivo de WPP {v}: {ruta}")
        continue
    historia, proy_onu = leer_migration_periodos(ruta, B, mapa_loc, pop_julio)
    anios_eval = list(range(B + 1, ANIO_CORTE + 1))
    if not anios_eval:
        print(f"AVISO: WPP {v} termina de estimar en {B}, no hay años posteriores observados para comparar.")
        continue

    ml_v, feats_v = preparar_ml(historia, [])
    hist_mat = historia.pivot(index="Time", columns="ISO3_code", values="CNMR")
    train_v, valid_v = ml_v[ml_v["Time"] <= B - 5], ml_v[(ml_v["Time"] > B - 5) & (ml_v["Time"] <= B)]
    pred_v, _, rondas_v = ajustar_modelos(train_v, feats_v, valid=valid_v)
    lam_v = {"Persistencia": 1.0}
    for m in MODELOS_REVERSION:
        lam_v[m], _ = elegir_lambda(pred_v[m], ml_v, B - 5, B, hist_mat)
    lambdas_v.append({"vintage": v, **{m: lam_v[m] for m in MODELOS_REVERSION}})
    pred_B, _, _ = ajustar_modelos(ml_v[ml_v["Time"] <= B], feats_v, rondas_v)
    mu_B = media_pais(ml_v, B)

    # Todos parten del último valor que tenía esa revisión y se evalúan en los mismos países
    cnmr_0 = historia[historia["Time"] == B].set_index("ISO3_code")["CNMR"]
    paises = sorted(set(cnmr_0.index) & set(real.columns) & set(proy_onu.columns))
    proyecciones_v = {"ONU": proy_onu.reindex(anios_eval)[paises]}
    for m in ORDEN_MODELOS:
        con_rev = m in MODELOS_REVERSION
        proyecciones_v[m] = proyectar_recursivo(pred_B[m], cnmr_0[paises], B + 1, ANIO_CORTE,
                                                mu_B if con_rev else None, lam_v[m])
        if con_rev:
            proyecciones_v[f"{m} (sin reversión)"] = proyectar_recursivo(pred_B[m], cnmr_0[paises], B + 1, ANIO_CORTE)

    real_eval = real.loc[anios_eval, paises]
    for m, pred in proyecciones_v.items():
        e = pred.reindex(index=anios_eval, columns=paises) - real_eval
        largo_e = e.stack().rename("error").reset_index()
        largo_e.columns = ["Time", "ISO3_code", "error"]
        largo_e["vintage"], largo_e["metodo"], largo_e["h"] = v, m, largo_e["Time"] - B
        errores.append(largo_e)
        acumulados.append({"vintage": v, "metodo": m,
                           "acumulado_millones": (e * pop_julio.loc[anios_eval, paises] / 1000).sum().sum() / 1000})

    # Cuánto cambió la ONU su propia historia: la CNMR que daba esa revisión frente a la que da hoy WPP 2024
    anios_h = hist_mat.index.intersection(real.index)
    dif_h = hist_mat.loc[anios_h, paises] - real.loc[anios_h, paises]
    revisiones.append({"vintage": v, "ultimo_anio_estimado": B, "anios_evaluados": len(anios_eval), "paises": len(paises),
                       "RMSE_historia_vs_2024": rmse_serie(dif_h.stack()),
                       "RMSE_ultimo_anio_vs_2024": rmse_serie(dif_h.loc[B].dropna())})
    if "COL" in paises:
        print(f"\nControl de alineación de años, Colombia (WPP {v} frente a WPP 2024):")
        print(pd.DataFrame({"ONU_" + str(v): proy_onu["COL"], "WPP2024": real["COL"]}).loc[anios_eval].round(2).T.to_string())
        # RESULTADO (control de alineación):
        # WPP 2022 daba para Colombia −3.53, −3.49, −3.45 y −3.41 por mil en 2020–2023 (casi iguales porque el quinquenio se
        # reparte plano y solo cambia la población) y WPP 2024 dice +4.49, +3.89, +3.54 y +2.95: de emigración neta a inmigración
        # neta. Lo que se llama "observado" cambió de signo entre revisiones (lo más probable es la llegada de población venezolana,
        # que el script no mide).

hay_vintages = bool(errores)
if not hay_vintages:
    print("\nNo se pudo leer ninguna revisión: revisa ARCHIVOS_VINTAGE. Sin eso no hay veredicto contra la ONU.")
else:
    # 4.2 Resultados
    # RMSE, MAE y sesgo por revisión y con todas las revisiones juntas; RMSE por horizonte; efecto de la reversión a la media
    # y error acumulado de migrantes. Al final, un veredicto: qué método tuvo menor error y en qué lugar quedó la ONU.
    err = pd.concat(errores, ignore_index=True)
    por_vintage = err.groupby(["vintage", "metodo"])["error"].agg(RMSE=rmse_serie, MAE=lambda x: x.abs().mean(), sesgo="mean")
    rmse_v = por_vintage["RMSE"].unstack()
    tabla_rmse, tabla_rmse_sin = rmse_v[METODOS], rmse_v[SIN_REV]
    # h = años después del último año estimado. Con una sola revisión, h equivale al año calendario (h = 1 es 2020).
    tabla_h = err.groupby(["h", "metodo"])["error"].agg(rmse_serie).unstack()[METODOS]
    tabla_acum = pd.DataFrame(acumulados).pivot(index="vintage", columns="metodo", values="acumulado_millones")[METODOS]
    global_ = err.groupby("metodo")["error"].agg(RMSE=rmse_serie, MAE=lambda x: x.abs().mean(), sesgo="mean", n="size")
    global_ = global_.loc[METODOS + SIN_REV]
    global_["RMSE_grandes"] = err[err["ISO3_code"].isin(paises_grandes)].groupby("metodo")["error"].agg(rmse_serie)
    global_["vs_ONU_pct"] = 100 * (global_["RMSE"] / global_.loc["ONU", "RMSE"] - 1)
    comparacion = pd.concat([tabla_rmse, tabla_rmse_sin], axis=1)
    global_["revisiones_mejor_que_ONU"] = comparacion.drop(columns="ONU").lt(comparacion["ONU"], axis=0).sum().reindex(global_.index)
    efecto_rev = pd.DataFrame({"sin_reversion": global_.loc[SIN_REV, "RMSE"].to_numpy(),
                               "con_reversion": global_.loc[MODELOS_REVERSION, "RMSE"].to_numpy()}, index=MODELOS_REVERSION)
    efecto_rev["mejora_pct"] = 100 * (1 - efecto_rev["con_reversion"] / efecto_rev["sin_reversion"])

    print("\n=== Cuánto cambió cada revisión su propia historia (RMSE de la CNMR frente a WPP 2024) ===")
    print(pd.DataFrame(revisiones).set_index("vintage").round(2))
    print("\n=== Reversión a la media elegida (lambda) en cada revisión ===")
    print(pd.DataFrame(lambdas_v).set_index("vintage"))
    print("\n=== RMSE de la CNMR por revisión, con reversión a la media (todos los países) ===")
    print(tabla_rmse.round(2))
    print("\n=== RMSE con todas las revisiones juntas (vs_ONU_pct: porcentaje por encima/debajo del RMSE de la ONU) ===")
    print(global_.sort_values("RMSE").round(2))
    orden = global_.loc[METODOS, "RMSE"].sort_values()
    puesto_onu = list(orden.index).index("ONU") + 1
    print(f"\nVEREDICTO: el método con menor RMSE es {orden.index[0]} ({orden.iloc[0]:.2f}); la ONU queda en el puesto "
          f"{puesto_onu} de {len(orden)} (RMSE {orden['ONU']:.2f}).")
    if err["vintage"].nunique() < 3:
        print(f"AVISO: el 1.º y el 2.º lugar están a {100 * (orden.iloc[1] / orden.iloc[0] - 1):.1f} % · "
              f"{err['vintage'].nunique()} revisión(es), {err['Time'].nunique()} años, {err['ISO3_code'].nunique()} países: "
              "con tan pocos datos el veredicto es indicativo, no concluyente.")
    print("\n=== Efecto de la reversión a la media (RMSE con todas las revisiones juntas) ===")
    print(efecto_rev.round(3))
    print("\n=== RMSE por horizonte, todas las revisiones juntas (h = años después del último año estimado) ===")
    print(tabla_h.round(2))
    print("\n=== Error acumulado de migrantes netos de la región (millones de personas; proyectado − observado) ===")
    print(tabla_acum.round(2))
    # RESULTADO:
    # Una sola revisión (WPP 2022), 4 años (2020–2023) y 38 países: 152 observaciones país-año. La historia de la revisión ya
    # difería de WPP 2024 (RMSE 5.49 en toda la historia y 12.1 en el último año estimado, 2019): el "observado" también se mueve
    # entre revisiones, y más en los años recientes. En la validación de esta etapa (2015–2019, historia quinquenal) ningún modelo
    # eligió reversión a la media: lambda = 1 en los cuatro. Por eso aquí los modelos van SIN reversión, mientras que las
    # proyecciones de la etapa 5 usan la que se eligió en la etapa 3 (0.95, y 0.8 para XGBoost): el veredicto de esta etapa no
    # prueba esa versión. RMSE: ONU 6.39, regresión lineal 6.80, Random Forest 6.87, XGBoost 6.87, Bayes 7.08 y persistencia 7.51.
    # La ONU queda primera: el mejor modelo (regresión lineal) está 6.4 % por encima y Bayes 10.9 %; con 152 observaciones de una
    # sola revisión es una diferencia indicativa, no concluyente. En países grandes (≥ 1 millón de habitantes) la ONU también gana
    # (5.31 frente a 6.22 de la regresión lineal); por MAE la ONU (2.94) y XGBoost (3.02) casi empatan. El sesgo tiene signos
    # opuestos: la ONU sobrestima (+1.04) y los modelos subestiman (−0.22 a −0.47). Por horizonte (h es el año calendario: h = 1 es
    # 2020), los modelos le ganan a la ONU en 2020 (5.45–5.81 frente a 6.51) y, salvo Bayes (7.22, empate), en 2021 (6.90–7.01
    # frente a 7.23); la ONU gana en 2022 (7.45 frente a 8.55–8.81) y por mucho en 2023 (3.61 frente a 5.55–6.10). Como la ONU es
    # una constante quinquenal, probablemente acierta más en el año que queda cerca del promedio del periodo; con una sola revisión
    # no se separa el efecto del horizonte del efecto del año. Error acumulado de migrantes netos de la región (proyectado −
    # observado, millones): ONU +1.12, persistencia −0.06, regresión lineal −1.14, Bayes −0.31, Random Forest −0.26 y XGBoost −0.74:
    # la ONU sobrestima la migración neta y los modelos la subestiman; la ONU gana en RMSE por país, pero no en el total regional
    # (la persistencia, Random Forest y Bayes quedan más cerca de cero). Efecto de la reversión: nulo en estas tablas, porque con
    # lambda = 1 las columnas "con" y "sin" reversión son el mismo cálculo.

    # 4.3 Figuras
    # Guarda las tablas (si GUARDAR_SALIDAS = True) y dibuja las figuras 06 a 08.
    guardar_csv(err, "vintages_errores_por_pais_LAC.csv", index=False)
    guardar_csv(por_vintage, "vintages_resumen_por_revision_LAC.csv")
    guardar_csv(global_, "vintages_resumen_global_LAC.csv")
    guardar_csv(tabla_h, "vintages_rmse_por_horizonte_LAC.csv")
    guardar_csv(tabla_acum, "vintages_error_acumulado_LAC.csv")
    _ = grafico_vintages_rmse(tabla_rmse, global_.loc[METODOS, "RMSE"], "06_vintages_rmse")
    mostrar()
    # RESULTADO (figura 06):
    # Izquierda: RMSE por revisión (solo existe WPP 2022): la ONU es la mejor (≈ 6.4), seguida de la regresión lineal (6.8), Random
    # Forest y XGBoost (6.9), Bayes (7.1) y la persistencia (7.5). Derecha: con todas las revisiones juntas es el mismo ranking
    # (Random Forest y XGBoost casi empatan). Los cuatro modelos quedan entre 6.4 % y 10.9 % por encima de la ONU y la persistencia
    # a +17.5 %: la ONU gana por un margen pequeño en esta revisión.
    _ = grafico_vintages_horizonte(tabla_h, efecto_rev, "07_vintages_horizon_and_reversion")
    mostrar()
    # RESULTADO (figura 07):
    # Izquierda: RMSE por años después del último estimado (h = 1 a 4, que con una sola revisión son 2020 a 2023). Los modelos
    # quedan por debajo de la ONU en h = 1 (5.45–5.81 frente a 6.51) y, salvo Bayes (empate), en h = 2; la ONU queda por debajo en
    # h = 3 y en h = 4 (3.61 frente a 5.55–6.10); la persistencia sube hasta 9.2 en h = 3. El error no crece con el horizonte (cae en
    # h = 4 para todos): refleja los años y no el horizonte. Derecha: las barras grises (sin reversión) y azules (con reversión) son
    # iguales en los cuatro modelos (regresión lineal 6.80, Bayes 7.09, Random Forest 6.87, XGBoost 6.87) porque todos eligieron
    # lambda = 1 en esta etapa: la figura no muestra ningún efecto de la reversión.
    _ = grafico_vintages_acumulado(tabla_acum, "08_vintages_cumulative_error")
    mostrar()
    # RESULTADO (figura 08):
    # Error acumulado 2020–2023 de migrantes netos de la región (proyectado − observado) en WPP 2022: la ONU +1.12 millones
    # (proyectó más inmigración neta, o menos emigración neta, de la que hoy dice WPP 2024); todos los modelos quedan por debajo
    # de cero: regresión lineal −1.14, XGBoost −0.74, Bayes −0.31, Random Forest −0.26 y persistencia −0.06. La persistencia acierta
    # mejor el total de la región, pero por compensación entre países (es la peor en RMSE por país); la ONU (1.12) y la regresión
    # lineal (1.14) son las que más se alejan del total.

# %% ETAPA 5 · PROYECCIÓN 2024–2050 Y MAPA INTERACTIVO ------------------------------------------

# 5.1 Proyección final
# Reentrena con todo hasta 2023 y proyecta 2024–2050 con los cinco modelos (con reversión a la media, menos la persistencia).
# La ONU entra como una proyección más, al mismo nivel: ninguna es referencia de las demás.
pred_fin, _, _ = ajustar_modelos(ml, features, rondas_xgb)
proy_ml = {m: proyectar_recursivo(f, cnmr_2023, ANIO_CORTE + 1, ANIO_FINAL,
                                  mu_fin if m in MODELOS_REVERSION else None, lam_modelo[m])
           for m, f in pred_fin.items()}
proyecciones.update(proy_ml)

# 5.2 Migrantes netos acumulados 2024–2050
# Suma por país y total de la región de cada proyección, con la misma población observada de 2023.
pop_base = pop_julio.loc[ANIO_CORTE]
mig_fin = pd.DataFrame({m: migrantes_acumulados(df, pop_base) for m, df in proyecciones.items()})
if mig_fin.isna().any().any():
    print("AVISO: alguna proyección no cubre todos los países:\n", mig_fin.isna().sum())
mig_total = mig_fin.sum().loc[METODOS]
print(f"\n=== Migrantes netos acumulados {ANIO_CORTE + 1}–{ANIO_FINAL} de la región (millones de personas) ===")
print((mig_total / 1000).round(2).rename("millones"))
# RESULTADO:
# Migrantes netos acumulados 2024–2050 de la región (millones; negativo = emigración neta): ONU −7.94, Random Forest −9.12,
# persistencia −10.06, regresión lineal −21.84, Bayes −22.38 y XGBoost −25.52. Todas proyectan emigración neta, pero el rango es
# muy amplio: la ONU es la menos negativa, Random Forest y la persistencia quedan cerca (1.1 a 1.3 veces la de la ONU) y la
# regresión lineal, Bayes y XGBoost proyectan unas 2.8 a 3.2 veces la emigración de la ONU. Ojo: en el backtest de 2020–2023 la
# ONU sobrestimó la migración neta en 1.1 millones y los modelos la subestimaron en 0.1 a 1.1 millones, o sea que cada lado tiene
# un sesgo en dirección distinta (medido en 4 años, no en 27). Es una aproximación: usa la población de 2023 fija en todas.

# 5.3 Figuras
# Guarda las tablas (si GUARDAR_SALIDAS = True) y dibuja las figuras 09 y 10.
largo = pd.concat([a_largo(df, "CNMR").assign(modelo=m) for m, df in proyecciones.items()], ignore_index=True)
guardar_csv(largo, "proyecciones_CNMR_LAC.csv", index=False)
guardar_csv(mig_fin, f"migrantes_acumulados_{ANIO_CORTE + 1}_{ANIO_FINAL}_por_modelo_LAC.csv")

_ = grafico_proyecciones(real, proyecciones, [p for p in PAISES_GRAFICO if p in real.columns],
                     nombres_iso, "09_projections_by_country")
mostrar()
# RESULTADO (figura 09):
# Colombia: la ONU baja de ≈ 2.7 a ≈ 0 hacia 2050; la persistencia queda en 2.9; la regresión lineal y XGBoost caen a ≈ −1.3 y
# −1.4 (XGBoost ya hacia 2027); Bayes converge a ≈ −0.6; Random Forest salta a ≈ 6 y oscila entre 5.7 y 6.2, muy por encima del
# último dato (2.9) y de todos los demás. México: la ONU se queda en ≈ −0.8 (−0.65 en 2050) y los modelos proyectan más emigración:
# regresión lineal y XGBoost ≈ −1.7, Bayes ≈ −2.6 y Random Forest baja en escalones hasta ≈ −2.8. Venezuela: todos suben desde
# ≈ −4 hacia −1 a −2.5 (la persistencia queda en −4, XGBoost en ≈ −1 y la ONU llega a ≈ −0.8). Brasil: la ONU sube de −1.1 a
# ≈ −0.15; Bayes llega a ≈ −0.55 y la regresión lineal, la persistencia, Random Forest (en zigzag) y XGBoost se quedan entre −1.1 y
# −1.25. Random Forest y XGBoost son funciones escalonadas de la CNMR del año anterior y, proyectados de forma recursiva, terminan
# en una meseta o en un zigzag; y ningún modelo tiene efecto por país. Ninguno reproduce la trayectoria gradual de la ONU; Bayes es
# el de forma más parecida (curvas suaves). Las escalas son muy distintas: en Brasil toda la diferencia entre métodos es de ≈ 1 por mil.
_ = grafico_acumulados(mig_total, "10_cumulative_net_migrants_by_projection")
mostrar()
# RESULTADO (figura 10):
# Mismos números que la tabla de 5.2, en millones de personas: ONU −7.9, Random Forest −9.1, persistencia −10.1, regresión lineal
# −21.8, Bayes −22.4 y XGBoost −25.5. La ONU es la barra más corta (menos emigración neta) y XGBoost la más larga: entre ellas hay
# un factor de ≈ 3. Los cinco métodos propios dan más emigración neta que la ONU.

# %% MAPA INTERACTIVO 1950–2050 · América Latina y el Caribe -----------------------------------

# Define los colores por clases del mapa, el valor máximo de la escala y los textos de la leyenda.
def escala_color_mapa():
    c = CORTES_MAPA
    bordes = [-x for x in reversed(c)] + list(c)
    cmax = max(c) * 1.5
    pos = [0.0] + [(b + cmax) / (2 * cmax) for b in bordes] + [1.0]
    escala = []
    for i in range(7):
        escala += [[pos[i], PALETA_MAPA[i]], [pos[i + 1], PALETA_MAPA[i]]]

    def signo(x):
        return f"+{x}" if x > 0 else (f"−{abs(x)}" if x < 0 else "0")

    rango = [f"{signo(-c[2])} or less", f"{signo(-c[2])} to {signo(-c[1])}",
             f"{signo(-c[1])} to {signo(-c[0])}", f"{signo(-c[0])} to {signo(c[0])}",
             f"{signo(c[0])} to {signo(c[1])}", f"{signo(c[1])} to {signo(c[2])}",
             f"{signo(c[2])} or more"]
    texto = ["Very high<br>emigration", "High<br>emigration", "Moderate<br>emigration",
             "Near<br>balance", "Moderate<br>immigration", "High<br>immigration",
             "Very high<br>immigration"]
    return escala, cmax, rango, texto

# Arma los cuadros de color, los textos y las notas que van debajo del mapa.
def leyenda_mapa(rango, texto, alto_plot):
    def fy(px):
        return -px / alto_plot

    x_ini, x_ancho = 0.10, 0.80 / 7
    formas = [dict(type="rect", xref="paper", yref="paper",
                   x0=x_ini + i * x_ancho, x1=x_ini + (i + 1) * x_ancho, y0=fy(88), y1=fy(62),
                   fillcolor=PALETA_MAPA[i], line=dict(color=P["fondo"], width=1)) for i in range(7)]

    def nota(txt, x, y, xanchor="center", size=11.5, color=P["texto"]):
        return dict(text=txt, x=x, y=y, xref="paper", yref="paper", xanchor=xanchor,
                    yanchor="top", showarrow=False, font=dict(size=size, color=color))

    anotaciones = [nota(f"<b>{rango[i]}</b><br>{texto[i]}", x_ini + (i + 0.5) * x_ancho, fy(94))
                   for i in range(7)]
    anotaciones += [
        nota("<b>Annual net migration per 1,000 inhabitants</b> (CNMR)", 0.5, fy(14), size=13),
        nota("◀ Red: more people leave than arrive", x_ini, fy(40), "left", color=PALETA_MAPA[0]),
        nota("Blue: more people arrive than leave ▶", x_ini + 7 * x_ancho, fy(40), "right",
             color=PALETA_MAPA[-1]),
        nota("Example: +5 means that year the country gains 5 people per 1,000 inhabitants; "
             "−5, that it loses 5. Gray: no data or outside Latin America.", 0.5, fy(182), size=11,
             color=P["texto2"]),
        nota("Source: UN, World Population Prospects 2024. Our own projections start in 2023.",
             0.5, fy(204), size=10.5, color=P["texto3"]),
    ]
    return formas, anotaciones

# Crea los botones Play y Pause, el que rota entre las proyecciones y los de retroceder y avanzar un año. Todos van en la
# fila de arriba del mapa, justo debajo de la barra del tiempo.
def botones_mapa(nombres, etiqueta_inicial):
    def boton(label, metodo, args, x, xanchor, nombre, pad_l=0, y=1.0, yanchor="bottom"):
        b = dict(label=label, method=metodo)
        if args is not None:
            b["args"] = args
        return dict(type="buttons", direction="right", showactive=False, name=nombre,
                    x=x, xanchor=xanchor, y=y, yanchor=yanchor, pad=dict(l=pad_l),
                    buttons=[b], bgcolor="#FFFFFF", bordercolor=P["linea"],
                    font=dict(color=P["texto"], size=13))

    menus = [
        boton("Play", "animate",
              [None, dict(fromcurrent=True, mode="immediate", frame=dict(duration=150, redraw=True),
                          transition=dict(duration=0))], 0.0, "left", "play"),
        boton("Pause", "animate",
              [[None], dict(mode="immediate", frame=dict(duration=0, redraw=False),
                            transition=dict(duration=0))], 0.0, "left", "pausa", pad_l=70),
    ]
    if len(nombres) > 1:
        menus.append(boton(etiqueta_inicial, "skip", None, 1.0, "right", "cambiar_proyeccion"))
    menus.append(boton("◀ Back 1 year", "skip", None, 0.5, "right", "atras"))
    menus.append(boton("Forward 1 year ▶", "skip", None, 0.5, "left", "adelante", pad_l=8))
    return menus

# Devuelve el JavaScript del mapa. Al hacer clic cambia la capa visible, el título y el texto del botón de proyección; con
# los botones de un año salta al cuadro anterior o siguiente y mueve la barra del tiempo. Lleva la cuenta del año actual
# con los eventos de la barra y de la animación.
def js_controles_mapa(titulos, etiquetas, cuadros):
    js = """
var gd = document.getElementById('{plot_id}');
var titulos = __TITULOS__, etiquetas = __ETIQUETAS__, cuadros = __CUADROS__;
var kp = 0, n = titulos.length, k = 0;
function ir(j) {
  j = Math.max(0, Math.min(cuadros.length - 1, j));
  k = j;
  Plotly.animate(gd, [cuadros[j]], {mode: 'immediate', frame: {duration: 0, redraw: true}, transition: {duration: 0}});
  Plotly.relayout(gd, {'sliders[0].active': j});
}
gd.on('plotly_sliderchange', function(ev) { if (ev && ev.slider) k = ev.slider.active; });
gd.on('plotly_animatingframe', function(ev) { var j = cuadros.indexOf(ev.name); if (j >= 0) k = j; });
gd.on('plotly_buttonclicked', function(ev) {
  if (!ev || !ev.menu) return;
  if (ev.menu.name === 'atras') { ir(k - 1); }
  else if (ev.menu.name === 'adelante') { ir(k + 1); }
  else if (ev.menu.name === 'cambiar_proyeccion' && n > 1) {
    kp = (kp + 1) % n;
    var visibles = [];
    for (var j = 0; j < n; j++) visibles.push(j === kp);
    Plotly.update(gd, {visible: visibles},
                  {'title.text': titulos[kp], 'updatemenus[2].buttons[0].label': etiquetas[kp]});
  }
});
"""
    return (js.replace("__TITULOS__", json.dumps(titulos, ensure_ascii=False))
              .replace("__ETIQUETAS__", json.dumps(etiquetas, ensure_ascii=False))
              .replace("__CUADROS__", json.dumps(cuadros, ensure_ascii=False)))

# Crea el mapa año por año (1950–2050) con control deslizante y botones, y lo guarda como HTML.
# Hasta 2023 muestra lo observado; después, la proyección elegida. Devuelve la ruta del archivo.
def mapa_interactivo(real, proyecciones, detalle, nombres_paises, ruta_html):
    nombres = list(proyecciones)
    n_proy = len(nombres)
    anios = list(range(ANIO_INICIO, ANIO_FINAL + 1))
    paises = sorted(real.columns)
    etiquetas = [str(a) if a <= ANIO_CORTE else f"{a} · projection" for a in anios]

    def z_de(p, a):
        fuente = real if a <= ANIO_CORTE else proyecciones[p]
        if a not in fuente.index:
            return [None] * len(paises)
        v = fuente.loc[a].reindex(paises).astype(float).round(2)
        return [None if pd.isna(x) else float(x) for x in v]

    titulos = [(f"<b>Net migration in Latin America and the Caribbean, {ANIO_INICIO}–{ANIO_FINAL}"
                f" · Projection: {EN_MODELO.get(p, p)}</b><br><sup>Up to {ANIO_CORTE}: UN estimates"
                f" · From {ANIO_CORTE + 1}: {detalle[p]}</sup>") for p in nombres]
    etiquetas_boton = [f"↻ Projection: {EN_MODELO.get(p, p)} (click to change)" for p in nombres]

    escala, cmax, rango, texto = escala_color_mapa()
    alto, m_t, m_b = 915, 205, 230
    alto_plot = alto - m_t - m_b
    formas, anotaciones = leyenda_mapa(rango, texto, alto_plot)

    trazas = [go.Choropleth(
        locations=paises, z=z_de(p, anios[0]), text=nombres_paises, coloraxis="coloraxis",
        hovertemplate="<b>%{text}</b><br>%{z:+.1f} per 1,000 pop.<extra></extra>",
        name=EN_MODELO.get(p, p), visible=(k == 0), marker=dict(line=dict(color=P["fondo"], width=0.4)))
        for k, p in enumerate(nombres)]
    fotogramas = [go.Frame(name=etiquetas[i], traces=list(range(n_proy)),
                           data=[go.Choropleth(z=z_de(p, a)) for p in nombres])
                  for i, a in enumerate(anios)]
    pasos = [dict(method="animate", label=(str(a) if a <= ANIO_CORTE else f"{a} · proj."),
                  args=[[e], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                  transition=dict(duration=0))]) for a, e in zip(anios, etiquetas)]

    fig = go.Figure(data=trazas, frames=fotogramas)
    fig.update_layout(
        height=alto, margin=dict(t=m_t, b=m_b, l=20, r=20),
        title=dict(text=titulos[0], x=0.5, y=0.97, yanchor="top",
                   font=dict(size=20, color=P["texto"])),
        paper_bgcolor=P["fondo"], plot_bgcolor=P["fondo"], font=dict(color=P["texto"]),
        geo=dict(projection=dict(type="natural earth"), resolution=50,
                 lonaxis=dict(range=[-120, -30]), lataxis=dict(range=[-57, 33]),
                 bgcolor=P["mar"], showframe=False, showcoastlines=False,
                 showland=True, landcolor=P["tierra"], showocean=True, oceancolor=P["mar"],
                 showlakes=False, showcountries=True, countrycolor=P["fondo"], countrywidth=0.4),
        coloraxis=dict(colorscale=escala, cmin=-cmax, cmax=cmax, showscale=False),
        shapes=formas, annotations=anotaciones,
        updatemenus=botones_mapa(nombres, etiquetas_boton[0]),
        sliders=[dict(active=0, steps=pasos, x=0.0, len=1.0, xanchor="left", y=1 + 135 / alto_plot,
                      yanchor="top", pad=dict(t=0, b=0, l=0, r=0),
                      currentvalue=dict(prefix="Year: ", visible=True, xanchor="left",
                                        font=dict(size=18, color=P["texto"])),
                      font=dict(size=10, color=P["texto2"]),
                      bgcolor="#C9D6DB", activebgcolor=P["barras2"][1], bordercolor=P["barras2"][1], borderwidth=1,
                      tickcolor=P["texto3"], ticklen=10, tickwidth=1, minorticklen=5)])

    js = js_controles_mapa(titulos, etiquetas_boton, etiquetas)
    ruta_html = Path(ruta_html)
    ruta_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(ruta_html, include_plotlyjs=True, auto_play=False, post_script=js)
    return ruta_html

# Texto que sale en el subtítulo del mapa para la proyección de la ONU y las de los cinco modelos (en inglés, como el resto
# del mapa). El botón del mapa rota entre ellas, todas al mismo nivel.
DETALLE_PROY = {
    "ONU": "official UN projection (WPP 2024, medium scenario)",
    "Persistencia": "the 2023 migration rate stays constant (minimum benchmark)",
    "Regresión lineal": "linear regression with lags, recursive projection with mean reversion",
    "Bayes": "hierarchical Bayesian regression (posterior mean), recursive projection with mean reversion",
    "Random Forest": "Random Forest with lags, recursive projection with mean reversion",
    "XGBoost": "XGBoost with lags, recursive projection with mean reversion",
}
detalle_mapa = {k: DETALLE_PROY.get(k, k) for k in proyecciones}
nombres_paises = [nombres_iso[p] for p in sorted(real.columns)]

destino_mapa = (CARPETA_SALIDA if GUARDAR_SALIDAS else Path(tempfile.gettempdir())) / "mapa_migracion_neta_LAC.html"
ruta_mapa = mapa_interactivo(real, proyecciones, detalle_mapa, nombres_paises, destino_mapa)
print("Mapa guardado en:" if GUARDAR_SALIDAS else "Mapa abierto desde un archivo temporal (no se guardó en tu carpeta):", ruta_mapa)
# RESULTADO:
# Se abre en el navegador el mapa de la migración neta de 1950 a 2050. Con Play y Pause se recorren los años; la barra del
# tiempo y los botones Back 1 year y Forward 1 year permiten ir a cualquier año y avanzar o retroceder de uno en uno. El
# botón de proyección rota entre la ONU y los cinco modelos (persistencia, regresión lineal, Bayes, Random Forest y
# XGBoost), así se ve de un vistazo en qué países y años no se ponen de acuerdo.
if ABRIR_MAPA:
    webbrowser.open(Path(ruta_mapa).resolve().as_uri())

# %% CONCLUSIONES ------------------------------------------------------------------------------
# 1. La migración de un año se parece sobre todo a la del año anterior: CNMR_lag1 sola da R² ≈ 0.73. De 49 variables demográficas,
#    5 pasan p < 0.05 y ninguna sobrevive a la corrección de Holm; la única que quedó (MedianAgePop) no baja el error fuera de muestra.
# 2. A un año, XGBoost tiene el menor RMSE (12.3 en la prueba 2019–2023 frente a 17.1 de la persistencia), pero por MAE gana la
#    regresión lineal: los RMSE los mueven unos pocos territorios con tasas extremas. En el backtest recursivo 2019–2023 XGBoost
#    también tiene el menor error de CNMR (13.48) y de población (4.5 millones en suma absoluta por país).
# 3. Frente a la ONU (revisión WPP 2022 contra WPP 2024, años 2020–2023): la ONU tiene el menor RMSE conjunto (6.39 frente a 6.80 del
#    mejor modelo); los modelos le ganan en 2020–2021 y la ONU en 2022–2023; y la ONU sobrestima el total regional (+1.12 millones)
#    mientras los modelos lo subestiman. Es una sola revisión con cuatro años: indicativo, no concluyente.
# 4. Proyección 2024–2050: la ONU suma −7.9 millones de migrantes netos en la región y los modelos entre −9.1 y −25.5. La diferencia
#    entre métodos (un factor de ≈ 3) es mayor que cualquier ventaja medida en las pruebas, que cubren de 1 a 5 años y no 27: las
#    proyecciones sirven como escenarios, no como pronósticos.
# 5. Por verificar antes de citar la etapa 4: las unidades de migration.txt (ver ARCHIVOS_VINTAGE) y el piso de ruido de las
#    bandas bayesianas (BAYES_ESCALA).

# %% LIMITACIONES Y TRABAJO FUTURO (complementa los supuestos del inicio) -------------------------
# Techo de predictibilidad. La CNMR del año anterior da R² ≈ 0.73 dentro de muestra, pero en la prueba 2019–2023 el mejor modelo
#   (XGBoost) llega a R² = 0.26 y la regresión lineal y Bayes quedan en −0.26 y −0.34: la migración depende de choques (crisis
#   venezolana, covid) que ningún modelo con estos datos anticipa. Bajar mucho más el error no es realista con esta información,
#   y forzarlo con más complejidad es la vía más probable al sobreajuste. Los modelos se dejan simples a propósito.
# La prueba ya está vista. Los resultados de la prueba 2019–2023, del backtest y de la etapa 4 ya se conocen: ajustar los modelos
#   mirándolos los contaminaría y dejarían de ser una medida honesta. Cualquier mejora debe evaluarse con datos no vistos (por
#   ejemplo, otras revisiones pasadas de la ONU o una revisión futura).
# Mejoras posibles, NO probadas con estos datos (no se afirma que bajen el error):
#   1. Promediar modelos (por ejemplo regresión lineal, Random Forest y XGBoost): no agrega parámetros que ajustar.
#   2. Mezclar con la ONU con pesos fijos (por ejemplo 50/50), sin ajustarlos con los datos: con una sola revisión se sobreajustarían.
#   3. Elegir lambda con varias ventanas móviles en lugar de una sola de 5 años (hoy está poco definido, ver 3.1).
#   4. Sumar revisiones pasadas de la ONU (WPP 2015, 2017, 2019): no baja el error, pero hace menos frágil la comparación de la etapa 4.
#   5. Reportar también el error ponderado por población o sin los territorios pequeños del Caribe, declarando la decisión (supuesto 5).
# Se evitó a propósito: afinar hiperparámetros de Random Forest o XGBoost (con un solo predictor casi no hay qué afinar y se
#   sobreajustaría a 5 años de validación) y agregar variables o rezagos hasta que baje el error de prueba.
