# Barcelona Tourist Leakage Tracker (TLT)

Aplicación interactiva y sistema predictivo desarrollado en el marco del **Mobile Data Challenge** para detectar y anticipar fenómenos de **gentrificación y fuga turística** en los 73 barrios de Barcelona, combinando datos de movilidad de Telefónica (2023–2025) con datos demográficos y turísticos de **Open Data BCN**.

---

## 1. ¿En qué consiste el proyecto?

La gentrificación turística suele abordarse cuando sus efectos (encarecimiento de la vivienda, desplazamiento vecinal y pérdida de comercio local) ya son difíciles de revertir. **Tourist Leakage Tracker (TLT)** analiza si los flujos de visitantes internacionales se están desplazando desde los **6 barrios emisores saturados del centro** (*el Raval, el Barri Gòtic, la Barceloneta, Sant Pere, Santa Caterina i la Ribera, la Sagrada Família* y *la Dreta de l'Eixample*) hacia los **67 barrios receptores** de Barcelona.

La solución integra dos componentes complementarios:

1. **Sistema analítico de alerta (*glass-box*):** calcula mensualmente un **Índice de Fuga Turística ($0\text{–}100$)** a partir de cinco pilares ponderados —crecimiento, presión local, *Z-Score*, viviendas de uso turístico (HUT) y perfil de fin de semana—:
   $$\text{Índice} = 100 \cdot (0.30\,S_{\text{CREC}} + 0.25\,S_{\text{PRES}} + 0.20\,S_{\text{Z}} + 0.15\,S_{\text{HUT}} + 0.10\,S_{\text{FINDE}})$$
   Con ello clasifica cada barrio receptor en cuatro estados de alerta: **No representativo** (`nr`), **Estable** (`estable`), **Vigilancia** (`vig`) y **Riesgo Inminente** (`risc`).
2. **Modelo predictivo (XGBoost):** clasificador multiclase entrenado con 22 *features* mensuales que anticipa el estado de alerta de cada barrio para el **mes siguiente ($M+1$)** evitando *data leakage*, e incluye una previsión operativa fuera de muestra para **septiembre de 2025**.

---

## 2. Organización de archivos

El repositorio se estructura en tres bloques funcionales:

### 1. Creación y procesamiento del dataset (`.csv`)
| Archivo | Descripción |
| :--- | :--- |
| `international_movility.ipynb` | Procesa y unifica la tabla M1 de movilidad de Telefónica (32 meses, ene. 2023 – ago. 2025), filtrando únicamente los desplazamientos de origen **internacional** entre los 73 barrios y eliminando columnas redundantes. |
| `HUT_dataset.ipynb` | Integra las tablas trimestrales (T1–T4) de Viviendas de Uso Turístico (HUT) de Open Data BCN, asigna `0` a los barrios sin registros e interpola linealmente el 1.er trimestre de 2024 (no disponible en la fuente original). |
| `barrio_poblacion_movilidad_hut.ipynb` | Cruza la movilidad internacional con la población anual por barrio (Padrón Municipal) y los datos de HUT, generando el dataset analítico diario consolidado (`movilidad_hut_poblacion_interpolated.csv`). |
| `xgboost_dataset.ipynb` | Filtra los flujos desde los 6 nodos emisores hacia los 67 barrios receptores, construye las 22 *features* mensuales, desplaza la etiqueta objetivo un mes ($M \rightarrow M+1$) y genera los splits temporales en `movilidad_ml_mensual.csv` y `movilidad_ml_ultimo_mes.csv` (agosto 2025). |

### 2. Ejecución de la aplicación (Dashboard Streamlit)
| Archivo | Descripción |
| :--- | :--- |
| `tlt_app.py` | Script principal del dashboard en **Streamlit**. Despliega la interfaz web, los mapas interactivos de Barcelona, el cálculo del índice analítico, las fichas de barrio y las tres pestañas principales. |
| `prediccio_xgb.py` | Módulo de soporte predictivo encargado de gestionar la inferencia del modelo XGBoost, calcular probabilidades por clase, métricas de evaluación frente al *baseline* de persistencia y servir los resultados a `tlt_app.py`. |

### 3. Creación y entrenamiento del modelo XGBoost
| Archivo | Descripción |
| :--- | :--- |
| `xgboost_classification` | Código de entrenamiento, ajuste de hiperparámetros (*BayesSearchCV* con validación temporal *walk-forward* en 3 *folds* y *sample weighting*) y evaluación del clasificador multiclase `XGBClassifier` en validación y test. |

---

## 3. Instalación y ejecución

### Requisitos previos
- **Sistema operativo:** Windows 10+, macOS 12+ o Linux (Ubuntu 20.04+).
- **Software:** [Git](https://git-scm.com/) y [Anaconda](https://www.anaconda.com/download) (Python 3.9+ mínimo; **Python 3.11+ recomendado**).
- **Almacenamiento:** al menos 600 MB libres (1 GB recomendado).

### Pasos de instalación

1. **Clonar el repositorio:**
   ```bash
   git clone https://github.com/adriaagc/BCN_Tourist_Leakage_Tracker.git
   cd BCN_Tourist_Leakage_Tracker
   ```

2. **Crear y activar el entorno virtual con Conda e instalar dependencias:**
   ```bash
   conda create -n tlt-env python=3.11 -y
   conda activate tlt-env
   pip install -r requirements.txt
   ```

3. **Ejecutar el dashboard con Streamlit:**
   ```bash
   streamlit run tlt_app.py
   ```
   Se abrirá automáticamente una pestaña en tu navegador en `http://localhost:8501`.

---

## 4. Cómo utilizar el dashboard

Tras una portada introductoria y una sección explicativa sobre la metodología y los nodos emisores, la aplicación se organiza en **tres pestañas**:

1. **Análisis analítico:**
   - Selecciona cualquier mes entre **enero de 2023 y agosto de 2025** mediante el *slider* temporal.
   - Haz clic sobre cualquier barrio en el mapa para consultar su ficha detallada: puntuación del índice ($0\text{–}100$), viajes mensuales/diarios, presión local, *Z-Score*, desglose de los 5 pilares, justificación automática del diagnóstico y recomendación municipal (refuerzo operativo en fines de semana frente a inspecciones y revisión preventiva del PEUAT).
2. **Modelo Analítico vs. Predicciones XGBoost ($t+1$):**
   - Compara dos mapas sincronizados del mismo mes: diagnóstico real (izquierda) frente a la predicción de XGBoost (derecha).
   - En el mapa predictivo, la saturación del color indica la **confianza** del modelo y un **contorno punteado** resalta los barrios con discrepancias.
   - Selecciona un barrio para revisar su trayectoria histórica y la distribución de probabilidades entre las 4 clases; en la parte inferior se muestran las matrices de confusión, métricas globales/por clase frente al *baseline* de persistencia y la importancia de variables.
3. **Previsión futura (septiembre de 2025):**
   - Ejecuta la inferencia fuera de muestra sobre los datos de agosto de 2025 (`movilidad_ml_ultimo_mes.csv`) para visualizar el estado de alerta previsto en los 67 barrios receptores para **septiembre de 2025**.

---

## 5. Replicación del dataset

Si deseas ejecutar únicamente el dashboard, basta con los `.csv` ya procesados. Si quieres **replicar desde cero** todo el pipeline de datos, necesitas recopilar las siguientes fuentes y organizarlas en directorios locales antes de ejecutar los *notebooks*:

### Fuentes de datos necesarias
1. **Movilidad de Telefónica (Tabla M1, 2023–2025):** 32 archivos mensuales de viajes diarios origen-destino por barrio en Barcelona (proporcionados en el *Mobile Data Challenge* bajo acuerdo de confidencialidad).
2. **Viviendas de Uso Turístico (HUT):** archivos `.csv` trimestrales (T1–T4 de 2023 a 2025, salvo T1 2024 que se interpola automáticamente) descargables desde [Open Data BCN – HUT](https://opendata-ajuntament.barcelona.cat/data/es/dataset/habitatges-us-turistic).
3. **Población por barrio (Padrón Municipal a 1 de enero):** archivos `.csv` anuales (2023–2025) descargables desde [Open Data BCN – Padrón](https://opendata-ajuntament.barcelona.cat/data/es/dataset/pad_mdbas).
4. **Cartografía de los 73 barrios de Barcelona:** capa geográfica (GeoJSON/Shapefile) necesaria para el renderizado de mapas en Streamlit.

### Estructura recomendada de directorios de datos
```text
data/
├── raw/
│   ├── movilidad/        # Tablas M1 mensuales de Telefónica (.csv)
│   ├── hut/              # Tablas trimestrales de HUT (.csv)
│   └── poblacion/        # Tablas anuales del Padrón Municipal (.csv)
└── processed/            # Salida generada por los notebooks
    ├── movilidad_hut_poblacion_interpolated.csv
    ├── movilidad_ml_mensual.csv
    └── movilidad_ml_ultimo_mes.csv
```

### Orden de ejecución para regenerar los `.csv`
1. `international_movility.ipynb` $\rightarrow$ limpia y unifica la movilidad internacional.
2. `HUT_dataset.ipynb` $\rightarrow$ consolida e interpola las HUT trimestrales.
3. `barrio_poblacion_movilidad_hut.ipynb` $\rightarrow$ genera `movilidad_hut_poblacion_interpolated.csv`.
4. `xgboost_dataset.ipynb` $\rightarrow$ genera `movilidad_ml_mensual.csv` (1.273 observaciones, 22 *features*) y `movilidad_ml_ultimo_mes.csv`.

---

## 6. Resultados del modelo XGBoost

El modelo (`XGBClassifier`) se entrenó con **partición cronológica estricta** ($\max(\text{train}) < \min(\text{val}) < \min(\text{test})$) descartando 2023 del entrenamiento (usado solo como histórico de retardos y línea base). Para mitigar el desbalanceo de clases se aplicó *sample weighting* inversamente proporcional a la frecuencia de cada clase, y el ajuste de hiperparámetros se realizó con **optimización bayesiana (`BayesSearchCV`, 40 iteraciones)** optimizando F1-Macro sobre **3 *folds* temporales (*walk-forward*)**.

### Partición del dataset y esquema de validación temporal

**Tabla 1: Split cronológico del dataset (`movilidad_ml_mensual.csv`)**

| Partición | Rango Temporal | Núm. Samples | `nr` | `estable` | `vig` | `risc` | Utilidad |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `train` | 2024-01 a 2024-12 | 804 | 89 | 161 | 370 | 184 | Entrenamiento y búsqueda de hiperparámetros |
| `val` | 2025-01 a 2025-04 | 268 | 30 | 47 | 123 | 68 | Evaluación para detectar *overfitting* |
| `test` | 2025-05 a 2025-07 | 201 | 21 | 57 | 87 | 36 | Evaluación final tras reentrenar con `train + val` |

**Tabla 2: Esquema de los 3 *folds* temporales (`splits_walk_forward`)**

| Fold | Ene–Jun (6m) | Jul–Ago (2m) | Sep–Oct (2m) | Nov–Dic (2m) | Samples Train / Val |
| :---: | :---: | :---: | :---: | :---: | :---: |
| Fold 1 | Train | Val | – | – | 402 / 134 |
| Fold 2 | Train | Train | Val | – | 536 / 134 |
| Fold 3 | Train | Train | Train | Val | 670 / 134 |

---

### Primer entrenamiento (Evaluación en Validación, $N = 268$)

Se comparó XGBoost frente a un *baseline* de **Persistencia** (asumir que el estado en $M+1$ será idéntico al del mes $M$).

**Tabla 3: Rendimiento por clase en validación (XGBoost vs. Persistencia)**

| Clase | Samples ($N$) | Precisión (XGB / Pers.) | Recall (XGB / Pers.) | F1-Score (XGB / Pers.) |
| :---: | :---: | :---: | :---: | :---: |
| `nr` | 30 | 0.93 / 0.93 | 0.93 / 0.93 | 0.93 / 0.93 |
| `estable` | 47 | 0.67 / 0.79 | 0.66 / 0.64 | 0.67 / 0.71 |
| `vig` | 123 | 0.76 / 0.76 | 0.57 / 0.72 | 0.65 / 0.74 |
| `risc` | 68 | 0.59 / 0.67 | 0.87 / 0.82 | 0.70 / 0.74 |

**Tabla 4: Comparación global en validación**

| Métrica | XGBoost | Persistencia | Diferencia |
| :---: | :---: | :---: | :---: |
| F1-Macro | 0.738 | 0.778 | $-0.040$ |
| Accuracy | 70% (188/268) | 75% (202/268) | $-5\%$ |

**Análisis:** En validación, la persistencia logra mejores métricas agregadas debido a la alta inercia temporal entre meses consecutivos. Sin embargo, gracias al balanceo de pesos, XGBoost prioriza la detección temprana de situaciones críticas (`risc`), alcanzando un **87% de recall** (detectando 59 de los 68 casos reales frente a 56 de la persistencia) a cambio de generar más alertas preventivas.

---

### Segundo entrenamiento (Evaluación en Test, $N = 201$)

Tras reentrenar el modelo final combinando todo el histórico de `train + val` (enero 2024 – abril 2025), se evaluó sobre el conjunto de test (mayo – julio 2025).

**Tabla 5: Rendimiento por clase en test (XGBoost vs. Persistencia)**

| Clase | Samples ($N$) | Precisión (XGB / Pers.) | Recall (XGB / Pers.) | F1-Score (XGB / Pers.) |
| :---: | :---: | :---: | :---: | :---: |
| `nr` | 21 | 0.91 / 1.00 | 1.00 / 1.00 | 0.95 / 1.00 |
| `estable` | 57 | 0.85 / 0.85 | 0.81 / 0.77 | 0.83 / 0.81 |
| `vig` | 87 | 0.84 / 0.79 | 0.78 / 0.80 | 0.81 / 0.80 |
| `risc` | 36 | 0.72 / 0.74 | 0.86 / 0.81 | 0.78 / 0.77 |

**Tabla 6: Comparación global en test**

| Métrica | XGBoost | Persistencia | Diferencia |
| :---: | :---: | :---: | :---: |
| F1-Macro | 0.844 | 0.844 | $0.000$ |
| Accuracy | 83% (166/201) | 82% (164/201) | $+1\%$ |

**Análisis:** Al incorporar los primeros meses de 2025 al entrenamiento, XGBoost da un salto notable de rendimiento: **iguala el F1-Macro** del *baseline* de persistencia (**0.844**) y **lo supera ligeramente en exactitud global** (**83%** frente a **82%**), manteniendo además una mayor sensibilidad en la clase crítica `risc` (**0.86** frente a **0.81** de *recall*). Esto confirma que disponer de más histórico reciente permite capturar mejor las transiciones estacionales hacia el periodo estival.

---

## 7. Equipo

Proyecto desarrollado por el **Team 202A**: Ernest Fosch Muntané (PM), Adrià García Coscolla, Manel Gutiérrez Fabregat, Sara Viu, Carles Marín y Álex Carrascal.