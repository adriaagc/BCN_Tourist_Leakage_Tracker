"""
prediccio_xgb.py — Prediccions XGBoost de l'estat d'un barri al mes següent (t+1).

Es pot fer servir des del dashboard (app8_mvp.py) i també des d'un notebook:

    from prediccio_xgb import carregar_model, carregar_dataset_ml, predir_estat_barri
    model, meta = carregar_model()
    df_ml = carregar_dataset_ml()
    predir_estat_barri(df_ml, model, meta, "Sant Antoni", "2025-07")

Fitxers que espera (els genera l'últim pas del notebook xgboost_classification_claude.ipynb):
    Models/xgb_tlt.json        pesos del model final
    Models/xgb_tlt_meta.json   features, classes i mètriques (opcional, però recomanat)
    Dataset/movilidad_ml_mensual.csv
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

ESTADO_NOMBRE = {0: "nr", 1: "estable", 2: "vig", 3: "risc"}
ORDRE_ESTATS = ["nr", "estable", "vig", "risc"]

RUTA_MODEL = Path("Models") / "xgb_tlt.json"
RUTA_META = Path("Models") / "xgb_tlt_meta.json"
RUTA_ML = Path("Dataset") / "movilidad_ml_mensual.csv"
RUTA_ULTIMO_MES = Path("Dataset") / "movilidad_ml_ultimo_mes.csv"


def _trobar(ruta, base=None):
    """Busca el fitxer al directori de treball i, si no hi és, al costat de l'script."""
    ruta = Path(ruta)
    candidats = [ruta]
    if base is not None:
        candidats.append(Path(base) / ruta)
    candidats.append(Path(__file__).resolve().parent / ruta)
    for c in candidats:
        if c.exists():
            return c
    return None


# -------------------------------------------------------------------------
# CÀRREGA
# -------------------------------------------------------------------------
def carregar_model(ruta_model=RUTA_MODEL, ruta_meta=RUTA_META, base=None):
    """Carrega el model XGBoost entrenat i les seves metadades.

    Si no hi ha fitxer de metadades, les features es llegeixen del mateix model
    (XGBoost guarda els noms de columna quan s'entrena amb un DataFrame)."""
    from xgboost import XGBClassifier   # import aquí: l'app funciona sense xgboost si no s'obre la pestanya

    p_model = _trobar(ruta_model, base)
    if p_model is None:
        raise FileNotFoundError(f"No s'ha trobat el model: {ruta_model}")
    model = XGBClassifier()
    model.load_model(str(p_model))

    meta = {}
    p_meta = _trobar(ruta_meta, base)
    if p_meta is not None:
        with open(p_meta, encoding="utf-8") as f:
            meta = json.load(f)

    if not meta.get("features"):
        noms = model.get_booster().feature_names
        if not noms:
            raise ValueError("El model no porta noms de features i no hi ha fitxer de metadades.")
        meta["features"] = list(noms)
    if not meta.get("classes_cod"):
        meta["classes_cod"] = list(range(int(getattr(model, "n_classes_", 4))))
    meta["noms_classes"] = [ESTADO_NOMBRE[int(c)] for c in meta["classes_cod"]]
    return model, meta


def carregar_dataset_ml(ruta_csv=RUTA_ML, normalitzar=None, base=None):
    """Llegeix movilidad_ml_mensual.csv. `normalitzar` és una funció opcional per
    portar els noms de barri al mateix format que el GeoJSON."""
    p = _trobar(ruta_csv, base)
    if p is None:
        raise FileNotFoundError(f"No s'ha trobat el dataset ML: {ruta_csv}")
    df = pd.read_csv(p, dtype={"year_month": str, "mes_objetivo": str})
    df["barrio_destino_name"] = df["barrio_destino_name"].astype(str).str.strip()
    if normalitzar is not None:
        df["barrio_destino_name"] = df["barrio_destino_name"].map(normalitzar)
    return df

def carregar_dataset_futur(ruta_csv=RUTA_ULTIMO_MES, normalitzar=None, base=None):
    """Llegeix movilidad_ml_ultimo_mes.csv i calcula automàticament mes_objetivo (t+1)
    per fer la previsió pura del mes futur sense dades reals."""
    p = _trobar(ruta_csv, base)
    if p is None:
        raise FileNotFoundError(f"No s'ha trobat el dataset de previsió futura: {ruta_csv}")
    df = pd.read_csv(p, dtype={"year_month": str, "mes_objetivo": str})
    if not df.empty:
        if "mes_objetivo" not in df.columns:
            df["mes_objetivo"] = np.nan
        sense_obj = df["mes_objetivo"].isna() | df["mes_objetivo"].astype(str).str.strip().isin(["", "nan", "None"])
        df.loc[sense_obj, "mes_objetivo"] = (
            pd.PeriodIndex(df.loc[sense_obj, "year_month"], freq="M") + 1
        ).strftime("%Y-%m")
        df["split"] = "previsio"
        if "target_estado" in df.columns:
            df["target_estado"] = np.nan
    df["barrio_destino_name"] = df["barrio_destino_name"].astype(str).str.strip()
    if normalitzar is not None:
        df["barrio_destino_name"] = df["barrio_destino_name"].map(normalitzar)
    return df

# -------------------------------------------------------------------------
# PREDICCIÓ
# -------------------------------------------------------------------------
def _matriu_features(files, meta):
    falten = [c for c in meta["features"] if c not in files.columns]
    if falten:
        raise ValueError(f"Al dataset ML hi falten {len(falten)} features del model: {falten[:8]}")
    return files[meta["features"]]


def predir_files(files, model, meta):
    """Prediu un conjunt de files del dataset ML.

    Retorna un DataFrame amb, per a cada fila: barri, mes de dades (year_month),
    mes predit (mes_objetivo), estat a t (estat_actual), estat real a t+1 si es
    coneix (real), estat predit (pred), probabilitat de cada classe (p_<estat>)
    i la probabilitat de la classe predita (confianca)."""
    noms = meta["noms_classes"]
    proba = model.predict_proba(_matriu_features(files, meta))

    out = pd.DataFrame({
        "barrio_destino_name": files["barrio_destino_name"].values,
        "year_month": files["year_month"].values,
        "mes_objetivo": files["mes_objetivo"].values,
    })
    out["split"] = files["split"].values if "split" in files.columns else None
    out["estat_actual"] = (files["estado_cod"].map(ESTADO_NOMBRE).values
                           if "estado_cod" in files.columns else None)
    out["estat_anterior"] = (files["estado_cod_lag1"].map(lambda v: ESTADO_NOMBRE.get(int(v)) if pd.notna(v) else None).values
                             if "estado_cod_lag1" in files.columns else None)
    if "target_estado" in files.columns:
        out["real"] = files["target_estado"].where(files["target_estado"].notna(), None).values
    elif "target_estado_cod" in files.columns:
        out["real"] = files["target_estado_cod"].map(lambda v: ESTADO_NOMBRE.get(int(v)) if pd.notna(v) else None).values
    else:
        out["real"] = None
    for i, n in enumerate(noms):
        out[f"p_{n}"] = proba[:, i]
    out["pred"] = [noms[k] for k in proba.argmax(axis=1)]
    out["confianca"] = proba.max(axis=1)
    return out


def predir_estat_barri(df_ml, model, meta, barri, mes_objetivo):
    """Busca a movilidad_ml_mensual.csv la fila amb aquest `mes_objetivo` i
    `barrio_destino_name` i prediu l'estat del barri per a aquell mes.

    Retorna un diccionari (o None si no hi ha cap fila):
        barri, mes_objetivo, mes_dades, pred, confianca, proba {estat: p},
        real (estat real si el dataset el té), estat_actual (estat al mes de dades),
        encert (True/False/None), split
    """
    fila = df_ml[(df_ml["mes_objetivo"] == mes_objetivo) & (df_ml["barrio_destino_name"] == barri)]
    if fila.empty:
        return None
    r = predir_files(fila.iloc[[0]], model, meta).iloc[0]
    real = r["real"] if isinstance(r["real"], str) else None
    return {
        "barri": barri,
        "mes_objetivo": mes_objetivo,
        "mes_dades": r["year_month"],
        "pred": r["pred"],
        "confianca": float(r["confianca"]),
        "proba": {n: float(r[f"p_{n}"]) for n in meta["noms_classes"]},
        "real": real,
        "estat_actual": r["estat_actual"],
        "estat_anterior": r["estat_anterior"],
        "encert": (r["pred"] == real) if real else None,
        "split": r["split"],
    }


def predir_mes(df_ml, model, meta, mes_objetivo):
    """Prediccions de tots els barris per a un mes objectiu (índex = barri)."""
    files = df_ml[df_ml["mes_objetivo"] == mes_objetivo]
    if files.empty:
        return pd.DataFrame()
    return predir_files(files, model, meta).set_index("barrio_destino_name")


# -------------------------------------------------------------------------
# MÈTRIQUES (sense dependre de scikit-learn)
# -------------------------------------------------------------------------
def metriques(real, pred, classes=ORDRE_ESTATS):
    """F1 macro, accuracy, informe per classe i matriu de confusió
    (files = real, columnes = predit), amb el mateix format que el notebook."""
    real = list(real)
    pred = list(pred)
    idx = {c: i for i, c in enumerate(classes)}
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for a, b in zip(real, pred):
        if a in idx and b in idx:
            cm[idx[a], idx[b]] += 1
    report, f1s = {}, []
    for i, c in enumerate(classes):
        tp = cm[i, i]
        prec = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
        rec = tp / cm[i, :].sum() if cm[i, :].sum() else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        report[c] = {"precision": float(prec), "recall": float(rec), "f1-score": float(f1),
                     "support": int(cm[i, :].sum())}
        f1s.append(f1)
    total = int(cm.sum())
    return {
        "f1_macro": float(np.mean(f1s)) if f1s else 0.0,
        "accuracy": float(np.trace(cm) / total) if total else 0.0,
        "report": report,
        "confusion": cm.tolist(),
    }
