"""Chargement et inférence stricte du pipeline synthétique canonique."""

from __future__ import annotations

import hashlib
import csv
import io
import json
import platform
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from joblib import __version__ as JOBLIB_VERSION
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "synthetic" / "paluscore_signal_faible.joblib"
MANIFEST_PATH = ROOT / "models" / "synthetic" / "manifest_paluscore_signal_faible.json"
SCENARIO_PATH = ROOT / "data" / "synthetic" / "eips_inspired" / "scenarios" / "scenario_signal_faible_synthetic.csv"
FEATURES = (
    "age_months", "recent_fever", "bednet_available", "bednet_use",
    "age_group", "sex", "residence_type", "region", "district",
)
ID_COLUMN = "child_id"
DOMAINS = {
    "sex": {"Féminin", "Masculin"},
    "residence_type": {"Rural", "Urbain"},
    "region": {"Tambacounda", "Kédougou", "Kolda"},
    "age_group": {"6-8", "9-11", "12-17", "18-23", "24-35", "36-47", "48-59"},
    "recent_fever": {0, 1},
    "bednet_available": {0, 1},
    "bednet_use": {0, 1},
}
_SCENARIO = pd.read_csv(SCENARIO_PATH, usecols=["district", "region"])
DISTRICT_REGION = dict(zip(_SCENARIO["district"], _SCENARIO["region"]))


def load_pipeline(path: Path = MODEL_PATH):
    """Charge le bundle validé et retourne pipeline + empreinte, pour compatibilité."""
    bundle = load_verified_bundle(path)
    return bundle["pipeline"], bundle["artifact_sha256"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bundle_cache_key(manifest_path: Path = MANIFEST_PATH) -> tuple[tuple[str, str], ...]:
    """Invalidate la ressource Streamlit si modèle, données, code ou rapports changent."""
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    relatives = [manifest["artifact"], manifest["dataset"], manifest["training_notebook"]]
    relatives.extend(manifest["evaluation_artifacts"].values())
    paths = [manifest_path, *(ROOT / relative for relative in relatives)]
    fingerprint = []
    for path in paths:
        resolved = path.resolve()
        if ROOT.resolve() not in resolved.parents or not resolved.is_file():
            raise FileNotFoundError(f"Ressource du bundle introuvable ou hors projet : {path}")
        fingerprint.append((str(resolved.relative_to(ROOT.resolve())), _sha256(resolved)))
    return tuple(fingerprint)


def _same_metric(actual: float, expected: float, label: str) -> None:
    if not np.isclose(float(actual), float(expected), atol=1e-10, rtol=0):
        raise ValueError(
            f"Métrique incohérente ({label}) : rapport={expected}, modèle={actual}."
        )


def _capacity_metrics(y_true: np.ndarray, scores: np.ndarray, capacity: float) -> dict[str, float]:
    k = max(1, int(np.ceil(len(scores) * capacity)))
    threshold = np.partition(scores, len(scores) - k)[len(scores) - k]
    above = scores > threshold
    at_threshold = scores == threshold
    weights = above.astype(float)
    weights[at_threshold] = (k - int(above.sum())) / int(at_threshold.sum())
    positives_expected = float(np.dot(weights, y_true))
    return {
        "precision": positives_expected / k,
        "recall": positives_expected / int(y_true.sum()),
        "random_precision": float(y_true.mean()),
        "random_recall": float(k / len(y_true)),
    }


def load_verified_bundle(path: Path = MODEL_PATH, manifest_path: Path = MANIFEST_PATH) -> dict:
    """Charge le modèle seulement si artefact, manifeste, données et évaluations concordent."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Pipeline ML introuvable : {path}")
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifeste du modèle introuvable : {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if path.resolve() != (ROOT / manifest.get("artifact", "")).resolve():
        raise ValueError("Le chemin du modèle ne correspond pas à l’artefact déclaré dans le manifeste.")
    artifact_hash = _sha256(path)
    if artifact_hash != manifest.get("artifact_sha256"):
        raise ValueError("Empreinte SHA-256 du modèle différente du manifeste.")

    source_path = ROOT / manifest.get("dataset", "")
    if ROOT.resolve() not in source_path.resolve().parents or not source_path.is_file() or _sha256(source_path) != manifest.get("dataset_sha256"):
        raise ValueError("Données source absentes ou empreinte différente du manifeste.")
    notebook_path = ROOT / manifest.get("training_notebook", "")
    if (
        ROOT.resolve() not in notebook_path.resolve().parents
        or not notebook_path.is_file()
        or _sha256(notebook_path) != manifest.get("notebook_sha256")
    ):
        raise ValueError("Notebook d’entraînement absent ou empreinte différente du manifeste.")

    evaluation_files = manifest.get("evaluation_artifacts", {})
    for file_key, hash_key in (("metrics", "metrics_sha256"), ("predictions", "predictions_sha256")):
        relative = evaluation_files.get(file_key)
        report_path = (ROOT / relative).resolve() if relative else None
        if report_path is None or ROOT.resolve() not in report_path.parents or not report_path.is_file():
            raise ValueError(f"Rapport d’évaluation invalide ou absent : {file_key}.")
        if _sha256(report_path) != manifest.get(hash_key):
            raise ValueError(f"Empreinte du rapport d’évaluation différente du manifeste : {file_key}.")

    training_versions = manifest.get("training_environment", {})
    if sklearn.__version__ != training_versions.get("scikit-learn"):
        raise RuntimeError(
            "Version scikit-learn incompatible avec la sérialisation du modèle : "
            f"entraînement={training_versions.get('scikit-learn')}, runtime={sklearn.__version__}."
        )
    trained_python = tuple(training_versions.get("Python", "").split(".")[:2])
    runtime_python = tuple(platform.python_version().split(".")[:2])
    if trained_python and runtime_python != trained_python:
        raise RuntimeError(
            f"Version Python incompatible : entraînement={training_versions.get('Python')}, "
            f"runtime={platform.python_version()}."
        )
    trained_numpy_major = training_versions.get("NumPy", "").split(".")[0]
    if trained_numpy_major and np.__version__.split(".")[0] != trained_numpy_major:
        raise RuntimeError(
            f"Version majeure NumPy incompatible : entraînement={training_versions.get('NumPy')}, "
            f"runtime={np.__version__}."
        )
    trained_joblib = training_versions.get("joblib")
    if trained_joblib and joblib.__version__.split(".")[0] != trained_joblib.split(".")[0]:
        raise RuntimeError(
            f"Version majeure joblib incompatible : entraînement={trained_joblib}, runtime={JOBLIB_VERSION}."
        )

    pipeline = joblib.load(path)
    if not callable(getattr(pipeline, "predict_proba", None)):
        raise TypeError("Le pipeline sauvegardé ne fournit pas predict_proba().")
    saved_features = tuple(getattr(pipeline, "feature_names_in_", ()))
    if saved_features != FEATURES or tuple(manifest.get("features", ())) != FEATURES:
        raise ValueError(f"Schéma du pipeline incompatible : {saved_features}")
    classes = tuple(getattr(pipeline, "classes_", ()))
    if classes != (0, 1):
        raise ValueError(f"Classes du pipeline incompatibles : {classes} (attendu (0, 1)).")
    estimator = pipeline.named_steps.get("classifieur")
    if estimator is None or type(estimator).__name__ != manifest.get("model_name"):
        raise ValueError("Type du modèle chargé différent de celui déclaré dans le manifeste.")
    if estimator.get_params(deep=False) != manifest.get("model_parameters"):
        raise ValueError("Paramètres du modèle différents du manifeste.")

    metrics_path = ROOT / evaluation_files["metrics"]
    predictions_path = ROOT / evaluation_files["predictions"]
    report = pd.read_csv(metrics_path).set_index("modele")
    model_label = manifest.get("report_model_label")
    if model_label not in report.index:
        raise ValueError("Le modèle déclaré est absent du rapport de métriques.")
    reported = report.loc[model_label]
    predictions = pd.read_csv(predictions_path)
    required_prediction_columns = {
        "resultat_tdr_observe", "resultat_tdr_predit_seuil_0_5",
        "probabilite_modele_pour_classe_positive",
    }
    if not required_prediction_columns <= set(predictions.columns):
        raise ValueError("Le rapport de prédictions ne contient pas les colonnes attendues.")

    source = pd.read_csv(source_path)
    tested = source.loc[source["tdr_performed"].eq(1) & source["tdr_result"].notna()].copy()
    x = tested.loc[:, list(FEATURES)]
    y = tested["tdr_result"].astype(int).to_numpy()
    groups = tested["synthetic_cluster_id"]
    split = StratifiedGroupKFold(
        n_splits=int(manifest["evaluation_protocol"]["outer_splits"]),
        shuffle=True,
        random_state=int(manifest["evaluation_protocol"]["random_state"]),
    )
    train_indices, test_indices = next(split.split(x, y, groups=groups))
    x_test, y_test = x.iloc[test_indices], y[test_indices]
    if (
        len(y_test) != int(manifest["test_size"])
        or int(groups.iloc[test_indices].nunique())
        != int(manifest["evaluation_protocol"]["test_group_count"])
        or int(y_test.sum()) != int(manifest["evaluation_protocol"]["test_positive_count"])
        or int(y[train_indices].sum()) != int(manifest["evaluation_protocol"]["train_positive_count"])
        or int(groups.iloc[train_indices].nunique())
        != int(manifest["evaluation_protocol"]["train_group_count"])
    ):
        raise ValueError("Séparation du jeu de test différente du protocole déclaré.")
    proba_matrix = np.asarray(pipeline.predict_proba(x_test), dtype=float)
    if proba_matrix.shape != (len(y_test), 2) or not np.isfinite(proba_matrix).all():
        raise ValueError("Le pipeline a produit une matrice de probabilités invalide sur le test.")
    scores = proba_matrix[:, classes.index(1)]
    if ((scores < 0) | (scores > 1)).any():
        raise ValueError("Le pipeline a produit une probabilité hors de [0, 1].")

    reported_y = predictions["resultat_tdr_observe"].to_numpy(dtype=int)
    reported_scores = predictions["probabilite_modele_pour_classe_positive"].to_numpy(dtype=float)
    reported_classes = predictions["resultat_tdr_predit_seuil_0_5"].to_numpy(dtype=int)
    if len(reported_y) != len(y_test) or not np.allclose(
        np.sort(reported_scores), np.sort(scores), atol=1e-12, rtol=0
    ):
        raise ValueError("Les probabilités du rapport ne correspondent pas au pipeline chargé.")
    if not np.array_equal(reported_classes, (reported_scores >= 0.5).astype(int)):
        raise ValueError("Les classes du rapport ne correspondent pas à son seuil 0,5.")
    # Le notebook exporte les lignes triées par score sans identifiant stable; les égalités
    # sont donc contrôlées comme des groupes, en comparant leurs effectifs et leurs cibles.
    expected_ties = pd.DataFrame({"key": np.round(scores, 12), "y": y_test}).groupby("key").y.agg(["size", "sum"])
    reported_ties = pd.DataFrame({"key": np.round(reported_scores, 12), "y": reported_y}).groupby("key").y.agg(["size", "sum"])
    if not expected_ties.equals(reported_ties):
        raise ValueError("Les cibles associées aux scores du rapport diffèrent du jeu de test.")

    predicted = (scores >= 0.5).astype(int)
    tn, fp, fn, tp = (int(value) for value in confusion_matrix(y_test, predicted, labels=[0, 1]).ravel())
    evaluation = {
        "test_size": len(y_test),
        "test_prevalence": float(y_test.mean()),
        "accuracy": float(accuracy_score(y_test, predicted)),
        "precision": float(precision_score(y_test, predicted, zero_division=0)),
        "recall": float(recall_score(y_test, predicted, zero_division=0)),
        "f1": float(f1_score(y_test, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, scores)),
        "average_precision": float(average_precision_score(y_test, scores)),
        "brier": float(brier_score_loss(y_test, scores)),
        "brier_constant_prevalence": float(brier_score_loss(y_test, np.full(len(y_test), y_test.mean()))),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }
    for metric, value in evaluation.items():
        if metric == "confusion_matrix":
            if value != manifest.get("test_metrics", {}).get(metric):
                raise ValueError("Matrice de confusion différente du manifeste.")
            continue
        expected = manifest.get("test_metrics", {}).get(metric)
        if expected is None:
            raise ValueError(f"Métrique absente du manifeste : {metric}.")
        _same_metric(value, expected, metric)
    for capacity in (5, 10, 20):
        values = _capacity_metrics(y_test, scores, capacity / 100)
        for name, value in values.items():
            metric = f"{name}_at_{capacity}pct"
            evaluation[metric] = value
            _same_metric(value, manifest["test_metrics"][metric], metric)
            report_name = (
                f"reference_aleatoire_{name.removeprefix('random_')}"
                if name.startswith("random_") else name
            )
            report_key = f"test_{report_name}_at_{capacity}pct"
            _same_metric(value, reported[report_key], report_key)
    for metric in ("roc_auc", "average_precision", "precision", "recall", "f1"):
        value = evaluation[metric]
        _same_metric(value, reported[f"test_{metric}"], f"rapport {metric}")
    _same_metric(evaluation["accuracy"], reported["test_accuracy"], "rapport accuracy")
    _same_metric(evaluation["recall"], reported["test_recall"], "rapport recall")
    evaluation["random_recall_at_10pct"] = manifest["test_metrics"]["random_recall_at_10pct"]
    evaluation["random_precision_at_10pct"] = manifest["test_metrics"]["random_precision_at_10pct"]
    return {
        "pipeline": pipeline,
        "artifact_sha256": artifact_hash,
        "manifest": manifest,
        "evaluation": evaluation,
    }


def validate_records(records: pd.DataFrame) -> pd.DataFrame:
    """Valide les colonnes et valeurs sans imputer silencieusement les saisies."""
    if not isinstance(records, pd.DataFrame) or records.empty:
        raise ValueError("Fournissez au moins un enfant dans un tableau.")
    if len(records) > 10_000:
        raise ValueError("Le fichier dépasse la limite de 10 000 lignes.")
    if records.columns.duplicated().any():
        raise ValueError("Le fichier contient des noms de colonnes dupliqués.")
    required = {ID_COLUMN, *FEATURES}
    missing = sorted(required - set(records.columns))
    if missing:
        raise ValueError(f"Colonnes manquantes : {', '.join(missing)}")
    unexpected = sorted(set(records.columns) - required)
    if unexpected:
        raise ValueError(
            "Colonnes inattendues (retirez notamment tout résultat TDR ou champ postérieur au test) : "
            + ", ".join(unexpected)
        )
    frame = records.loc[:, [ID_COLUMN, *FEATURES]].copy()
    frame[ID_COLUMN] = frame[ID_COLUMN].astype("string").str.strip()
    empty_ids = frame[ID_COLUMN].isna() | frame[ID_COLUMN].eq("")
    if empty_ids.any():
        lines = [str(index + 2) for index in np.flatnonzero(empty_ids.to_numpy())]
        raise ValueError(f"Identifiant interne manquant aux lignes CSV : {', '.join(lines)}.")
    unsafe_ids = frame[ID_COLUMN].str.contains(r"[\r\n\t\x00]", regex=True, na=False)
    too_long_ids = frame[ID_COLUMN].str.len() > 80
    if unsafe_ids.any() or too_long_ids.any():
        bad = np.flatnonzero((unsafe_ids | too_long_ids).to_numpy()) + 2
        raise ValueError(f"Identifiant invalide (contrôle ou plus de 80 caractères), ligne(s) : {', '.join(map(str, bad))}.")
    if frame[ID_COLUMN].duplicated().any():
        duplicated = frame[ID_COLUMN].duplicated(keep=False).to_numpy()
        lines = [str(index + 2) for index in np.flatnonzero(duplicated)]
        raise ValueError(f"Identifiants internes dupliqués aux lignes CSV : {', '.join(lines)}.")

    frame["age_months"] = pd.to_numeric(frame["age_months"], errors="coerce")
    invalid_ages = frame["age_months"].isna() | ~frame["age_months"].between(6, 59) | (frame["age_months"] % 1 != 0)
    if invalid_ages.any():
        lines = [str(index + 2) for index in np.flatnonzero(invalid_ages.to_numpy())]
        raise ValueError(f"Âge invalide aux lignes CSV {', '.join(lines)} : entier de 6 à 59 mois attendu.")
    for column in FEATURES:
        if frame[column].isna().any():
            lines = [str(index + 2) for index in np.flatnonzero(frame[column].isna().to_numpy())]
            raise ValueError(f"{column} manquant aux lignes CSV : {', '.join(lines)}.")
    for column, allowed in DOMAINS.items():
        values = set(frame[column].unique())
        invalid = values - allowed
        if invalid:
            bad = frame[column].isin(invalid).to_numpy()
            lines = [str(index + 2) for index in np.flatnonzero(bad)]
            raise ValueError(
                f"Valeurs invalides pour {column} aux lignes CSV {', '.join(lines)} : "
                f"{sorted(map(str, invalid))}"
            )
    for age, group in zip(frame["age_months"], frame["age_group"]):
        if age_group_for_months(age) != group:
            raise ValueError(f"age_group {group!r} incohérent avec l’âge {age:g} mois.")
    if frame["district"].isna().any() or frame["district"].astype(str).str.strip().eq("").any():
        bad = frame["district"].isna() | frame["district"].astype(str).str.strip().eq("")
        lines = [str(index + 2) for index in np.flatnonzero(bad.to_numpy())]
        raise ValueError(f"District manquant aux lignes CSV : {', '.join(lines)}.")
    for index, (region, district) in enumerate(zip(frame["region"], frame["district"])):
        if DISTRICT_REGION.get(district) != region:
            raise ValueError(f"Ligne CSV {index + 2} : district {district!r} incompatible avec la région {region!r}.")
    impossible_bednet = frame["bednet_use"].astype(int) > frame["bednet_available"].astype(int)
    if impossible_bednet.any():
        lines = [str(index + 2) for index in np.flatnonzero(impossible_bednet.to_numpy())]
        raise ValueError(f"bednet_use=1 exige bednet_available=1 (ligne(s) {', '.join(lines)}).")
    return frame


def age_group_for_months(age: float) -> str:
    for lower, upper in ((6, 8), (9, 11), (12, 17), (18, 23), (24, 35), (36, 47), (48, 59)):
        if lower <= age <= upper:
            return f"{lower}-{upper}"
    raise ValueError("L’âge doit être compris entre 6 et 59 mois.")


def rank_records(pipeline, records: pd.DataFrame) -> pd.DataFrame:
    """Calcule les probabilités réelles et un classement stable, sans cible requise."""
    frame = validate_records(records)
    probabilities = np.asarray(pipeline.predict_proba(frame.loc[:, FEATURES]))
    classes = list(pipeline.classes_)
    if probabilities.shape != (len(frame), len(classes)) or 1 not in classes:
        raise ValueError("Sortie de probabilité incompatible avec les classes du modèle.")
    scores = probabilities[:, classes.index(1)]
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Le modèle a produit des probabilités invalides.")
    result = frame.copy()
    result["probability_synthetic_tdr_positive"] = scores
    result = result.sort_values(
        ["probability_synthetic_tdr_positive", ID_COLUMN],
        ascending=[False, True], kind="mergesort",
    ).reset_index(drop=True)
    result.insert(0, "rank", np.arange(1, len(result) + 1))
    return result


def export_ranked_csv(ranked: pd.DataFrame) -> bytes:
    """Encode untrusted IDs safely for spreadsheet applications."""
    output = ranked.copy()
    if ID_COLUMN in output:
        output[ID_COLUMN] = output[ID_COLUMN].astype(str).map(
            lambda value: "'" + value if re.match(r"^[\\s]*[=+@-]", value) else value
        )
    return output.to_csv(index=False).encode("utf-8")


def read_records_csv(payload: bytes) -> pd.DataFrame:
    """Parse un CSV UTF-8 borné, puis applique les validations du modèle."""
    if not payload:
        raise ValueError("Le fichier CSV est vide.")
    if len(payload) > 5 * 1024 * 1024:
        raise ValueError("Le fichier dépasse la limite de 5 Mio.")
    try:
        header = next(csv.reader(io.StringIO(payload.decode("utf-8-sig"))))
    except (UnicodeDecodeError, StopIteration) as error:
        raise ValueError("Le CSV doit contenir un en-tête UTF-8 non vide.") from error
    normalized_header = [column.strip() for column in header]
    if len(set(normalized_header)) != len(normalized_header):
        raise ValueError("L’en-tête contient des colonnes dupliquées.")
    if any(not column for column in normalized_header):
        raise ValueError("L’en-tête contient un nom de colonne vide.")
    try:
        frame = pd.read_csv(io.BytesIO(payload), encoding="utf-8-sig", on_bad_lines="error")
    except (UnicodeDecodeError, pd.errors.ParserError) as error:
        raise ValueError(f"CSV illisible ou malformé : {error}") from error
    if len(frame) > 10_000:
        raise ValueError("Le fichier dépasse la limite de 10 000 lignes.")
    frame.columns = normalized_header
    return validate_records(frame)


def global_importance(pipeline) -> pd.DataFrame:
    """Renvoie l’importance globale de la forêt; elle n’est ni causale ni individuelle."""
    classifier = pipeline.named_steps.get("classifieur")
    preprocessor = pipeline.named_steps.get("pretraitement")
    if classifier is None or preprocessor is None or not hasattr(classifier, "feature_importances_"):
        return pd.DataFrame(columns=["feature", "importance"])
    names = preprocessor.get_feature_names_out()
    values = classifier.feature_importances_
    return pd.DataFrame({"feature": names, "importance": values}).sort_values(
        "importance", ascending=False, ignore_index=True
    )
