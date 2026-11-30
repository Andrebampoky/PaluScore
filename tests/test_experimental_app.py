import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from paluscore_experimental import (
    FEATURES,
    ID_COLUMN,
    bundle_cache_key,
    export_ranked_csv,
    load_pipeline,
    load_verified_bundle,
    rank_records,
    read_records_csv,
    validate_records,
)

APP_PATH = Path(__file__).resolve().parents[1] / "app_experimental.py"


def sample_records():
    return pd.DataFrame([
        {
            ID_COLUMN: "ENF-002", "age_months": 24, "sex": "Féminin",
            "residence_type": "Rural", "region": "Kolda", "district": "Kolda",
            "age_group": "24-35",
            "recent_fever": 1, "bednet_available": 1, "bednet_use": 1,
        },
        {
            ID_COLUMN: "ENF-001", "age_months": 36, "sex": "Masculin",
            "residence_type": "Urbain", "region": "Tambacounda", "district": "Bakel",
            "age_group": "36-47",
            "recent_fever": 1, "bednet_available": 1, "bednet_use": 0,
        },
    ])


class ExperimentalInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline, cls.digest = load_pipeline()

    def test_streamlit_app_runs_and_individual_form_uses_loaded_model(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
        self.assertFalse(app.exception)
        app.radio[0].set_value("Calculer un score").run()
        app.text_input[0].set_value("ENF-TEST-1")
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe[-1].value), 1)
        self.assertIn("Télécharger le classement complet (CSV)", [button.label for button in app.get("download_button")])
        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertRegex(metrics["Score expérimental"], r"^\d+(?:\.\d+)?%$")
        self.assertEqual(metrics["Rang dans la session"], "1 / 1")

    def test_csv_import_queue_capacities_and_evaluation_render(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
        navigation = next(radio for radio in app.radio if radio.label == "Navigation")
        navigation.set_value("Importer des données").run()

        payload = (
            Path(__file__).resolve().parents[1]
            / "data/synthetic/exemple_import_paluscore.csv"
        ).read_bytes()
        app.file_uploader[0].set_value(
            ("exemple_import_paluscore.csv", payload, "text/csv")
        ).run()
        next(
            button for button in app.button
            if button.label == "Valider, calculer et ajouter à la file"
        ).click().run()

        self.assertFalse(app.exception)
        self.assertTrue(any("20 lignes valides" in message.value for message in app.success))
        self.assertEqual(len(app.dataframe[-1].value), 20)
        download_labels = [button.label for button in app.get("download_button")]
        self.assertIn("Télécharger le classement complet (CSV)", download_labels)

        navigation = next(radio for radio in app.radio if radio.label == "Navigation")
        navigation.set_value("File d’attente").run()
        capacity = next(
            radio for radio in app.radio
            if radio.label == "Capacité théorique de dépistage"
        )
        for percentage, selected in ((5, 1), (10, 2), (20, 4)):
            capacity.set_value(percentage).run()
            metrics = {metric.label: metric.value for metric in app.metric}
            self.assertEqual(metrics["Enfants analysés"], "20")
            self.assertEqual(metrics["Dans la sélection"], str(selected))
            self.assertEqual(metrics["Hors sélection"], str(20 - selected))

        navigation = next(radio for radio in app.radio if radio.label == "Navigation")
        navigation.set_value("Évaluation scientifique").run()
        self.assertFalse(app.exception)
        self.assertIn("ROC-AUC", [metric.label for metric in app.metric])
        self.assertIn("Recall@10 %", [metric.label for metric in app.metric])

    def test_invalid_csv_is_rejected_in_ui_without_adding_records(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
        next(radio for radio in app.radio if radio.label == "Navigation").set_value(
            "Importer des données"
        ).run()
        app.file_uploader[0].set_value(
            ("invalid.csv", b"wrong,header\nx,y\n", "text/csv")
        ).run()
        next(
            button for button in app.button
            if button.label == "Valider, calculer et ajouter à la file"
        ).click().run()

        self.assertFalse(app.exception)
        self.assertTrue(any("Fichier refusé" in message.value for message in app.error))
        self.assertFalse(app.success)
        next(radio for radio in app.radio if radio.label == "Navigation").set_value(
            "File d’attente"
        ).run()
        self.assertTrue(
            any("La file est vide" in message.value for message in app.info)
        )

    def test_navigation_exposes_five_product_spaces(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
        self.assertEqual(len(app.radio[0].options), 5)
        app.radio[0].set_value("Évaluation scientifique").run()
        self.assertFalse(app.exception)
        self.assertIn("Average Precision", [metric.label for metric in app.metric])

    def test_home_shortcut_and_csv_page_are_connected(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
        app.button[0].click().run()
        self.assertEqual(app.radio[0].value, "Calculer un score")
        app.radio[0].set_value("Importer des données").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get("file_uploader")), 1)

    def test_loads_canonical_saved_pipeline_and_predicts_probabilities(self):
        self.assertEqual(len(self.digest), 64)
        self.assertEqual(tuple(self.pipeline.feature_names_in_), FEATURES)
        result = rank_records(self.pipeline, sample_records())
        self.assertEqual(set(result["rank"]), {1, 2})
        self.assertTrue(result["probability_synthetic_tdr_positive"].between(0, 1).all())
        self.assertTrue(result["probability_synthetic_tdr_positive"].is_monotonic_decreasing)

    def test_bundle_manifest_metrics_and_live_holdout_are_bound_together(self):
        bundle = load_verified_bundle()
        self.assertEqual(bundle["manifest"]["model_type"], "sklearn.ensemble.RandomForestClassifier")
        self.assertAlmostEqual(bundle["evaluation"]["roc_auc"], 0.49189814814814814)
        self.assertAlmostEqual(bundle["evaluation"]["recall_at_10pct"], 0.0625)
        self.assertAlmostEqual(bundle["evaluation"]["random_recall_at_10pct"], 0.10063897763578275)
        self.assertEqual(len(bundle_cache_key()), 6)

    def test_bundle_rejects_bad_artifact_hash_version_and_report_hash(self):
        original = json.loads((Path(__file__).resolve().parents[1] / "models/synthetic/manifest_paluscore_signal_faible.json").read_text())
        cases = [
            ("artifact_sha256", "0" * 64, "Empreinte SHA-256 du modèle"),
            ("training_environment", {**original["training_environment"], "scikit-learn": "0.0"}, "Version scikit-learn incompatible"),
            ("training_environment", {**original["training_environment"], "Python": "9.1.0"}, "Version Python incompatible"),
            ("model_parameters", {**original["model_parameters"], "n_estimators": 3}, "Paramètres du modèle"),
            ("features", list(reversed(original["features"])), "Schéma du pipeline incompatible"),
            ("metrics_sha256", "0" * 64, "Empreinte du rapport d’évaluation"),
        ]
        for key, value, message in cases:
            with self.subTest(key=key), tempfile.TemporaryDirectory() as directory:
                changed = dict(original)
                changed[key] = value
                manifest_path = Path(directory) / "manifest.json"
                manifest_path.write_text(json.dumps(changed), encoding="utf-8")
                with self.assertRaisesRegex((ValueError, RuntimeError), message):
                    load_verified_bundle(manifest_path=manifest_path)

    def test_rejects_missing_columns_nulls_invalid_age_and_duplicate_ids(self):
        with self.assertRaisesRegex(ValueError, "Colonnes manquantes"):
            validate_records(sample_records().drop(columns=[FEATURES[0]]))
        nulls = sample_records()
        nulls.loc[0, "recent_fever"] = None
        with self.assertRaisesRegex(ValueError, "recent_fever manquant"):
            rank_records(self.pipeline, nulls)
        age = sample_records()
        age.loc[0, "age_months"] = 5
        with self.assertRaisesRegex(ValueError, "6 à 59"):
            rank_records(self.pipeline, age)
        duplicate = sample_records()
        duplicate.loc[1, ID_COLUMN] = duplicate.loc[0, ID_COLUMN]
        with self.assertRaisesRegex(ValueError, "dupliqués"):
            rank_records(self.pipeline, duplicate)

    def test_rejects_inconsistent_region_district_and_bednet_values(self):
        with self.assertRaisesRegex(ValueError, "incompatible"):
            validate_records(sample_records().assign(district="Kolda", region="Tambacounda"))
        with self.assertRaisesRegex(ValueError, "bednet_use=1 exige"):
            validate_records(sample_records().assign(bednet_available=0, bednet_use=1))
        with self.assertRaisesRegex(ValueError, "postérieur au test"):
            validate_records(sample_records().assign(tdr_result=0))

    def test_rejects_non_finite_pipeline_probabilities(self):
        class InvalidPipeline:
            classes_ = [0, 1]

            def predict_proba(self, data):
                return [[float("nan"), float("nan")] for _ in range(len(data))]

        with self.assertRaisesRegex(ValueError, "probabilités invalides"):
            rank_records(InvalidPipeline(), sample_records())

    def test_csv_batch_parser_rejects_malformed_headers_and_returns_valid_rows(self):
        source = sample_records()
        payload = source.to_csv(index=False).encode("utf-8")
        parsed = read_records_csv(payload)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(list(parsed.columns), [ID_COLUMN, *FEATURES])
        with self.assertRaisesRegex(ValueError, "dupliquées"):
            read_records_csv(b"child_id,child_id\nA,B\n")
        with self.assertRaisesRegex(ValueError, "postérieur au test"):
            read_records_csv(source.assign(tdr_result=0).to_csv(index=False).encode("utf-8"))
        with self.assertRaisesRegex(ValueError, "UTF-8"):
            read_records_csv(b"\xff\xfe")

    def test_csv_export_neutralizes_spreadsheet_formula_identifiers(self):
        ranked = pd.DataFrame({ID_COLUMN: ["=1+1", "ENF-001"], "rank": [1, 2]})
        exported = export_ranked_csv(ranked).decode("utf-8")
        self.assertIn("'=1+1", exported)
        self.assertIn("ENF-001", exported)

    def test_identical_scores_have_deterministic_identifier_tiebreak(self):
        records = sample_records().iloc[[0]].copy()
        second = records.copy()
        second[ID_COLUMN] = "ENF-000"
        records[ID_COLUMN] = "ENF-999"
        combined = pd.concat([records, second], ignore_index=True)
        ranked = rank_records(self.pipeline, combined)
        if ranked["probability_synthetic_tdr_positive"].nunique() == 1:
            self.assertEqual(ranked.iloc[0][ID_COLUMN], "ENF-000")


if __name__ == "__main__":
    unittest.main()
