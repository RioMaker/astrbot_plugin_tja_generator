"""Offline-only bridge to the trusted Taiko Trace v2 and v3 chart predictors."""

import hashlib
import io
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

SHA256 = {
    "v2": "14aa800b2131398af90f80cef227567ebc6dc256f3fc050e22ebef3813e71f79",
    "v3": "6bb4495cb9d511deca29c6b5c973280b7178661769d6289d227eb3274f893654",
}


class Rating:
    def __init__(self, root: Path, versions=("v2", "v3")):
        sys.path.insert(0, str(root))
        import joblib
        from taiko_model.feature_profiles import feature_family_profile
        from taiko_model.parsers import get_parser
        from taiko_model.parsers.v5 import upgrade_features

        self.parse = get_parser(4)[1]
        self.upgrade = upgrade_features
        self.profile = feature_family_profile
        self.bundles = {}
        for version in versions:
            folder = root / "ml/artifacts"
            if version == "v3":
                folder /= "parser-v5"
            raw = (folder / f"feature-profile-model.{version}.joblib").read_bytes()
            if hashlib.sha256(raw).hexdigest() != SHA256[version]:
                raise ValueError("Unrecognized rating model")
            bundle = joblib.load(io.BytesIO(raw))
            if bundle["modelVersion"] != version or bundle["parserVersion"] != (
                4 if version == "v2" else 5
            ):
                raise ValueError("Rating parser mismatch")
            estimator = bundle["models"]["constant"]
            estimator.model.n_jobs = 1
            self.bundles[version] = bundle

    def read(self, result):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "candidate.tja"
            path.write_text(result["tja"], encoding="utf-8")
            (chart,) = self.parse(path, path.parent)
        if chart.total_notes != result["hits"]:
            raise ValueError("Generated TJA did not round-trip")
        return chart

    def vector(self, chart, version, *, level=None):
        bundle = self.bundles[version]
        features = chart.features if version == "v2" else self.upgrade(chart.features)
        row = dict(
            features,
            star_level=float(chart.level if level is None else level),
            course_is_edit=float(chart.course == "edit"),
        )
        scores = self.profile(row, bundle["familyWeights"])["scores"]
        return [scores[name] for name in bundle["familyOrder"]] + [
            float(row[name]) for name in bundle["rawFeatureNames"]
        ]

    def predict(self, version, rows):
        matrix = np.asarray(rows, np.float64)
        if not np.isfinite(matrix).all():
            raise ValueError("Non-finite chart features")
        values = self.bundles[version]["models"]["constant"].predict(matrix)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite chart rating")
        return np.clip(values, 1.0, 11.6).round(4)
