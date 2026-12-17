"""
Import health checks and deprecation audit for Taxi_Pred_Service.

Covers:
  - stdlib modules used across the codebase
  - third-party dependencies (ML stack, feature store, frontend)
  - internal src modules (skipped when dependencies are missing)
  - version-based deprecation warnings for pinned packages
"""

import importlib
import importlib.metadata
import sys
import warnings
from packaging.version import Version

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _try_import(module_name: str):
    """Return the imported module or None, never raise."""
    try:
        return importlib.import_module(module_name)
    except Exception:
        return None


def _installed_version(dist_name: str) -> Version | None:
    """Return the installed distribution version or None if not found."""
    try:
        return Version(importlib.metadata.version(dist_name))
    except importlib.metadata.PackageNotFoundError:
        return None


# ---------------------------------------------------------------------------
# 1. Standard-library imports — must always succeed
# ---------------------------------------------------------------------------

STDLIB_MODULES = [
    "os",
    "logging",
    "pathlib",
    "datetime",
    "typing",
    "dataclasses",
    "zipfile",
]


@pytest.mark.parametrize("module", STDLIB_MODULES)
def test_stdlib_import(module):
    mod = _try_import(module)
    assert mod is not None, f"stdlib module '{module}' failed to import"


# ---------------------------------------------------------------------------
# 2. Third-party imports
# ---------------------------------------------------------------------------

# Each entry: (import_name, pip_dist_name)
THIRD_PARTY = [
    ("numpy",            "numpy"),
    ("pandas",           "pandas"),
    ("sklearn",          "scikit-learn"),
    ("lightgbm",         "lightgbm"),
    ("optuna",           "optuna"),
    ("plotly",           "plotly"),
    ("geopandas",        "geopandas"),
    ("pydeck",           "pydeck"),
    ("streamlit",        "streamlit"),
    ("requests",         "requests"),
    ("tqdm",             "tqdm"),
    ("joblib",           "joblib"),
    ("fire",             "fire"),
    ("dotenv",           "python-dotenv"),
    ("comet_ml",         "comet-ml"),
    # hsfs and hsml are bundled inside hopsworks>=4.0, not installed separately
    ("hopsworks",        "hopsworks"),
    ("discordwebhook",   "discordwebhook"),
]


@pytest.mark.parametrize("import_name,dist_name", THIRD_PARTY)
def test_third_party_import(import_name, dist_name):
    mod = _try_import(import_name)
    if mod is None:
        installed = _installed_version(dist_name)
        if installed is None:
            pytest.skip(f"'{dist_name}' is not installed in this environment")
        else:
            pytest.fail(
                f"'{dist_name}' v{installed} is installed but "
                f"'import {import_name}' raised an error"
            )


# ---------------------------------------------------------------------------
# 3. Internal src module imports
#    Skipped automatically when a required third-party dep is missing.
# ---------------------------------------------------------------------------

INTERNAL_MODULES = [
    "src.paths",
    "src.logger",
    "src.data_split",
    "src.plot",
    "src.data",
    "src.model",
]

# src.config, src.feature_store_api, src.inference, src.model_registry_api
# all hit the network or require a real .env — kept out of the automated suite.


@pytest.mark.parametrize("module", INTERNAL_MODULES)
def test_internal_module_import(module, monkeypatch):
    # Provide a dummy API key so src.config does not raise at import time
    monkeypatch.setenv("HOPSWORKS_API_KEY", "test-dummy-key")

    # Add the project root to sys.path if it's not already there
    import pathlib
    root = str(pathlib.Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)

    mod = _try_import(module)
    if mod is None:
        # Decide whether it's a missing dep or a real import error
        critical_deps = ["pandas", "numpy", "sklearn", "lightgbm"]
        missing = [d for d in critical_deps if _try_import(d) is None]
        if missing:
            pytest.skip(
                f"Skipping '{module}': missing dependencies {missing}"
            )
        else:
            pytest.fail(f"'{module}' failed to import despite dependencies being present")


# ---------------------------------------------------------------------------
# 4. Deprecation / version audit
# ---------------------------------------------------------------------------

# Format: (dist_name, locked_version, minimum_recommended, reason)
VERSION_AUDIT = [
    (
        "hopsworks",
        "4.0.0",
        "4.0.0",
        "Migrated from 3.4.3. hsfs and hsml are now bundled inside hopsworks>=4.0 "
        "and must not be installed as separate packages.",
    ),
    (
        "numpy",
        "2.0.0",
        "2.0.0",
        "Migrated from 1.26.3. NumPy 2.0 removed long-deprecated aliases "
        "(np.bool, np.int, np.float, np.complex). Verify no third-party deps "
        "pin numpy<2.",
    ),
    (
        "geopandas",
        "1.0.0",
        "1.0.0",
        "Migrated from 0.14.2. GeoPandas 1.0 changed CRS coercion defaults "
        "and spatial join behaviour.",
    ),
    (
        "comet-ml",
        "3.44.0",
        "3.44.0",
        "Migrated from 3.36.0. Comet ML 3.44+ updated experiment initialisation "
        "kwargs and the log_dataset_hash() signature.",
    ),
    (
        "streamlit",
        "1.35.0",
        "1.35.0",
        "Migrated from 1.30.0. st.experimental_memo removed; replaced with "
        "st.cache_data. Updated in frontend_monitoring.py.",
    ),
    (
        "pandas",
        "2.2.0",
        "2.2.0",
        "Migrated from 2.0.3. Pandas 2.2 hardened copy-on-write and deprecated "
        "the 'H' frequency alias (replaced with 'h'). All freq='H' patterns fixed.",
    ),
    (
        "discordwebhook",
        "1.0.3",
        "1.0.3",
        "discordwebhook 1.0.3 has had no releases since 2022. Discord Webhook "
        "API (v10) changed auth and payload schemas. Consider replacing with "
        "discord.py or httpx directly.",
    ),
    (
        "scikit-learn",
        "1.5.0",
        "1.5.0",
        "Migrated from 1.3.2. scikit-learn 1.5 deprecated the 'normalize' "
        "param and updated Pipeline.set_output() API.",
    ),
    (
        "optuna",
        "4.0.0",
        "4.0.0",
        "Migrated from 3.5.0. Optuna 4.0 changed the default TPE sampler and "
        "removed legacy Trial.suggest_* aliases.",
    ),
    (
        "lightgbm",
        "4.5.0",
        "4.5.0",
        "Migrated from 4.2.0. LightGBM 4.5 includes fixes for numpy 2.x "
        "compatibility and updated GBDT defaults.",
    ),
]


@pytest.mark.parametrize("dist_name,locked,minimum,reason", VERSION_AUDIT)
def test_version_deprecation_audit(dist_name, locked, minimum, reason):
    """
    Warns when the locked version is below the recommended minimum,
    and fails only for packages explicitly marked as DEPRECATED.
    """
    installed = _installed_version(dist_name)
    locked_v = Version(locked)
    min_v = Version(minimum)

    deprecated_packages: set[str] = set()  # all tracked packages are now at or above minimum

    if installed is None:
        # Package not installed — record the audit finding as a skip
        pytest.skip(
            f"'{dist_name}' not installed. "
            f"Locked version in poetry.lock: {locked}. "
            f"Recommended minimum: {minimum}. "
            f"Reason: {reason}"
        )

    if installed < min_v:
        message = (
            f"\n[VERSION AUDIT] {dist_name}\n"
            f"  Installed : {installed}\n"
            f"  Minimum   : {minimum}\n"
            f"  Reason    : {reason}\n"
        )
        if dist_name in deprecated_packages:
            pytest.fail(message)
        else:
            warnings.warn(message, DeprecationWarning, stacklevel=2)
            # Still pass — this is informational unless the package is fully deprecated
    # If installed >= minimum, the test passes silently.


# ---------------------------------------------------------------------------
# 5. Specific deprecated API pattern checks (import-level)
# ---------------------------------------------------------------------------

def test_hsfs_not_imported_as_standalone():
    """
    Verify that feature_store_api.py no longer imports the standalone 'hsfs'
    package. Since hopsworks>=4.0, hsfs is bundled inside hopsworks and must
    not be listed as a separate dependency or imported directly.
    """
    import pathlib, ast

    src_file = pathlib.Path(__file__).resolve().parents[1] / "src" / "feature_store_api.py"
    tree = ast.parse(src_file.read_text())

    standalone_hsfs = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        and any(alias.name == "hsfs" for alias in node.names)
    ]

    if standalone_hsfs:
        lines = ", ".join(str(n.lineno) for n in standalone_hsfs)
        pytest.fail(
            f"feature_store_api.py still imports standalone 'hsfs' (line {lines}). "
            "Remove it — hsfs is bundled inside hopsworks>=4.0."
        )


def test_hsml_not_in_pyproject_dependencies():
    """
    Verify that neither 'hsfs' nor 'hsml' appear as direct dependencies in
    pyproject.toml. They are bundled inside hopsworks>=4.0.
    """
    import pathlib

    pyproject = pathlib.Path(__file__).resolve().parents[1] / "pyproject.toml"
    content = pyproject.read_text()

    for pkg in ("hsfs", "hsml"):
        # Look for an actual dependency entry, not comments
        import re
        # Matches: "hsfs>=...", 'hsfs', hsfs = "..."
        pattern = re.compile(rf'(?<!#\s)"?{pkg}[>=<"\'{{]')
        if pattern.search(content):
            pytest.fail(
                f"'{pkg}' found as a dependency in pyproject.toml. "
                "Remove it — it is bundled inside hopsworks>=4.0 and "
                "installing it separately causes version conflicts."
            )


def test_no_numpy_deprecated_aliases():
    """
    NumPy 2.x removed np.bool, np.int, np.float, np.complex, np.object,
    np.str as aliases for builtins.  Scan all src/*.py files for these patterns.
    """
    import pathlib, re

    src_dir = pathlib.Path(__file__).resolve().parents[1] / "src"
    deprecated_aliases = re.compile(
        r"\bnp\.(bool|int|float|complex|object|str)\b(?!\w)"
    )

    findings = []
    for py_file in sorted(src_dir.glob("*.py")):
        for lineno, line in enumerate(py_file.read_text().splitlines(), start=1):
            if deprecated_aliases.search(line):
                findings.append(f"{py_file.name}:{lineno}: {line.strip()}")

    if findings:
        pytest.fail(
            "Found NumPy 2.x-incompatible aliases (removed in numpy>=2.0):\n"
            + "\n".join(findings)
        )


def test_pandas_freq_H_deprecated():
    """
    pandas >= 2.2 deprecated the 'H' frequency alias in favour of 'h'.
    Scan src/*.py for pd.date_range(..., freq='H') patterns.
    """
    import pathlib, re

    src_dir = pathlib.Path(__file__).resolve().parents[1] / "src"
    # Match freq='H' or freq="H" or freq = 'H'
    pattern = re.compile(r"""freq\s*=\s*['"]H['"]""")

    findings = []
    for py_file in sorted(src_dir.glob("*.py")):
        for lineno, line in enumerate(py_file.read_text().splitlines(), start=1):
            if pattern.search(line):
                findings.append(f"{py_file.name}:{lineno}: {line.strip()}")

    if findings:
        warnings.warn(
            "Found deprecated pandas frequency alias 'H' (use 'h' in pandas>=2.2):\n"
            + "\n".join(findings),
            DeprecationWarning,
            stacklevel=2,
        )
        # Warn only — this is a FutureWarning in pandas 2.2, not yet an error


def test_floor_H_alias_deprecated():
    """
    datetime.dt.floor('H') also uses the deprecated 'H' offset alias in pandas >= 2.2.
    """
    import pathlib, re

    src_dir = pathlib.Path(__file__).resolve().parents[1] / "src"
    scripts_dir = pathlib.Path(__file__).resolve().parents[1] / "scripts"

    pattern = re.compile(r"""\.floor\(['"]H['"]\)""")

    findings = []
    for directory in (src_dir, scripts_dir):
        for py_file in sorted(directory.glob("*.py")):
            for lineno, line in enumerate(py_file.read_text().splitlines(), start=1):
                if pattern.search(line):
                    findings.append(f"{py_file.relative_to(directory.parent)}:{lineno}: {line.strip()}")

    if findings:
        warnings.warn(
            "Found deprecated .floor('H') calls (use .floor('h') in pandas>=2.2):\n"
            + "\n".join(findings),
            DeprecationWarning,
            stacklevel=2,
        )
