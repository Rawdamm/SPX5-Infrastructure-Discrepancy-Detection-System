import os
import sys
import tempfile
from unittest.mock import MagicMock

# train_classifier.py calls os.makedirs(MODELS_DIR) at import time
_tmp = tempfile.mkdtemp()
os.environ.setdefault("DATA_DIR", _tmp)
os.environ.setdefault("MODELS_DIR", _tmp)

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "..", "airflow", "dags"))
sys.path.insert(0, os.path.join(_HERE, "..", "ml"))

# Stub Airflow so the DAG file can be imported without Airflow installed
for _mod in [
    "airflow",
    "airflow.decorators",
    "airflow.operators",
    "airflow.operators.python",
    "airflow.providers",
    "airflow.providers.postgres",
    "airflow.providers.postgres.hooks",
    "airflow.providers.postgres.hooks.postgres",
    "airflow.sensors",
    "airflow.sensors.python",
    "airflow.utils",
    "airflow.utils.dates",
]:
    sys.modules.setdefault(_mod, MagicMock())
