
import hashlib
from pathlib import Path
p = Path(r"<SOURCE_ROOT>\g3r2_recovery\artifacts\runs\main\full_state_graph_kbe\development")
def sha(f):
    h = hashlib.sha256()
    h.update(f.read_bytes())
    return h.hexdigest()
print("selection", sha(p / "model_selection" / "sha256_manifest.json"))
print("dataset_manifest", sha(p / "materialized_v3" / "dataset_manifest.json"))
