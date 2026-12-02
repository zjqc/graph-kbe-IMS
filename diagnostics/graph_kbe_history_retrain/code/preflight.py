from pathlib import Path
import hashlib
import os
import sys

recovery = Path(r"<SOURCE_ROOT>\g3r2_recovery")
sys.path.insert(0, str(recovery))
print("cwd_ok", recovery.is_dir())
print("src_init", (recovery / "src" / "__init__.py").exists())
print("script", Path(r"<STORAGE_ROOT>\scratch\graph_kbe_history_retrain\code\graph_kbe_history_retrain.py").exists())

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

sel = recovery / r"artifacts\runs\main\full_state_graph_kbe\development\model_selection\sha256_manifest.json"
man = recovery / r"artifacts\runs\main\full_state_graph_kbe\development\materialized_v3\dataset_manifest.json"
print("selection_sha", sha(sel))
print("dataset_manifest_sha", sha(man))
print("import_src")
import src.full_state_graph_kbe  # noqa: F401
print("import_ok")
