from pathlib import Path
import tarfile

root = Path(
    r"<STORAGE_ROOT>\scratch\graph_kbe_history_retrain"
    r"\tune_d1120_lr1e3_cos200_plateau"
)
out = Path(r"<HOME>\AppData\Local\Temp\gkbe_hist_jsonl.tar")
with tarfile.open(out, "w") as tar:
    for candidate in ("G1_KBE_01", "G0_ENDPOINT"):
        for seed in (2026109001, 2026109002, 2026109003):
            for name in ("step_history.jsonl", "epoch_history.jsonl"):
                path = root / candidate / f"seed={seed}" / name
                if not path.is_file():
                    raise FileNotFoundError(path)
                tar.add(path, arcname=f"{candidate}/seed={seed}/{name}")
print(out)
print(out.stat().st_size)
