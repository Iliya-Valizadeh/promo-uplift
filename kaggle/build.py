"""Pack the study into one private Kaggle script. python kaggle/build.py choose|final"""

import json
import sys
from pathlib import Path

step = sys.argv[1]
root = Path(__file__).resolve().parents[1]
files = {p.relative_to(root).as_posix(): p.read_text(encoding="utf-8") for p in sorted((root / "uplift").glob("*.py"))}
if step == "final":
    files["reports/choose.json"] = (root / "reports/choose.json").read_text(encoding="utf-8")
code = f"""import pathlib, subprocess, sys
for name, text in {files!r}.items():
    p = pathlib.Path(name); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mlflow-skinny"], check=False)
subprocess.run([sys.executable, "-m", "uplift.study", "{step}", "--data", "/tmp/data"], check=True)
"""
out = root / "kaggle" / step
out.mkdir(exist_ok=True)
(out / "run.py").write_text(code, encoding="utf-8")
meta = {
    "id": f"iliyavalizadeh/promo-uplift-{step}", "title": f"promo-uplift-{step}", "code_file": "run.py",
    "language": "python", "kernel_type": "script", "is_private": True, "enable_internet": True, "enable_gpu": False,
}  # fmt: skip
(out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
print(out)
