from datetime import datetime
from pathlib import Path
import subprocess
import sys

base = Path(__file__).resolve().parent
interpreter = base / ".revision-env" / "Scripts" / "python.exe"
with (base / "revision_r1_run01.log").open("a", encoding="utf-8", buffering=1) as log:
    for phase, arguments in [
        ("Installing dependencies", ["-m", "pip", "install", "--disable-pip-version-check", "--timeout", "90", "--retries", "3", "torch", "numpy", "scikit-learn"]),
        ("Running descriptor experiment", ["reviewer1_descriptors.py", "--out", "revision_r1_run01", "--threads", "8"]),
    ]:
        print(datetime.now(), phase, file=log, flush=True)
        result = subprocess.run([str(interpreter), "-u", *arguments], cwd=base, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            print(datetime.now(), phase, "FAILED, exit code", result.returncode, file=log)
            sys.exit(result.returncode)
    print(datetime.now(), "Experiment completed", file=log)
