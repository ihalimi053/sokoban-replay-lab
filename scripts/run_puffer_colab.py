"""One bounded free Colab CPU job. Run after stage_puffer.py, with a fresh result path."""

import hashlib
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

out = Path(sys.argv[1])
out.mkdir(parents=True)
bundle = Path("data/generated/puffer-v1/job.zip")
digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
session = "sokoban-puffer-" + digest[:12]
remote = out / "remote.py.txt"
remote.write_text(f"""import hashlib, os, subprocess, sys, zipfile, shutil
from pathlib import Path
p=Path('/content/job.zip')
assert hashlib.sha256(p.read_bytes()).hexdigest()=='{digest}'
root=Path('/content/puffer')
root.mkdir()
zipfile.ZipFile(p).extractall(root)
worker=subprocess.run([sys.executable,'job.py'],cwd=root,
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),timeout=600,check=True,
    stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
(root/'out'/'worker.log').write_bytes(worker.stdout)
z=Path(shutil.make_archive('/content/trained','zip',root/'out'))
print('RETURN_SHA256',hashlib.sha256(z.read_bytes()).hexdigest())
""")


def run(name, *args, timeout=120):
    cmd = ["colab", *args]
    with (out / f"{name}.log").open("w") as log:
        try:
            code = subprocess.run(
                cmd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout
            ).returncode
        except subprocess.TimeoutExpired:
            code = 124
    with (out / "commands.jsonl").open("a") as f:
        print(json.dumps(dict(command=cmd, exit_code=code, bundle=digest)), file=f)
    print(name, code, flush=True)
    if code:
        raise RuntimeError(name)
    return (out / f"{name}.log").read_text()


if "No active sessions found on server" not in run("before", "sessions"):
    raise RuntimeError("Existing runtime")
if "Current balance: 0.00 compute units" not in run("usage", "usage"):
    raise RuntimeError("Check billing")
try:
    run("allocate", "new", "-s", session, timeout=180)
    run("upload", "upload", "-s", session, str(bundle), "/content/job.zip")
    output = run("train", "exec", "-s", session, "-f", str(remote), "--timeout", "720", timeout=780)
    target = out / "trained.zip"
    run("download", "download", "-s", session, "/content/trained.zip", str(target))
    if re.findall(r"RETURN_SHA256\s+([0-9a-f]{64})", output) != [
        hashlib.sha256(target.read_bytes()).hexdigest()
    ]:
        raise ValueError("Return integrity")
    zipfile.ZipFile(target).extractall(out / "out")
finally:
    try:
        run("stop", "stop", "-s", session)
    finally:
        if "No active sessions found on server" not in run("after", "sessions"):
            raise RuntimeError("Check server for orphan runtime")
