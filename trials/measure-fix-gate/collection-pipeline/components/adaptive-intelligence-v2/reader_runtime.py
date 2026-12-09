"""Resolve the launch path, never the venv executable's symlink target."""
import json, os, subprocess
from pathlib import Path
from hashlib import sha256
from intelligence import digest, write

PROBE = r"""
import json, sys
from importlib import metadata as m, util
versions={}
for package in ('paddleocr','paddlepaddle','paddlepaddle-gpu','paddlex'):
    try: versions[package]=m.version(package)
    except m.PackageNotFoundError: pass
print(json.dumps({'executable':sys.executable,'prefix':sys.prefix,
                  'base_prefix':sys.base_prefix,'python':sys.version,
                  'packages':versions,'paddle_importable':util.find_spec('paddle') is not None,
                  'paddleocr_importable':util.find_spec('paddleocr') is not None}))
"""

def launch_path(executable):
    # abspath preserves venv/bin/python symlink; resolve()/realpath do NOT.
    path=Path(os.path.abspath(os.path.expanduser(os.fspath(executable))))
    if not path.is_file() or not os.access(path,os.X_OK):
        raise ValueError(f"OCR Python is not executable: {path}")
    return path

def probe_runtime(executable):
    path=launch_path(executable)
    p=subprocess.run([str(path),'-c',PROBE],capture_output=True,text=True,timeout=30)
    if p.returncode:
        raise RuntimeError(f"OCR Python preflight failed ({path}): {p.stderr[-700:]}")
    try: result=json.loads(p.stdout)
    except ValueError as e: raise RuntimeError(f"Invalid runtime probe from {path}") from e
    # Metadata plus import discovery. Real inference is separately tested.
    versions=result['packages']
    if ('paddleocr' not in versions or
        not ({'paddlepaddle','paddlepaddle-gpu'} & versions.keys()) or
        not result['paddle_importable'] or not result['paddleocr_importable']):
        raise RuntimeError(f"PaddleOCR environment incomplete: executable={result['executable']}, prefix={result['prefix']}, packages={versions}")
    if (path.parent.parent/'pyvenv.cfg').is_file() and Path(result['prefix']).resolve()!=path.parent.parent.resolve():
        raise RuntimeError(f"Python launched outside requested virtual environment: {result}")
    return result

def fingerprint_model(model_dir):
    root=Path(model_dir).resolve()
    if not root.is_dir():raise ValueError(f"Existing local model directory required: {root}")
    files={str(p.relative_to(root)):digest(p) for p in sorted(root.rglob('*')) if p.is_file()}
    if not files:raise ValueError("Empty model directory")
    return sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()

def paddle_preflight(args):
    launch=launch_path(args.secondary_python)
    runtime=probe_runtime(launch)
    return {'launch_path':str(launch),'runtime':runtime,'model_sha256':fingerprint_model(args.paddle_model_dir),
            'model_dir':str(Path(args.paddle_model_dir).resolve()),
            'metadata_checked':True,'live_inference_checked':False}
