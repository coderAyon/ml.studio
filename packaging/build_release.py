"""Build an isolated self-contained candidate without replacing the workspace launcher."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[1]


def build(output):
    output = Path(output).resolve()
    # Never silently replace a previous candidate or reuse its build evidence.
    if output.exists() and any(output.iterdir()):
        raise ValueError('Choose a new empty release output directory.')
    output.mkdir(parents=True, exist_ok=True)
    work = output / 'build'
    distribution = output / 'package'
    with (output / 'build.log').open('w', encoding='utf-8') as log:
        subprocess.run([sys.executable, '-m', 'PyInstaller', '--noconfirm',
                        '--distpath', str(distribution), '--workpath', str(work),
                        str(ROOT / 'packaging/mlstudio.spec')], cwd=ROOT,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    package = distribution / 'MLStudio-Research'
    return finalize(package, output)


def finalize(package, output):
    """Record source provenance and all shipped file hashes after a manual/CLI build."""
    package, output = Path(package).resolve(), Path(output).resolve()
    if not (package / 'MLStudio.exe').is_file():
        raise RuntimeError('Build did not produce the expected application executable.')
    source_files = [ROOT / 'main.py', ROOT / 'packaging/mlstudio.spec', ROOT / 'requirements/lock-windows-py314.txt']
    source_files += [p for p in (ROOT / 'src/mlstudio').rglob('*')
                     if p.is_file() and '__pycache__' not in p.parts and p.suffix in {'.py','.html','.js','.css'}]
    source_hashes = {str(p.relative_to(ROOT)).replace('\\','/'): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted(source_files)}
    manifest = {'schema': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'git_commit': subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'git_status': subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).splitlines(),
        'python': platform.python_version(), 'platform': platform.platform(), 'source_sha256':source_hashes,
        'distribution':'PyInstaller onedir; keep the complete folder together',
        'acceptance':'Not accepted automatically by building. Run verify_distribution.py and native computation checks.'}
    (package / 'build-manifest.json').write_text(json.dumps(manifest,indent=2), encoding='utf-8')
    (package / 'START_HERE.txt').write_text(
        'ML Studio release candidate\n\nOpen MLStudio.exe. No separate Python installation is required.\n'
        'Keep MLStudio.exe and the entire _internal directory together. Do not share the EXE alone.\n'
        'Your datasets and saved projects are separate from the application folder.\n'
        'This candidate still requires clean-machine, disconnected-network and installer acceptance.\n', encoding='utf-8')
    checksums = {str(p.relative_to(package)).replace('\\','/'): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted(package.rglob('*')) if p.is_file()}
    (output / 'sha256.json').write_text(json.dumps(checksums,indent=2),encoding='utf-8')
    print(package,flush=True)
    return package


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    build(args.output)
