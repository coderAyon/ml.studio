# Full portable distribution; project development uses MLStudio.exe launcher instead.
from pathlib import Path
from PyInstaller.utils.hooks import copy_metadata,collect_submodules
root = Path(SPECPATH).parent
replay_files = ['__init__.py', 'training.py', 'training_prep.py', 'preparation_options.py', 'model_settings.py', 'evaluation.py', 'holdout.py', 'data.py', 'research.py', 'safety.py', 'error_analysis.py', 'research_export.py', 'project_data.py']
resources = [(str(root / 'src/mlstudio/web'), 'mlstudio/web'),
             (str(root / 'src/mlstudio/assets/orange_canvas.py'), 'mlstudio/assets'),
             (str(root / 'src/mlstudio/assets/app.ico'), 'mlstudio/assets')]
replay_files.append('jobs.py')
resources += [(str(root / 'src/mlstudio' / name), 'replay_sources') for name in replay_files]
for package in ['numpy', 'pandas', 'scipy', 'scikit-learn','skops','seaborn','statsmodels']:
    resources += copy_metadata(package)
notebook_imports = [*collect_submodules('seaborn'), *collect_submodules('statsmodels')]
a = Analysis([str(root / 'main.py')], pathex=[str(root / 'src')], binaries=[], datas=resources, hiddenimports=['openpyxl','matplotlib.backends.backend_svg','matplotlib.backends.backend_agg','matplotlib.pyplot',*collect_submodules('skops.io'),'skops.io.old._general_v0','skops.io.old._numpy_v0','skops.io.old._numpy_v1',*notebook_imports], hookspath=[], excludes=['PySide6.QtWebEngineQuick', 'tkinter', 'torch', 'pytest'], noarchive=False)
a.binaries = [entry for entry in a.binaries if entry[0].lower() not in {'icuuc.dll', 'icudt78.dll'}]
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='MLStudio', icon=str(root / 'src/mlstudio/assets/app.ico'), debug=False, bootloader_ignore_signals=False, strip=False, upx=False, console=False)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name='MLStudio-Research')
