"""Launch the actual stable EXE twice in an isolated diagnostic instance."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid


def run(output=None):
    root=Path(__file__).resolve().parents[1];out=Path(output).resolve() if output else root/'examples/startup-verified';out.mkdir(parents=True,exist_ok=True)
    for name in ['ready.json','activation.json']:(out/name).unlink(missing_ok=True)
    env=os.environ.copy();env['MLSTUDIO_TEST_INSTANCE']='-'+uuid.uuid4().hex[:10]
    env['MLSTUDIO_STARTUP_EVIDENCE']=str(out);env['MLSTUDIO_HOME']=str(out/'storage')
    started=time.perf_counter();pid=None
    try:
        subprocess.Popen([str(root/'MLStudio.exe')],cwd=root,env=env,creationflags=subprocess.CREATE_NO_WINDOW)
        deadline=time.monotonic()+45
        while not (out/'ready.json').exists() and time.monotonic()<deadline:time.sleep(.1)
        if not (out/'ready.json').exists():raise RuntimeError('The first EXE launch did not show its main window within 45 seconds.')
        ready=json.loads((out/'ready.json').read_text());pid=ready['pid'];elapsed=time.perf_counter()-started
        assert ready.get('splash_closed_at_ready'), 'Splash did not close after handoff.'
        assert ready.get('window_prepared_under_splash') and ready.get('first_visible_frame_prepared')
        splash_pid=ready.get('splash_pid')
        if splash_pid:
            deadline=time.monotonic()+8
            def splash_running():
                result=subprocess.run(['tasklist','/FI',f'PID eq {splash_pid}','/FO','CSV','/NH'],capture_output=True,text=True)
                return f'"{splash_pid}"' in result.stdout
            while splash_running() and time.monotonic()<deadline:time.sleep(.1)
            assert not splash_running(),f'Launch splash process {splash_pid} stayed open after IDE readiness.'
        subprocess.Popen([str(root/'MLStudio.exe')],cwd=root,env=env,creationflags=subprocess.CREATE_NO_WINDOW)
        deadline=time.monotonic()+20
        while not (out/'activation.json').exists() and time.monotonic()<deadline:time.sleep(.1)
        activated=json.loads((out/'activation.json').read_text());assert activated['pid']==pid
        result={'passed':True,'first_exe_launch_seconds':round(elapsed,2),'seconds_after_splash':round(ready['seconds_after_splash'],2),'first_frame_prepared_under_splash':True,'second_launch_activated_same_pid':True}
        (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
    finally:
        if pid:subprocess.run(['taskkill','/PID',str(pid),'/T','/F'],capture_output=True)


if __name__=='__main__':run(sys.argv[1] if len(sys.argv)>1 else None)
