"""Use a private loopback port so an existing lab session remains untouched."""
import os,sys,subprocess,threading,time
import uvicorn
if __name__=='__main__':
    app=uvicorn.Server(uvicorn.Config('backend.main:app',host='127.0.0.1',port=8021))
    t=threading.Thread(target=app.run,daemon=True)
    t.start()
    try:
        for _ in range(120):
            if app.started:break
            time.sleep(.25)
        assert app.started
        env=dict(os.environ,CANOPY_SMOKE_PORT='8021',CANOPY_SMOKE_DIR='logs/custom_smoke',CANOPY_CHECK_CUSTOM='1')
        from training.api_check import run
        run()
        if '--browser-only' not in sys.argv and '--api-only' not in sys.argv:
            subprocess.run([sys.executable,'scripts/smoke.py'],check=True,env=env)
        if '--browser' in sys.argv or '--browser-only' in sys.argv:
            subprocess.run(['node','training/ui_check.cjs'],check=True)
    finally:
        app.should_exit=True
        t.join(45)
