from contextlib import asynccontextmanager
from multiprocessing import get_context
from pathlib import Path
from uuid import uuid4
import shutil
from threading import Lock
from time import perf_counter
from typing import Literal
import traceback

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

roots = {"audio": Path("models/audio/perch_v2"), "image": Path("models/image/speciesnet")}
formats = {"audio": {".wav", ".mp3", ".flac", ".ogg"}, "image": {".jpg", ".jpeg", ".png", ".webp"}}
states = {}
lock = Lock()


def worker(kind, pipe):
    import psutil
    start = perf_counter()
    try:
        if kind == "audio":
            from backend.audio.perch_inference import Model
        else:
            from backend.image.speciesnet_inference import Model
        model = Model(roots[kind])
    except Exception as exc:
        traceback.print_exc()
        pipe.send((503, f"Cannot load {kind} model. Check setup and server logs. {exc}"))
        return
    load = perf_counter() - start
    while True:
        try:
            path = pipe.recv()
        except EOFError:
            return
        try:
            result, features = model.extract(path)
            try:
                from backend.custom import attach
                attach(kind, result, features)
                from backend.discovery import apply
                apply(kind, result, features)
            except Exception:
                traceback.print_exc()
                result["custom_error"] = "Custom predictions unavailable. Native results retained."
            result.update(load_s=load, rss_mib=psutil.Process().memory_info().rss / 2**20)
            pipe.send((200, result))
        except ValueError as exc:
            pipe.send((422, str(exc)))
        except Exception as exc:
            traceback.print_exc()
            pipe.send((500, f"Inference failed. {exc}"))
        load = 0


class Engine:
    process = None

    def close(self):
        if self.process:
            self.pipe.close()
            self.process.join(2)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join()
            self.process = None

    def run(self, kind, path):
        with lock:
            states[kind] = "Loading"
            try:
                if not self.process or self.kind != kind or not self.process.is_alive():
                    self.close()
                    ctx = get_context("spawn")
                    self.pipe, peer = ctx.Pipe()
                    self.kind = kind
                    self.process = ctx.Process(target=worker, args=(kind, peer), daemon=True)
                    self.process.start()
                    peer.close()
                self.pipe.send(path)
                if not self.pipe.poll(900):
                    raise TimeoutError()
                code, data = self.pipe.recv()
            except (EOFError, OSError):
                self.close()
                code, data = 503, "Model worker exited or timed out. Check available RAM and logs."
            states[kind] = "Error" if code >= 500 else "Ready"
            if code != 200:
                raise HTTPException(code, data)
            return data


engine = Engine()


@asynccontextmanager
async def lifespan(app):
    yield
    engine.close()


app = FastAPI(lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://127.0.0.1:8000", "http://localhost:8000"],
                   allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/models/status")
def status():
    return {k: states.get(k, "Ready") if (v / ".files").exists() else "Error"
            for k, v in roots.items()}


@app.post("/api/predict/{kind}")
def predict(kind: Literal["audio", "image"], file: UploadFile):
    start = perf_counter()
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in formats[kind]:
        raise HTTPException(415, "Unsupported file type.")
    if not file.size or file.size > 64 * 1024**2:
        raise HTTPException(413, "Choose a nonempty file up to 64 MiB.")
    folder = Path("uploads").resolve() / uuid4().hex
    folder.mkdir()
    try:
        path = folder / ("input" + suffix)
        with path.open("wb") as out:
            shutil.copyfileobj(file.file, out)
        result = engine.run(kind, path)
    finally:
        shutil.rmtree(folder)
    return {**result, "processing_s": perf_counter() - start}


from backend.mission import router
app.include_router(router)
app.mount("/", StaticFiles(directory="frontend", html=True))
