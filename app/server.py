"""Özel tanıtım sitesi (Starlette). Streamlit'e alternatif; aynı arama motorunu kullanır.
Çalıştırma (proje kökünden):  python -m app.server   →  http://localhost:8000
"""
import io
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

import config
from app.demo import EXAMPLES, compare, load_engines

STATIC = Path(__file__).resolve().parent / "static"
MAX_UPLOAD = 15 * 1024 * 1024  # telefon fotoğrafları için yeterli
ENGINES = {}


@asynccontextmanager
async def lifespan(_app):
    ENGINES.update(load_engines())
    print("Hazır: http://localhost:8000")
    yield


async def index(_request):
    return FileResponse(STATIC / "index.html")


async def image(request):
    """Yalnızca veri seti klasörü içindeki jpg dosyaları verilir (yol aşımı engellenir)."""
    path = (config.DATA_DIR / request.path_params["path"]).resolve()
    if not path.is_relative_to(config.CALTECH_DIR.resolve()) or path.suffix.lower() != ".jpg" or not path.is_file():
        return JSONResponse({"error": "Bulunamadı"}, status_code=404)
    return FileResponse(path, headers={"Cache-Control": "max-age=86400"})


async def examples(_request):
    return JSONResponse([{"id": i, "path": p, "name": n} for i, (p, n) in enumerate(EXAMPLES)])


async def search(request):
    form = await request.form()
    try:
        if "example" in form:
            ex = int(form["example"]) if str(form["example"]).isdigit() else -1
            if not 0 <= ex < len(EXAMPLES):
                return JSONResponse({"error": "Böyle bir örnek yok."}, status_code=400)
            result = await run_in_threadpool(compare, ENGINES, example=ex)
        elif "file" in form:
            data = await form["file"].read()
            if len(data) > MAX_UPLOAD:
                return JSONResponse({"error": "Dosya çok büyük (en fazla 15 MB)."}, status_code=413)
            # Telefon fotoğrafları yan yatık kaydedilebilir; EXIF yönüne göre düzelt
            img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
            result = await run_in_threadpool(compare, ENGINES, image=img)
        else:
            return JSONResponse({"error": "Fotoğraf ya da örnek gönderilmedi."}, status_code=400)
    except (ValueError, UnidentifiedImageError, OSError):
        return JSONResponse({"error": "Bu dosya okunamadı. JPG ya da PNG bir fotoğraf deneyin."}, status_code=400)
    return JSONResponse(result)


app = Starlette(
    routes=[
        Route("/", index),
        Route("/img/{path:path}", image),
        Route("/api/examples", examples),
        Route("/api/search", search, methods=["POST"]),
        Mount("/static", StaticFiles(directory=STATIC)),  # yerel fontlar (sunumda internet gerekmesin)
    ],
    lifespan=lifespan,
)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
