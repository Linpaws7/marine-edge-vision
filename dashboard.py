import json
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

ROOT = Path(__file__).resolve().parent
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


@app.middleware("http")
async def headers(request, call_next):
    response = await call_next(request)
    response.headers.update(
        {
            "Content-Security-Policy": "default-src 'self'; base-uri 'none'; frame-ancestors 'none'; object-src 'none'; form-action 'none'",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Cache-Control": "no-store",
        }
    )
    return response


@app.get("/api/metrics")
def metrics():
    return json.loads((ROOT / "reports/metrics.json").read_text())


def serve(name):
    def read():
        return FileResponse(ROOT / name)

    return read


for file in [
    "index.html",
    "style.css",
    "dashboard.js",
    "demo/int8/tracks.mp4",
    "demo/int8/preview.jpg",
    "demo/int8/tracks.csv",
    "demo/tracks.mp4",
    "demo/preview.jpg",
    "demo/tracks.csv",
    "reports/fp32.csv",
    "reports/int8.csv",
    "reports/summary.js",
]:
    app.add_api_route(
        "/" if file == "index.html" else "/" + file, serve(file), methods=["GET"]
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8766, access_log=False, server_header=False)
