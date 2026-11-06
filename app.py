"""Web UI: python app.py, then open http://127.0.0.1:8000"""
import io
from contextlib import asynccontextmanager
from fractions import Fraction
from pathlib import Path
from threading import Lock
from typing import Literal

import av
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import FileResponse
from PIL import Image, ImageDraw

import vrag

CLIP_BEFORE, CLIP_AFTER = 3, 17  # seconds around a hit when a clip has to be converted

lock = Lock()
clip_lock = Lock()
searcher = None


@asynccontextmanager
async def lifespan(_):
    global searcher
    searcher = vrag.Searcher()
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/")
def home():
    return FileResponse(vrag.ROOT / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/videos")
def videos():
    db = vrag.connect()
    rows = db.execute("SELECT id,path,duration FROM videos ORDER BY path").fetchall()
    db.close()
    return [{"id": r["id"], "name": Path(r["path"]).name, "duration": vrag.hms(r["duration"])} for r in rows]


@app.get("/api/search")
def search(q: str = Query(min_length=1), k: int = Query(12, ge=1, le=50),
           mode: Literal["all", "visual", "speech"] = "all", video: int | None = None):
    with lock:
        results = searcher.search(q, k, mode, video)
    for r in results:
        r["video"] = Path(r["video"]).name
    return results


@app.get("/internal/videos/{vid}")
def video_location(vid: int):
    """Where the file is on disk, for the Java backend, which streams it itself."""
    db = vrag.connect()
    row = db.execute("SELECT path FROM videos WHERE id=?", (vid,)).fetchone()
    db.close()
    if not row:
        raise HTTPException(404, "Video not found")
    return {"path": row["path"]}


@app.get("/video/{vid}")
def video(vid: int):
    db = vrag.connect()
    row = db.execute("SELECT path FROM videos WHERE id=?", (vid,)).fetchone()
    db.close()
    if not row or not Path(row["path"]).is_file():
        raise HTTPException(404, "Video file not found")
    return FileResponse(row["path"])  # supports range requests, so seeking works


def convert(path, begin, end):
    """Re-encode part of a video as H.264 MP4, for formats browsers can't play."""
    out = io.BytesIO()
    with av.open(path) as src, av.open(out, "w", format="mp4") as dst:
        stream = src.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        origin = (src.start_time or 0) / av.time_base
        src.seek(int((begin + origin) * av.time_base))
        enc, last = None, -1
        for frame in src.decode(stream):
            if frame.time is None or frame.time - origin < begin:
                continue
            if frame.time - origin > end:
                break
            if enc is None:
                scale = min(1, 720 / min(frame.width, frame.height))
                size = [round(v * scale / 2) * 2 for v in (frame.width, frame.height)]
                enc = dst.add_stream("libx264", rate=30, options={"preset": "ultrafast", "crf": "24"})
                enc.codec_context.width, enc.codec_context.height = size
                enc.codec_context.pix_fmt = "yuv420p"
                enc.codec_context.time_base = Fraction(1, 1000)
            pts = round((frame.time - origin - begin) * 1000)
            if pts <= last:
                continue
            frame = frame.reformat(*size, format="yuv420p")
            frame.pts, frame.time_base, last = pts, Fraction(1, 1000), pts
            frame.pict_type = 0
            dst.mux(enc.encode(frame))
        if enc is None:
            return None
        dst.mux(enc.encode(None))
    return out.getvalue()


@app.get("/clip/{vid}")
def clip(vid: int, t: float = Query(ge=0)):
    db = vrag.connect()
    row = db.execute("SELECT path FROM videos WHERE id=?", (vid,)).fetchone()
    db.close()
    if not row or not Path(row["path"]).is_file():
        raise HTTPException(404, "Video file not found")
    with clip_lock:
        data = convert(row["path"], max(t - CLIP_BEFORE, 0), t + CLIP_AFTER)
    if not data:
        raise HTTPException(404, "No video at that time")
    return Response(data, media_type="video/mp4")


@app.get("/thumb/{vid}")
def thumb(vid: int, t: float, box: str | None = None):
    db = vrag.connect()
    row = db.execute("SELECT thumb FROM shots WHERE video_id=? AND t<=? ORDER BY t DESC LIMIT 1",
                     (vid, t + 0.01)).fetchone()
    db.close()
    if not row:
        raise HTTPException(404)
    data = row["thumb"]
    if box:
        try:
            x1, y1, x2, y2 = map(float, box.split(","))
        except ValueError:
            raise HTTPException(422, "box must be four numbers")
        img = Image.open(io.BytesIO(data))
        w, h = img.size
        x1, x2 = sorted((min(max(x1, 0), 1) * w, min(max(x2, 0), 1) * w))
        y1, y2 = sorted((min(max(y1, 0), 1) * h, min(max(y2, 0), 1) * h))
        ImageDraw.Draw(img).rectangle((x1 - 3, y1 - 3, x2 + 3, y2 + 3), outline=(255, 220, 0), width=2)
        out = io.BytesIO()
        img.save(out, "JPEG", quality=85)
        data = out.getvalue()
    return Response(data, media_type="image/jpeg")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
