"""Video RAG for CCTV: find when something happened in hours of footage.

  python vrag.py index  <video or folder> [...]   build / resume the index
  python vrag.py search "a red car"               print matching timestamps
  python vrag.py list                             show indexed videos
"""
import argparse
import io
import os
import re
import sqlite3
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import av
import numpy as np
from PIL import Image

from detect import Detector, colour_variants, iou, query_labels

ROOT = Path(__file__).parent
MODELS = str(ROOT / "models")
DB = Path(os.environ.get("VRAG_DB", ROOT / "data" / "index.db"))
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".ts", ".mpg", ".mpeg", ".wmv", ".flv", ".dav"}

CLIP_VISION = "Qdrant/clip-ViT-B-32-vision"
CLIP_TEXT = "Qdrant/clip-ViT-B-32-text"
SPEECH_TEXT = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

CHUNK_SEC = 600      # audio is transcribed in 10-minute pieces to bound memory
WINDOW_SEC = 12      # speech segments are grouped into passages of about this length
SCENE_SEC = 10       # the whole scene is described at most this often
MERGE_SEC = 5        # hits closer than this are shown as one moment
# Cosine similarity ranges mapped to a 0..1 score: (no match, strong match).
VISUAL_RANGE = (0.20, 0.32)
SPEECH_RANGE = (0.20, 0.75)
SAME_EVENT = 0.8     # neighbours scoring at least this fraction of the best hit extend its event
WEAK = 0.40          # below this a result is flagged as probably not a match

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos(
  id INTEGER PRIMARY KEY, path TEXT UNIQUE, size INTEGER, mtime REAL, duration REAL,
  started TEXT, visual_pos REAL DEFAULT 0,
  visual_done INTEGER DEFAULT 0, speech_done INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS frames(
  id INTEGER PRIMARY KEY, video_id INTEGER, t REAL, t_end REAL, emb BLOB);
CREATE TABLE IF NOT EXISTS objects(
  id INTEGER PRIMARY KEY, video_id INTEGER, t REAL, t_end REAL, label TEXT, conf REAL, box TEXT, emb BLOB);
CREATE TABLE IF NOT EXISTS shots(
  id INTEGER PRIMARY KEY, video_id INTEGER, t REAL, thumb BLOB);
CREATE TABLE IF NOT EXISTS speech(
  id INTEGER PRIMARY KEY, video_id INTEGER, t REAL, t_end REAL, text TEXT, emb BLOB);
CREATE INDEX IF NOT EXISTS frames_video ON frames(video_id);
CREATE INDEX IF NOT EXISTS objects_video ON objects(video_id);
CREATE INDEX IF NOT EXISTS shots_time ON shots(video_id, t);
CREATE INDEX IF NOT EXISTS speech_video ON speech(video_id);
"""


def connect():
    DB.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")  # search keeps working while indexing
    db.executescript(SCHEMA)
    return db


def hms(t):
    t = int(t)
    return f"{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}"


def start_from_name(name):
    """Recorders usually put the start time in the file name, e.g. ch01_20261227_083000.mp4"""
    m = re.search(r"(?<!\d)(20\d\d)[-_.]?(\d\d)[-_.]?(\d\d)[-_T .]*(\d\d)[-_.:]?(\d\d)[-_.:]?(\d\d)(?!\d{3})", name)
    try:
        return datetime(*map(int, m.groups())).isoformat(" ") if m else None
    except ValueError:
        return None


def clock(started, t):
    return (datetime.fromisoformat(started) + timedelta(seconds=int(t))).isoformat(" ") if started else None


def normalize(vectors):
    v = np.asarray(vectors, dtype=np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# ---------------------------------------------------------------- indexing

def sample_frames(path, every, begin=0.0):
    """Yield (seconds, PIL image) roughly every `every` seconds."""
    with av.open(str(path)) as c:
        stream = c.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        # Frames nothing else depends on can be skipped without decoding.
        stream.codec_context.skip_frame = "NONREF"
        origin = (c.start_time or 0) / av.time_base
        if begin:
            c.seek(int((begin + origin) * av.time_base))
        due = begin
        for frame in c.decode(stream):
            if frame.time is None:
                continue
            t = max(frame.time - origin, 0.0)
            if t < due:
                continue
            due = t + every
            scale = 1080 / min(frame.width, frame.height)
            if scale < 1:
                frame = frame.reformat(round(frame.width * scale), round(frame.height * scale))
            img = frame.to_image()
            if frame.rotation:
                img = img.rotate(frame.rotation, expand=True)
            yield t, img


def scene_crops(img):
    """Two overlapping squares covering a wide/tall frame (CLIP only sees squares)."""
    w, h = img.size
    s = min(w, h)
    return [img.crop(b).resize((224, 224), Image.Resampling.BICUBIC)
            for b in ((0, 0, s, s), (w - s, h - s, w, h))]


def square_crop(img, box):
    """The box alone, padded to a square with grey. Showing the surroundings instead
    would let a neighbour's clothes match."""
    mx, my = (box[2] - box[0]) * 0.05 + 1, (box[3] - box[1]) * 0.05 + 1
    cut = img.crop((max(int(box[0] - mx), 0), max(int(box[1] - my), 0),
                    min(int(box[2] + mx) + 1, img.width), min(int(box[3] + my) + 1, img.height)))
    side = max(cut.size)
    canvas = Image.new("RGB", (side, side), (114, 114, 114))
    canvas.paste(cut, ((side - cut.width) // 2, (side - cut.height) // 2))
    return canvas.resize((224, 224), Image.Resampling.BICUBIC)


GRID = (64, 36)      # motion is measured on this many blocks across the frame


def index_visual(db, vid, path, duration, every, clip, detector, begin):
    """Index changed frames only: the objects in them, plus the whole scene now and then."""
    for table in ("frames", "objects", "shots"):
        db.execute(f"DELETE FROM {table} WHERE video_id=? AND t>=?", (vid, begin))
    if begin:
        print(f"  resuming at {hms(begin)}")
    pending = []         # (table, row values, images) waiting to be embedded
    tracks = []          # objects in view: [label, box, time last seen, row]
    last_grid, last_scene, last_frame_id = None, None, None
    seen = changed = count = 0
    last_seen = None     # time of the previous sampled frame
    t, began = begin, time.time()

    def flush(position):
        nonlocal last_frame_id
        images = [i for p in pending for i in p[2]]
        embs = iter(normalize(list(clip.embed(images, batch_size=16)))) if images else iter(())
        for table, values, imgs in pending:
            emb = np.stack([next(embs) for _ in imgs]).tobytes()
            if table == "frames":
                if last_frame_id:
                    db.execute("UPDATE frames SET t_end=? WHERE id=?", (values["t"], last_frame_id))
                last_frame_id = db.execute(
                    "INSERT INTO frames(video_id,t,t_end,emb) VALUES(?,?,?,?)",
                    (vid, values["t"], values["t"], emb)).lastrowid
            else:
                values["id"] = db.execute(
                    "INSERT INTO objects(video_id,t,t_end,label,conf,box,emb) VALUES(?,?,?,?,?,?,?)",
                    (vid, values["t"], values["t_end"], values["label"], values["conf"],
                     values["box"], emb)).lastrowid
        pending.clear()
        for track in tracks:
            if track[3].get("id"):
                db.execute("UPDATE objects SET t_end=? WHERE id=?", (track[2], track[3]["id"]))
            track[3]["t_end"] = track[2]
        db.execute("UPDATE videos SET visual_pos=? WHERE id=?", (position, vid))
        db.commit()

    for t, img in sample_frames(path, every, begin):
        seen += 1
        if seen % 20 == 0:
            progress("visual", t, duration, began, begin)
        grid = np.asarray(img.convert("L").resize(GRID, Image.Resampling.BOX), dtype=np.int16)
        moved = np.ones_like(grid, bool) if last_grid is None else np.abs(grid - last_grid) > 12
        if not moved.any():
            for k in tracks:             # nothing moved, so whatever was there still is
                if k[2] == last_seen:
                    k[2] = t
            last_seen = t
            if seen % 300 == 0:
                flush(t)
            continue
        first, last_grid, last_seen = last_grid is None, grid, t
        changed += 1

        ys, xs = np.nonzero(moved)
        bw, bh = img.width / GRID[0], img.height / GRID[1]
        zoom = (max(int((xs.min() - 2) * bw), 0), max(int((ys.min() - 2) * bh), 0),
                min(int((xs.max() + 3) * bw), img.width), min(int((ys.max() + 3) * bh), img.height))
        area = (zoom[2] - zoom[0]) * (zoom[3] - zoom[1]) / (img.width * img.height)
        found = detector(img, zoom if area < 0.4 else None)

        stored = False
        # Tolerate missed detections, longer for things that have proved to be parked.
        tracks = [k for k in tracks if t - k[2] <= (60 if k[2] - k[3]["t"] > 15 else 3 * every)]
        for label, conf, box in found:
            x1, y1 = int(max(box[0] / bw - 1, 0)), int(max(box[1] / bh - 1, 0))
            moved[y1:int(box[3] / bh) + 2, x1:int(box[2] / bw) + 2] = False
            same = [k for k in tracks if k[0] == label]
            overlap = iou(box, np.array([k[1] for k in same])) if same else np.zeros(1)
            if overlap.max() > 0.6:      # still in the same place: extend, don't repeat
                same[int(overlap.argmax())][2] = t
                continue
            norm = box / [img.width, img.height, img.width, img.height]
            row = {"t": t, "t_end": t, "label": label, "conf": conf,
                   "box": ",".join(f"{v:.4f}" for v in norm)}
            tracks.append([label, box, t, row])
            pending.append(("objects", row, [square_crop(img, box)]))
            stored = True
            count += 1
        # Movement the detector has no name for (smoke, a falling box, an odd angle).
        if not first and moved.sum() >= 3:
            ys, xs = np.nonzero(moved)
            box = np.array([xs.min() * bw, ys.min() * bh, (xs.max() + 1) * bw, (ys.max() + 1) * bh])
            norm = box / [img.width, img.height, img.width, img.height]
            pending.append(("objects", {"t": t, "t_end": t, "label": "motion", "conf": 0.0,
                                        "box": ",".join(f"{v:.4f}" for v in norm)}, [square_crop(img, box)]))
            stored = True
        if last_scene is None or t - last_scene >= SCENE_SEC:
            last_scene = t
            pending.append(("frames", {"t": t}, scene_crops(img)))
            stored = True
        if stored:
            small, thumb = img.copy(), io.BytesIO()
            small.thumbnail((480, 480))
            small.save(thumb, "JPEG", quality=75)
            db.execute("INSERT INTO shots(video_id,t,thumb) VALUES(?,?,?)", (vid, t, thumb.getvalue()))
        if len(pending) >= 24:
            flush(t + every / 2)
    flush(t)
    if last_frame_id:
        db.execute("UPDATE frames SET t_end=? WHERE id=?", (max(duration, t), last_frame_id))
    db.execute("UPDATE videos SET visual_done=1 WHERE id=?", (vid,))
    db.commit()
    print(f"\r  visual: {seen} frames sampled, {changed} with movement, {count} object sightings, "
          f"{time.time() - began:.0f}s" + " " * 20)


def audio_chunks(path):
    """Yield (offset seconds, 16 kHz mono float32 samples) in bounded pieces."""
    with av.open(str(path)) as c:
        if not c.streams.audio:
            return
        origin = (c.start_time or 0) / av.time_base
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        parts, count, offset = [], 0, None
        for frame in c.decode(c.streams.audio[0]):
            if offset is None:
                offset = max((frame.time or 0) - origin, 0.0)
            for out in resampler.resample(frame):
                samples = out.to_ndarray().reshape(-1)
                parts.append(samples)
                count += len(samples)
            if count >= CHUNK_SEC * 16000:
                yield offset, np.concatenate(parts).astype(np.float32) / 32768
                parts, count, offset = [], 0, None
        if count:
            yield offset, np.concatenate(parts).astype(np.float32) / 32768


def index_speech(db, vid, path, duration, whisper, embedder, language):
    db.execute("DELETE FROM speech WHERE video_id=?", (vid,))
    began, total = time.time(), 0
    for offset, audio in audio_chunks(path):
        segments, _ = whisper.transcribe(
            audio, language=language, vad_filter=True, beam_size=1,
            condition_on_previous_text=False)
        passages = []
        for s in segments:
            text, start, end = s.text.strip(), offset + s.start, offset + s.end
            if not text:
                continue
            last = passages[-1] if passages else None
            if last and end - last[0] <= WINDOW_SEC and start - last[1] < 2:
                last[1], last[2] = end, last[2] + " " + text
            else:
                passages.append([start, end, text])
            progress("speech", end, duration, began)
        if passages:
            embs = normalize(list(embedder.embed([p[2] for p in passages])))
            db.executemany(
                "INSERT INTO speech(video_id,t,t_end,text,emb) VALUES(?,?,?,?,?)",
                [(vid, *p, e.tobytes()) for p, e in zip(passages, embs)])
            total += len(passages)
    db.execute("UPDATE videos SET speech_done=1 WHERE id=?", (vid,))
    db.commit()
    print(f"\r  speech: {total} passages, {time.time() - began:.0f}s" + " " * 30)


def progress(stage, t, duration, began, begin=0.0):
    done = min(t / duration, 1) if duration else 0
    left = (time.time() - began) * max(duration - t, 0) / (t - begin) if t > begin else 0
    print(f"\r  {stage}: {done:4.0%} at {hms(t)}, about {hms(left)} left   ", end="", flush=True)


def index(paths, every=1.0, speech=False, whisper_size="base", language=None, start=None):
    from fastembed import ImageEmbedding, TextEmbedding

    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.suffix.lower() in VIDEO_EXTS)
        elif p.is_file():
            files.append(p)
        else:
            print(f"Not found: {p}")
    db = connect()
    clip = detector = whisper = embedder = None
    failed = 0
    for n, f in enumerate(files, 1):
        f = f.resolve()
        print(f"[{n}/{len(files)}] {f.name}")
        try:
            st = f.stat()
            row = db.execute("SELECT * FROM videos WHERE path=?", (str(f),)).fetchone()
            if not row or (row["size"], row["mtime"]) != (st.st_size, st.st_mtime):
                with av.open(str(f)) as c:
                    if not c.streams.video:
                        raise ValueError("no video stream")
                    duration = (c.duration or 0) / av.time_base
                db.execute(
                    "INSERT INTO videos(path,size,mtime,duration) VALUES(?,?,?,?) "
                    "ON CONFLICT(path) DO UPDATE SET size=excluded.size, mtime=excluded.mtime, "
                    "duration=excluded.duration, visual_pos=0, visual_done=0, speech_done=0",
                    (str(f), st.st_size, st.st_mtime, duration))
                db.commit()
                row = db.execute("SELECT * FROM videos WHERE path=?", (str(f),)).fetchone()
            started = start or row["started"] or start_from_name(f.stem)
            if started != row["started"]:
                db.execute("UPDATE videos SET started=? WHERE id=?", (started, row["id"]))
                db.commit()
            if row["visual_done"] and (row["speech_done"] or not speech):
                print("  already indexed")
                continue
            if not row["visual_done"]:
                clip = clip or ImageEmbedding(CLIP_VISION, cache_dir=MODELS)
                detector = detector or Detector(MODELS)
                index_visual(db, row["id"], f, row["duration"], every, clip, detector, row["visual_pos"])
            if speech and not row["speech_done"]:
                if whisper is None:
                    from faster_whisper import WhisperModel
                    whisper = WhisperModel(whisper_size, device="auto", compute_type="int8",
                                           download_root=MODELS)
                    embedder = TextEmbedding(SPEECH_TEXT, cache_dir=MODELS)
                index_speech(db, row["id"], f, row["duration"], whisper, embedder, language)
        except (av.error.FFmpegError, OSError, ValueError) as e:
            db.rollback()
            failed += 1
            print(f"\n  FAILED: {e}")
    print(f"Done: {len(files) - failed} ok, {failed} failed.")
    return failed


# ---------------------------------------------------------------- search

def rescale(x, lo_hi):
    lo, hi = lo_hi
    return np.clip((x - lo) / (hi - lo), 0, 1)


def words(text):
    return set(re.findall(r"\w{3,}", text.lower()))


class Searcher:
    """Keeps embeddings in memory; reloads them when the index file changes."""

    def __init__(self):
        from fastembed import TextEmbedding
        self.clip = TextEmbedding(CLIP_TEXT, cache_dir=MODELS)
        self.speech = TextEmbedding(SPEECH_TEXT, cache_dir=MODELS)
        self.stamp = None

    def load(self):
        db = connect()
        stamp = tuple(db.execute(
            "SELECT (SELECT max(id) FROM frames), (SELECT count(*) FROM frames),"
            "(SELECT max(id) FROM objects), (SELECT count(*) FROM objects),"
            "(SELECT max(id) FROM speech), (SELECT count(*) FROM speech), (SELECT group_concat(started) FROM videos)").fetchone())
        if stamp != self.stamp:
            self.videos = {r["id"]: r for r in db.execute("SELECT id,path,started FROM videos")}
            self.frames, self.frame_emb = self._read(
                db, "SELECT id,video_id,t,t_end,emb FROM frames ORDER BY id", (-1, 2, 512))
            self.objects, self.object_emb = self._read(
                db, "SELECT id,video_id,t,t_end,label,conf,box,emb FROM objects ORDER BY id", (-1, 512))
            self.passages, self.speech_emb = self._read(
                db, "SELECT id,video_id,t,t_end,text,emb FROM speech ORDER BY id", (-1, 384))
            self.stamp = stamp
        db.close()

    @staticmethod
    def _read(db, sql, shape):
        rows, buf = [], bytearray()
        for r in db.execute(sql):
            buf += r["emb"]
            rows.append({k: r[k] for k in r.keys() if k != "emb"})
        return rows, np.frombuffer(buf, dtype=np.float32).reshape(shape)

    def search(self, query, k=8, mode="all", video_id=None):
        self.load()
        hits = []
        if mode != "speech" and (self.frames or self.objects):
            q = normalize(next(iter(self.clip.embed([query]))))
        if mode != "speech" and self.objects:
            raw = self.object_emb @ q
            score = self._object_scores(query, raw) * self._colour_check(query, self.object_emb)
            hits += self._top(self.objects, raw, score, "object", k, video_id)
        if mode != "speech" and self.frames:
            raw = (self.frame_emb @ q).max(axis=1)
            score = rescale(raw, VISUAL_RANGE) * self._colour_check(query, self.frame_emb).max(axis=1)
            if query_labels(query)[0]:  # the detector should have found it
                score = score * 0.7
            hits += self._top(self.frames, raw, score, "visual", k, video_id)
        if mode != "visual" and self.passages:
            q = normalize(next(iter(self.speech.embed([query]))))
            raw = self.speech_emb @ q
            score = rescale(raw, SPEECH_RANGE)
            wanted = words(query)
            if wanted:  # exact words matter for names and terms embeddings miss
                overlap = np.array([len(wanted & words(p["text"])) / len(wanted) for p in self.passages])
                score = np.clip(score + 0.3 * overlap, 0, 1)
            hits += self._top(self.passages, raw, score, "speech", k, video_id)

        # A plain "person" is one event for as long as anyone is in view.
        same_event = 0.6 if query_labels(query)[1] else SAME_EVENT
        moments = []
        for h in sorted(hits, key=lambda h: (-h["score"], -h["raw"])):
            h["hi"] = min(h["t_end"], h["t"] + (2 if h["source"] == "object" else SCENE_SEC))  # a car parked all day must not absorb the day
            for m in moments:
                if m["video_id"] == h["video_id"] and h["t"] <= m["hi"] + MERGE_SEC \
                        and h["hi"] >= m["t_start"] - MERGE_SEC:
                    if h["score"] >= same_event * m["score"]:  # same event continuing: widen the span
                        m["t_start"] = min(m["t_start"], h["t"])
                        m["t_end"] = max(m["t_end"], h["t_end"])
                        m["hi"] = max(m["hi"], h["hi"])
                    if h["source"] not in m["sources"] and h["score"] >= WEAK:
                        m["sources"].append(h["source"])
                        m["score"] = min(1.0, m["score"] + 0.2 * h["score"])
                        m["text"] = m["text"] or h.get("text")
                    break
            else:
                moments.append({
                    "video_id": h["video_id"], "video": self.videos[h["video_id"]]["path"],
                    "clock": clock(self.videos[h["video_id"]]["started"], h["t"]), "hi": h["hi"],
                    "label": h.get("label"), "box": h.get("box"),
                    "t": h["t"], "t_start": h["t"], "t_end": h["t_end"], "time": hms(h["t"]),
                    "score": h["score"], "raw": h["raw"], "sources": [h["source"]],
                    "text": h.get("text")})
        # Spans that grew until they touch are one continuous event.
        moments.sort(key=lambda m: (m["video_id"], m["t_start"]))
        joined = []
        for m in moments:
            p = joined[-1] if joined else None
            if p and p["video_id"] == m["video_id"] and m["t_start"] <= p["hi"] + MERGE_SEC \
                    and min(p["score"], m["score"]) >= same_event * max(p["score"], m["score"]) \
                    and "speech" not in (p["sources"][0], m["sources"][0]):
                best = max(p, m, key=lambda x: (x["score"], x["raw"]))
                joined[-1] = {**best, "t_start": p["t_start"], "t_end": max(p["t_end"], m["t_end"]),
                              "hi": max(p["hi"], m["hi"]),
                              "sources": list(dict.fromkeys(p["sources"] + m["sources"])),
                              "text": best["text"] or p["text"] or m["text"]}
            else:
                joined.append(m)
        moments = sorted(joined, key=lambda m: (-m["score"], -m["raw"]))
        for m in moments:
            m["weak"] = m["score"] < WEAK
        return moments[:k]

    def _colour_check(self, query, emb):
        """CLIP finds "yellow car" in any car, so mark down crops that fit another colour better."""
        variants = colour_variants(query)
        if not variants:
            return np.ones(emb.shape[:-1], np.float32)
        sims = emb @ normalize(list(self.clip.embed(variants))).T
        lead = sims[..., 0] - sims[..., 1:].max(axis=-1)
        return np.clip(1 + (lead + 0.005) / 0.04, 0.3, 1)

    def _object_scores(self, query, raw):
        labels, certain = query_labels(query)
        score = rescale(raw, VISUAL_RANGE)
        if not labels:
            return score
        match = np.array([o["label"] in labels for o in self.objects])
        motion = np.array([o["label"] == "motion" for o in self.objects])
        if certain:  # just "car" or "person": trust the detector over CLIP
            conf = np.array([o["conf"] for o in self.objects])
            sure = np.array([o["label"] in certain for o in self.objects])
            return np.where(sure, 0.5 + 0.5 * conf, 0.4 * score)
        return np.where(match, np.clip(score + 0.1, 0, 1), np.where(motion, score, 0.4 * score))

    @staticmethod
    def _top(rows, raw, score, source, k, video_id):
        order = np.lexsort((-raw, -score))
        out = []
        for i in order:
            if video_id is None or rows[i]["video_id"] == video_id:
                out.append({**rows[i], "score": float(score[i]), "raw": float(raw[i]), "source": source})
                if len(out) == k * 5:  # extra, since neighbours merge into one moment
                    break
        return out


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("index")
    p.add_argument("paths", nargs="+")
    p.add_argument("--every", type=float, default=1.0, help="seconds between sampled frames")
    p.add_argument("--speech", action="store_true", help="also transcribe and search the audio")
    p.add_argument("--start", type=lambda s: datetime.fromisoformat(s).isoformat(" "),
                   help='recording start, e.g. "2026-12-27 08:30:00" (default: read from the file name)')
    p.add_argument("--whisper", default="base", help="tiny, base, small, medium, ...")
    p.add_argument("--language", help="spoken language code such as en or hi (default: detect)")
    p = sub.add_parser("search")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=8)
    p.add_argument("--mode", choices=["all", "visual", "speech"], default="all")
    sub.add_parser("list")
    a = ap.parse_args()

    if a.cmd == "index":
        sys.exit(1 if index(a.paths, a.every, a.speech, a.whisper, a.language, a.start) else 0)
    if a.cmd == "search":
        results = Searcher().search(a.query, a.k, a.mode)
        if not results:
            print("Nothing indexed yet, or no results.")
        for m in results:
            print(f"{m['time']}{'  [' + m['clock'] + ']' if m['clock'] else ''}  (span {hms(m['t_start'])} - {hms(m['t_end'])})  {m['score']:.2f}{' (weak)' if m['weak'] else ''}  "
                  f"[{'+'.join(m['sources'])}]  {Path(m['video']).name}"
                  + (f"\n    \"{m['text']}\"" if m["text"] else ""))
    if a.cmd == "list":
        for r in connect().execute("SELECT * FROM videos ORDER BY id"):
            print(f"{hms(r['duration'])}  visual={'yes' if r['visual_done'] else 'no'}  "
                  f"speech={'yes' if r['speech_done'] else 'no'}  {r['path']}")


if __name__ == "__main__":
    main()
