"""YOLOX-s object detector (Apache-2.0) on ONNX Runtime."""
import hashlib
import re
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx"
SHA256 = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"
SIZE = 640

LABELS = """person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,
stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,
handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,
surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,
carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,
keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,
hair drier,toothbrush""".replace("\n", "").split(",")

# Query words -> detector labels they can refer to. The detector often confuses
# vehicle types, so any vehicle word accepts all of them.
_PERSON = {"person"}
_VEHICLE = {"car", "truck", "bus"}
SYNONYMS = {
    **dict.fromkeys("person people man men woman women someone somebody guy lady boy girl child children kid kids "
                    "pedestrian pedestrians worker guard thief intruder customer visitor".split(), _PERSON),
    **dict.fromkeys("car cars vehicle vehicles van vans truck trucks bus buses suv sedan taxi lorry pickup jeep "
                    "hatchback".split(), _VEHICLE),
    **dict.fromkeys("bicycle bicycles cyclist cyclists".split(), {"bicycle"}),
    **dict.fromkeys("motorcycle motorcycles motorbike motorbikes scooter scooters scooty".split(), {"motorcycle"}),
    **dict.fromkeys("bike bikes biker".split(), {"bicycle", "motorcycle"}),
    **dict.fromkeys("bag bags luggage".split(), {"backpack", "handbag", "suitcase"}),
    **dict.fromkeys("phone mobile".split(), {"cell phone"}),
    **{w + s: {w} for w in ("dog", "cat", "cow", "horse", "bird", "sheep", "bear", "elephant", "train", "boat",
                            "backpack", "handbag", "suitcase", "umbrella", "knife", "bottle", "skateboard")
       for s in ("", "s")},
}
# Words the detector alone can answer. "bus" is not here for cars: only an exact label counts.
GENERIC = {
    **dict.fromkeys("person people someone somebody pedestrian pedestrians".split(), _PERSON),
    **dict.fromkeys("car cars vehicle vehicles".split(), _VEHICLE),
    **{w + s: {w} for w in ("bicycle", "motorcycle", "truck", "dog", "cat", "cow", "horse", "bird", "backpack",
                            "handbag", "suitcase", "umbrella") for s in ("", "s")},
    "bus": {"bus"}, "buses": {"bus"},
}
COLOURS = "red orange yellow green blue purple pink brown black white grey silver".split()
FILLER = set("a an the any some of in on at is are there all show me find walking moving".split())


def query_labels(query):
    """(labels the query may refer to, labels that answer it with no further check)."""
    tokens = re.findall(r"\w+", query.lower())
    labels = set().union(*(SYNONYMS.get(t, set()) for t in tokens))
    named = [t for t in tokens if t not in FILLER]
    certain = set()
    if named and all(t in GENERIC for t in named):
        certain = set().union(*(GENERIC[t] for t in named))
    return labels, certain


def colour_variants(query):
    """The query followed by the same query in other colours, if it names exactly one colour."""
    query = re.sub(r"\bgray\b", "grey", query, flags=re.I)
    found = {c for c in COLOURS if re.search(rf"\b{c}\b", query, re.I)}
    if len(found) != 1 or re.search(r"\b(blonde?|beige|gold(en)?|maroon|navy|cream|teal)\b", query, re.I):
        return []
    own = found.pop()
    alike = {own, "grey", "silver"} if own in ("grey", "silver") else {own}
    return [query] + [re.sub(rf"\b{own}\b", c, query, flags=re.I) for c in COLOURS if c not in alike]


def _model_file(folder):
    path = Path(folder) / "yolox_s.onnx"
    if not path.exists():
        print("Downloading the object detector (35 MB)...")
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise OSError("The downloaded detector is corrupt; try again")
        part = path.with_suffix(".part")
        part.write_bytes(data)
        part.replace(path)
    return str(path)


def iou(box, boxes):
    x1, y1 = np.maximum(box[0], boxes[:, 0]), np.maximum(box[1], boxes[:, 1])
    x2, y2 = np.minimum(box[2], boxes[:, 2]), np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum((box[2] - box[0]) * (box[3] - box[1]) + area - inter, 1e-9)


def nms(boxes, scores, labels, limit=0.5):
    keep, order = [], np.argsort(-scores)
    while len(order):
        i, order = order[0], order[1:]
        keep.append(i)
        order = order[(iou(boxes[i], boxes[order]) < limit) | (labels[order] != labels[i])]
    return np.array(keep, dtype=int)


class Detector:
    def __init__(self, folder, confidence=0.35):
        self.net = ort.InferenceSession(_model_file(folder), providers=["CPUExecutionProvider"])
        self.confidence = confidence
        grid, stride = [], []
        for s in (8, 16, 32):
            n = SIZE // s
            y, x = np.mgrid[:n, :n]
            grid.append(np.stack([x, y], -1).reshape(-1, 2))
            stride.append(np.full((n * n, 1), s))
        self.grid, self.stride = np.concatenate(grid), np.concatenate(stride)

    def _run(self, img, x0=0, y0=0):
        r = SIZE / max(img.size)
        small = np.asarray(img.resize((round(img.width * r), round(img.height * r)), Image.Resampling.BILINEAR))
        x = np.full((SIZE, SIZE, 3), 114, np.float32)
        x[:small.shape[0], :small.shape[1]] = small[:, :, ::-1]  # the model expects BGR
        out = self.net.run(None, {"images": x.transpose(2, 0, 1)[None]})[0][0]
        cls = out[:, 5:] * out[:, 4:5]
        labels = cls.argmax(1)
        scores = cls.max(1)
        ok = scores > self.confidence
        centre = (out[ok, :2] + self.grid[ok]) * self.stride[ok] / r
        half = np.exp(out[ok, 2:4]) * self.stride[ok] / r / 2
        shift = np.array([x0, y0, x0, y0])
        return np.concatenate([centre - half, centre + half], 1) + shift, scores[ok], labels[ok]

    def __call__(self, img, zoom=None):
        """Detect in the frame, and again in the `zoom` box to catch small objects."""
        found = [self._run(img)]
        if zoom:
            found.append(self._run(img.crop(zoom), zoom[0], zoom[1]))
        boxes, scores, labels = (np.concatenate(p) for p in zip(*found))
        boxes = np.clip(boxes, 0, [img.width, img.height] * 2)
        return [(LABELS[labels[i]], float(scores[i]), boxes[i]) for i in nms(boxes, scores, labels)]
