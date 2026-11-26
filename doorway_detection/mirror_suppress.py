"""
Inference-time mirror suppression for the 5-class student (0=doorway,1=door,
2=people,3=window,4=mirror). The `mirror` class is INTERNAL: we detect it, delete
any door/doorway/window/people prediction that lies mostly inside a mirror (a
reflection is a phantom obstacle), and never output `mirror` itself.

Turns the mirror hazard into a positive-signal problem: the model labels the mirror
region as class 4 (from ADE GT), and we drop reflected detections in that region.
"""

SUPPRESS_CLASSES = {0, 1, 3}   # doorway/door/window reflections are structural phantoms.
# (people=2 left ON by default: a reflected person is rarely a navigation hazard and
#  people recall is valuable; add 2 here if your planner wants reflected people gone too.)
MIRROR_CLASS = 4


def _containment(box, mirror):
    """Fraction of `box` that lies inside `mirror` box (both xyxy)."""
    ix1, iy1 = max(box[0], mirror[0]), max(box[1], mirror[1])
    ix2, iy2 = min(box[2], mirror[2]), min(box[3], mirror[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    a = (box[2] - box[0]) * (box[3] - box[1])
    return inter / a if a > 0 else 0.0


def suppress(dets, contain_thresh=0.5, suppress_classes=SUPPRESS_CLASSES,
             out_conf=0.35, mirror_min_conf=0.10):
    """dets: list of {cls:int, box:[x1,y1,x2,y2], conf:float}. Returns the 4-class
    output with reflections removed and the internal `mirror` class stripped.

    `mirror` is internal -> we detect it at a LOWER confidence (mirror_min_conf) than
    the output classes (out_conf), since extra mirror detections cost nothing (never
    emitted) but catch more reflections to suppress. Predict at a low conf and pass
    all dets in; output classes are then re-thresholded at out_conf here.
    """
    mirrors = [d for d in dets if d["cls"] == MIRROR_CLASS and d.get("conf", 1.0) >= mirror_min_conf]
    out = []
    for d in dets:
        if d["cls"] == MIRROR_CLASS:
            continue  # internal only, never emitted
        if d.get("conf", 1.0) < out_conf:
            continue  # output classes re-thresholded (predict ran at a lower conf)
        if d["cls"] in suppress_classes and \
           any(_containment(d["box"], m["box"]) >= contain_thresh for m in mirrors):
            continue  # reflection inside a mirror -> drop
        out.append(d)
    return out, mirrors


def _box_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def resolve_portals(dets, iou_thr=0.4):
    """Guarantee NO door+doorway double on one portal at inference: when a door(1) and
    doorway(0) overlap, keep the higher-confidence one and drop the other. The training
    labels already have zero doubles (partition); this cleans up rare inference overlaps."""
    doors = [d for d in dets if d["cls"] == 1]
    doorways = [d for d in dets if d["cls"] == 0]
    drop = set()
    for dr in doors:
        for dw in doorways:
            if _box_iou(dr["box"], dw["box"]) >= iou_thr or \
               _containment(dr["box"], dw["box"]) >= 0.6 or _containment(dw["box"], dr["box"]) >= 0.6:
                drop.add(id(dr if dr["conf"] < dw["conf"] else dw))
    return [d for d in dets if id(d) not in drop]


def finalize(dets, out_conf=0.35):
    """Full inference post-process: mirror suppression + portal de-duplication -> the
    4-class output that satisfies the requirements (no double detection, no mirror FPs)."""
    kept, _ = suppress(dets, out_conf=out_conf)
    return resolve_portals(kept)


def dets_from_result(r):
    """Ultralytics Result -> list of {cls, box, conf}."""
    out = []
    if r.boxes is not None:
        for b, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(),
                           r.boxes.conf.cpu().numpy()):
            out.append({"cls": int(c), "box": [float(x) for x in b], "conf": float(s)})
    return out
