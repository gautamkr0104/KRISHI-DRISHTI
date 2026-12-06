"""
KRISHI-DRISHTI :: FIELD HONESTY BENCHMARK
-----------------------------------------
Scores ANY .tflite against real field imagery, so a new model can be compared
to the shipped one before you flash an SD card.

Sets used:
  1. PlantDoc held-out  (93 images, expert-labelled, never trained on)
  2. Web-search cache   (%TEMP%\\krishi_web_test\\rows.jsonl, query-labelled)

Usage:
    python tests/eval_field_sets.py ai_engine/krishi_drishti_model.tflite
    python tests/eval_field_sets.py ai_engine/colab/krishi_v8/krishi_drishti_model_v8.tflite

Run this with the venv that has tflite_runtime, e.g.
    C:\\Users\\DELL\\krishi_pdf_env\\Scripts\\python.exe tests/eval_field_sets.py <model>
"""
import os
import sys
import json
import tempfile
import argparse

import numpy as np
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

CANON = {
    "Potato___Early_blight": "Potato Early Blight",
    "Potato___Late_blight": "Potato Late Blight",
    "Tomato___Early_blight": "Tomato Early Blight",
    "Tomato___Late_blight": "Tomato Late Blight",
    "Tomato___healthy": "Tomato Healthy",
    "Potato___healthy": "Potato Healthy",
}


def load_daemon(model_path):
    import ai_engine.krishi_ai_daemon as K
    return K.KrishiAIDaemon(model_path,
                            os.path.join(REPO, "ai_engine", "labels.json"))


def predict(d, img):
    r = d.run_inference(img)
    if r["crop"] == "Unknown" or r["status"] == "UNCERTAIN":
        return "REJECTED", r
    return f"{r['crop']} {r['disease']}", r


def score(rows, name):
    n = len(rows)
    if not n:
        print(f"{name}: no images")
        return None
    ok = sum(1 for r in rows if r["pred"] == r["gt"])
    rej = sum(1 for r in rows if r["pred"] == "REJECTED")
    acc = n - rej
    ok_acc = sum(1 for r in rows if r["pred"] == r["gt"])
    print(f"\n--- {name} (n={n}) ---")
    print(f"  raw correct      : {ok}/{n} = {100*ok/n:.1f}%")
    print(f"  rejected         : {rej}/{n} = {100*rej/n:.1f}%")
    print(f"  correct|accepted : {ok_acc}/{acc} = {100*ok_acc/acc:.1f}%" if acc else "  accepted: 0")
    dis = [r for r in rows if r["gt"].endswith("blight") or "Blight" in r["gt"]]
    dangerous = [r for r in dis if r["pred"].endswith("Healthy")]
    if dis:
        print(f"  DISEASED->HEALTHY: {len(dangerous)}/{len(dis)} = {100*len(dangerous)/len(dis):.1f}%")
    return dict(n=n, correct=ok, rejected=rej, raw=100 * ok / n,
                accepted=100 * ok_acc / acc if acc else 0.0,
                dangerous=len(dangerous), diseased=len(dis))


def run_plantdoc(d):
    man = json.load(open(os.path.join(REPO, "ai_engine", "PLANTDOC_HOLDOUT_MANIFEST.json"),
                         encoding="utf-8"))
    rows = []
    for s in man["held_out_test_specimens"]:
        p = s["path"]
        if not os.path.exists(p):
            continue
        pred, _ = predict(d, Image.open(p))
        rows.append(dict(gt=CANON[s["class"]], pred=pred))
    return score(rows, "PlantDoc held-out (expert labels, unseen)")


def run_web(d):
    jl = os.path.join(tempfile.gettempdir(), "krishi_web_test", "rows.jsonl")
    if not os.path.exists(jl):
        print("\n[skip] web-search cache not found. Rebuild with the web_eval script.")
        return None
    rows = []
    for line in open(jl, encoding="utf-8"):
        r = json.loads(line)
        p = os.path.join(tempfile.gettempdir(), "krishi_web_test", "dl",
                         __import__("hashlib").md5(r["url"].encode()).hexdigest() + ".bin")
        if not os.path.exists(p):
            continue
        pred, _ = predict(d, Image.open(p))
        rows.append(dict(gt=f"{r['gt_crop']} {r['gt_disease']}", pred=pred))
    return score(rows, "Web search images (query labels, noisy)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?",
                    default=os.path.join(REPO, "ai_engine", "krishi_drishti_model.tflite"))
    args = ap.parse_args()
    print(f"model: {args.model}")
    d = load_daemon(args.model)
    run_plantdoc(d)
    run_web(d)
    print("\nCompare against the shipped baseline: raw 22.6% / accepted 60.0% / "
          "dangerous 3.2% on PlantDoc held-out.")
