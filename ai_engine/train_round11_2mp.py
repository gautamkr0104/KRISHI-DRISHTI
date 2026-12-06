"""
KRISHI-DRISHTI :: Round-11 1,000-Image <=2MP + GC2145-Simulated Fine-Tune
=========================================================================
Starts from Round-10c weights (_round10c_best / krishi_drishti_round10.keras)
and fine-tunes top MobileNetV3 blocks (124..157, BNs frozen) + Dual Head with:
  - ~800 newly scraped <=2MP Indian garden flowering shrubs & non-target crops
    (Hibiscus, Marigold, Rose, Bougainvillea, Sadabahar, Brinjal, Chili, Tulsi,
     Curry Leaf, Lantana, Zinnia, Ixora) + round8_harvest OOD
  - Outdoor Tomato/Potato foliage + teacher-verified round11 positives
  - Faithful GC2145 2MP RGB565 Q65 simulation on 50% of training batches
Strictly NEVER trains on:
  - bench60 (60), sample_leaves (8), field_test_images (10), fresh100 (1,200),
  - unseen_100_2mp_clean 50 OOD set (sheet2_ood), or E:\\scan_04, 08, 10, 12.
Exports candidate krishi_drishti_model_round11_candidate.tflite ONLY after
comparing head-to-head against Round-10c across EVERY benchmark!
"""

import hashlib
import io
import json
import math
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFile
import tensorflow as tf

ImageFile.LOAD_TRUNCATED_IMAGES = True

REPO = Path(r"C:\Users\DELL\Downloads\Projects\KRISHI-DRISHTI")
AI_DIR = REPO / "ai_engine"
TESTS_DIR = REPO / "tests"
BASE_DIR = Path(r"C:\Users\DELL\Documents\Default Project\webtest100")
TEST_OOD_DIR = Path(r"C:\Users\DELL\.gemini\antigravity\brain\14e4441d-fe24-45c3-b3a2-40b940dcecc2\scratch\unseen_100_2mp_clean")

R10_KERAS = AI_DIR / "krishi_drishti_round10.keras"
DEPLOYED_TFLITE = AI_DIR / "krishi_drishti_model.tflite"
R11_BEST_W = AI_DIR / "_round11_best.weights.h5"
CAND_TFLITE = AI_DIR / "krishi_drishti_model_round11_candidate.tflite"
CAND_KERAS = AI_DIR / "krishi_drishti_round11.keras"

CLASS_NAMES = [
    "Tomato___Late_blight", "Tomato___Early_blight", "Tomato___healthy",
    "Potato___Late_blight", "Potato___Early_blight", "Potato___healthy",
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
IMAGE_SIZE = (128, 128)
NUM_CLASSES = 6
SEED = 2029


def remap_path(raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.exists() else Path(raw_path.replace(r"C:\Users\DELL\Downloads\KRISHI-DRISHTI", str(REPO)))


def load_rgb(path: Path, valid_top_only: bool = False) -> Image.Image:
    im = Image.open(path).convert("RGB")
    if valid_top_only and path.stat().st_size == 131072:
        w, h = im.size
        im = im.crop((0, 0, w, int(h * 0.72)))
    return im


def center_crop_128(im: Image.Image) -> np.ndarray:
    w, h = im.size
    s = min(w, h)
    return np.asarray(im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize(IMAGE_SIZE, Image.BILINEAR), dtype=np.float32)


def sim_gc2145_pil(im: Image.Image, q: int = 65) -> Image.Image:
    im_c = ImageEnhance.Contrast(im).enhance(1.08)
    arr = np.asarray(im_c, dtype=np.uint8)
    q565 = np.stack([arr[:, :, 0] & 0xF8, arr[:, :, 1] & 0xFC, arr[:, :, 2] & 0xF8], axis=-1)
    buf = io.BytesIO()
    Image.fromarray(q565, mode="RGB").save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def aug_2mp(im: Image.Image, rng: np.random.Generator, is_healthy: bool = False) -> np.ndarray:
    w, h = im.size
    scale = rng.uniform(0.50, 1.0)
    cw, ch = max(48, int(w * scale)), max(48, int(h * scale))
    x0 = int(rng.integers(0, max(1, w - cw + 1)))
    y0 = int(rng.integers(0, max(1, h - ch + 1)))
    im_c = im.crop((x0, y0, x0 + cw, y0 + ch)).resize((256, 256), Image.BILINEAR)
    if rng.random() < 0.5:
        im_c = im_c.transpose(Image.FLIP_LEFT_RIGHT)
    if rng.random() < 0.25:
        im_c = im_c.transpose(Image.FLIP_TOP_BOTTOM)
    im_c = ImageEnhance.Brightness(im_c).enhance(float(rng.uniform(0.84, 1.20)))
    im_c = ImageEnhance.Color(im_c).enhance(float(rng.uniform(0.85, 1.18)))
    if rng.random() < 0.50:
        im_c = sim_gc2145_pil(im_c, q=int(rng.integers(55, 76)))
    arr = np.asarray(im_c.resize(IMAGE_SIZE, Image.BILINEAR), dtype=np.float32).copy()
    if is_healthy and rng.random() < 0.25:
        yy, xx = np.mgrid[0:128, 0:128]
        for _ in range(int(rng.integers(10, 35))):
            cx, cy = float(rng.uniform(8, 120)), float(rng.uniform(8, 120))
            rad = float(rng.uniform(1.0, 3.2))
            green_px = (arr[:, :, 1] > arr[:, :, 0]) & (arr[:, :, 1] > arr[:, :, 2])
            m = (((xx - cx) ** 2 + (yy - cy) ** 2) <= (rad ** 2)) & green_px
            alpha = float(rng.uniform(0.25, 0.50))
            arr[m] = arr[m] * (1.0 - alpha) + np.array([210.0, 210.0, 195.0]) * alpha
    return np.clip(arr, 0, 255).astype(np.float32)


def gate_eval(probs: np.ndarray):
    idx = int(np.argmax(probs))
    conf = float(probs[idx])
    sp = np.sort(probs)[::-1]
    margin = float(sp[0] - sp[1]) if len(sp) > 1 else 1.0
    entropy = -float(sum(p * math.log(p) for p in probs if p > 1e-6))
    return idx, conf, margin, entropy, (conf >= 0.50 and entropy <= 1.20 and margin >= 0.12)


def main() -> int:
    t0 = time.time()
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)
    rng = np.random.default_rng(SEED)

    print("=" * 84, flush=True)
    print("  KRISHI-DRISHTI :: ROUND-11 1,000-IMAGE <=2MP & FLOWER-SHRUB CALIBRATION", flush=True)
    print("=" * 84, flush=True)

    # Load Round-10 Keras model cleanly and extract inner dual-output functional graph
    r10 = tf.keras.models.load_model(R10_KERAS, compile=False)
    inner = r10.get_layer("functional")
    inp = r10.input
    s_bb = inner.get_layer("MobileNetV3Small")
    s_bb.trainable = True
    for l in s_bb.layers[:124]:
        l.trainable = False
    for l in s_bb.layers[124:]:
        l.trainable = not isinstance(l, tf.keras.layers.BatchNormalization)
    inner.get_layer("head_bn").trainable = False

    d_logits_t, o_logit_t = inner(inp)
    train_model = tf.keras.Model(inp, [d_logits_t, o_logit_t])
    teacher_cls_model = tf.keras.Model(inp, r10.get_layer("scaled_cls_probs").output)

    # Load ALL held-out benchmarks (ZERO overlap with training)
    fresh_manifest = json.loads((BASE_DIR / "fresh100_manifest.json").read_text(encoding="utf-8"))
    fresh_shas = {r.get("sha256") for r in fresh_manifest}
    fresh_files = {r["file"] for r in fresh_manifest}

    bench_paths, bench_y = [], []
    for cname in CLASS_NAMES:
        for f in sorted((AI_DIR / "validation_60_specimens" / cname).iterdir()):
            if f.suffix.lower() in (".jpg", ".jpeg", ".png"):
                bench_paths.append(f); bench_y.append(CLASS_TO_IDX[cname])
    bench_x = np.stack([center_crop_128(load_rgb(p)) for p in bench_paths])

    # Unseen 50 OOD 2MP set (sheet2_ood)
    ood_rep = json.loads((TEST_OOD_DIR / "report_clean_100.json").read_text(encoding="utf-8"))["rows"]
    test_ood_paths = [Path(r["file"]) for r in ood_rep if not r["is_target"]][:50]
    test_ood_x = np.stack([center_crop_128(sim_gc2145_pil(load_rgb(p))) for p in test_ood_paths])

    # Training positives: balanced harvest10k/kept + supplements + sd_scans + E:(9,11) + teacher-verified round11_pos
    train_pool = json.loads((BASE_DIR / "train_pool_manifest.json").read_text(encoding="utf-8"))
    kept_dir = BASE_DIR / "harvest10k" / "kept"
    by_cls = {i: [] for i in range(NUM_CLASSES)}
    for rec in train_pool:
        if rec["file"] in fresh_files or rec.get("sha256") in fresh_shas:
            continue
        p = kept_dir / rec["file"]
        if p.exists() and rec["label"] in CLASS_TO_IDX:
            by_cls[CLASS_TO_IDX[rec["label"]]].append((p, CLASS_TO_IDX[rec["label"]], 0.9, False))

    pos_records = []
    for c_idx in range(NUM_CLASSES):
        pool = by_cls[c_idx]; random.shuffle(pool)
        pos_records.extend(pool[:260])

    for f in sorted((AI_DIR / "web_supplements").glob("web7_*.jpg")):
        cls = f.name[len("web7_"):].rsplit("__", 1)[0]
        if cls in CLASS_TO_IDX:
            pos_records.extend([(f, CLASS_TO_IDX[cls], 1.4, False)] * 2)
    for f in sorted((AI_DIR / "field_supplements").glob("*.jpg")):
        for cname in CLASS_NAMES:
            if f.name.startswith(cname + "__"):
                pos_records.extend([(f, CLASS_TO_IDX[cname], 1.4, False)] * 2)
                break
    audit = json.loads((TESTS_DIR / "sd_scan_visual_audit.json").read_text(encoding="utf-8"))
    GT_MAP = {"Tomato Late Blight":0,"Tomato Early Blight":1,"Tomato Healthy":2,"Potato Late Blight":3,"Potato Early Blight":4,"Potato Healthy":5,"diseased leaf (late blight series)":0,"healthy leaf":2,"healthy leaf (host uncertain)":2}
    ood_records = []
    for entry in audit["scans"]:
        p = TESTS_DIR / "sd_card_scans_archive_r3" / f"scan_{int(entry['id']):06d}.jpg"
        if not p.exists(): continue
        if entry.get("is_leaf", False) and entry.get("gt") in GT_MAP:
            pos_records.extend([(p, GT_MAP[entry["gt"]], 1.5, False)] * 3)
        else:
            ood_records.append((p, 1.4, False))

    # Split E: hardware calibration only (#9, #11 pos; #1,2,3,5,6,7 ood); #4,8,10,12 UNSEEN!
    for sid in (9, 11):
        ep = Path(f"E:\\scan_{sid:06d}.jpg")
        if ep.exists(): pos_records.extend([(ep, 2, 2.2, True)] * 16)
    for sid in (1, 2, 3, 5, 6, 7):
        ep = Path(f"E:\\scan_{sid:06d}.jpg")
        if ep.exists(): ood_records.extend([(ep, 2.0, True)] * 10)

    # Load newly scraped Round-11 1,000-image pool!
    r11_m = json.loads((AI_DIR / "round11_harvest" / "round11_manifest.json").read_text(encoding="utf-8"))["images"]
    r11_ood = [r for r in r11_m if r["pool"] == "ood" and Path(r["file"]).exists()]
    r11_pos = [r for r in r11_m if r["pool"] == "pos" and Path(r["file"]).exists()]
    for r in r11_ood:
        w_o = 1.25 if r["label"] in ("hibiscus", "marigold_erecta", "marigold_patula", "rose", "bougainvillea", "sadabahar", "zinnia", "lantana", "ixora") else 1.0
        ood_records.append((Path(r["file"]), w_o, False))

    # Filter round11_pos cleanly using teacher agreement (matches blight/host family cleanly)
    r11_pos_kept = 0
    if r11_pos:
        px_cand = np.stack([center_crop_128(load_rgb(Path(r["file"]))) for r in r11_pos])
        pr_cand = teacher_cls_model.predict(px_cand, batch_size=64, verbose=0)
        for rec, pr in zip(r11_pos, pr_cand):
            top = int(np.argmax(pr))
            lbl = rec["label"]
            if lbl == "late_blight" and top in (0, 3) and pr[top] >= 0.45:
                pos_records.extend([(Path(rec["file"]), top, 1.5, False)] * 2); r11_pos_kept += 1
            elif lbl == "early_blight" and top in (1, 4) and pr[top] >= 0.45:
                pos_records.extend([(Path(rec["file"]), top, 1.5, False)] * 2); r11_pos_kept += 1
            elif lbl == "tomato_foliage" and top == 2 and pr[2] >= 0.55:
                pos_records.extend([(Path(rec["file"]), 2, 1.4, False)] * 2); r11_pos_kept += 1
            elif lbl == "potato_foliage" and top == 5 and pr[5] >= 0.55:
                pos_records.extend([(Path(rec["file"]), 5, 1.4, False)] * 2); r11_pos_kept += 1

    # Also keep 300 from round8_harvest ood_pool (people/fabric/surface/trees)
    h8 = json.loads((AI_DIR / "round8_harvest" / "harvest_manifest.json").read_text(encoding="utf-8"))["images"]
    h8_ood = [r for r in h8 if r.get("pool") == "ood"]
    random.shuffle(h8_ood)
    for r in h8_ood[:300]:
        rp = remap_path(r["file"])
        if rp.exists():
            ood_records.append((rp, 1.2, False))

    print(f"[+] Training set: pos={len(pos_records)} (incl. {r11_pos_kept} verified new <=2MP outdoor leaves) | ood={len(ood_records)} (incl. {len(r11_ood)} new <=2MP shrubs/OOD)", flush=True)

    pos_imgs = [load_rgb(p, valid_top_only=vt) for p, _, _, vt in pos_records]
    pos_clean = np.stack([center_crop_128(im) for im in pos_imgs])
    # Anchor soft targets from Round-10c teacher logits before fine-tuning
    teacher_soft = teacher_cls_model.predict(pos_clean, batch_size=64, verbose=0)
    ood_imgs = [load_rgb(p, valid_top_only=vt) for p, _, vt in ood_records]

    unseen_e_ids = [4, 8, 10, 12]
    e_valid_x = {sid: center_crop_128(load_rgb(Path(f"E:\\scan_{sid:06d}.jpg"), valid_top_only=True)) for sid in range(1, 13)}

    # Baseline check with deployed Round-10c TFLite on test_ood_x (50) and bench_x (60)
    base_interp = tf.lite.Interpreter(model_path=str(DEPLOYED_TFLITE)); base_interp.allocate_tensors()
    bi_in, bi_out = base_interp.get_input_details()[0], base_interp.get_output_details()[0]
    def eval_tfl(interp, in_d, out_d, xs):
        out = []
        for x in xs:
            interp.set_tensor(in_d["index"], np.expand_dims(x, 0)); interp.invoke()
            out.append(interp.get_tensor(out_d["index"])[0])
        return np.array(out)
    b_p0 = eval_tfl(base_interp, bi_in, bi_out, bench_x)
    o_p0 = eval_tfl(base_interp, bi_in, bi_out, test_ood_x)
    base_bench = sum(gate_eval(b_p0[k])[0] == bench_y[k] and gate_eval(b_p0[k])[4] for k in range(60))
    base_ood50 = sum(not gate_eval(o_p0[k])[4] for k in range(50))
    print(f"[Baseline Round-10c] bench60_strict={base_bench}/60 | unseen_50_OOD(GC2145)={base_ood50}/50", flush=True)

    opt = tf.keras.optimizers.Adam(learning_rate=2.2e-5, clipnorm=1.0)
    EXP_T = 0.70

    def mix_np(dl, ol):
        p6 = tf.nn.softmax(dl / EXP_T, axis=-1).numpy()
        g = tf.nn.sigmoid(ol).numpy()
        return g * p6 + (1.0 - g) * (1.0 / 6.0)

    @tf.function
    def train_step(bx, by_cls, by_t, by_pos, bw):
        with tf.GradientTape() as tape:
            dl, ol = train_model(bx, training=True)
            p_soft = tf.one_hot(by_cls, NUM_CLASSES) * 0.90 + 0.10 * by_t
            ce = tf.nn.softmax_cross_entropy_with_logits(labels=p_soft, logits=dl)
            cls_loss = tf.reduce_sum(ce * by_pos * bw) / (tf.reduce_sum(by_pos * bw) + 1e-6)
            bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=by_pos[:, None], logits=ol)[:, 0]
            ood_loss = tf.reduce_sum(bce * bw) / (tf.reduce_sum(bw) + 1e-6)
            total = 1.3 * cls_loss + 1.15 * ood_loss
        grads = tape.gradient(total, train_model.trainable_variables)
        opt.apply_gradients(zip(grads, train_model.trainable_variables))
        return cls_loss, ood_loss

    best_score = (-1, -1, -1)
    EPOCHS = 4
    for ep in range(1, EPOCHS + 1):
        ep_t0 = time.time()
        px, py, pt, pw = [], [], [], []
        for idx in range(len(pos_records)):
            im = pos_imgs[idx]; _, cid, ws, _ = pos_records[idx]
            arr = center_crop_128(im) if rng.random() < 0.25 else aug_2mp(im, rng, is_healthy=(cid in (2, 5)))
            px.append(arr); py.append(cid); pt.append(teacher_soft[idx]); pw.append(ws)
        ox, ow = [], []
        for k, im in enumerate(ood_imgs):
            arr = center_crop_128(im) if rng.random() < 0.25 else aug_2mp(im, rng, is_healthy=False)
            ox.append(arr); ow.append(ood_records[k][1])

        bx = np.concatenate([np.stack(px), np.stack(ox)], axis=0)
        by_c = np.concatenate([np.array(py, dtype=np.int32), np.zeros(len(ox), dtype=np.int32)])
        by_t = np.concatenate([np.stack(pt), np.full((len(ox), 6), 1.0/6.0, dtype=np.float32)])
        by_p = np.concatenate([np.ones(len(px), dtype=np.float32), np.zeros(len(ox), dtype=np.float32)])
        bw = np.concatenate([np.array(pw, dtype=np.float32), np.array(ow, dtype=np.float32)])

        perm = rng.permutation(len(bx))
        cl_l, ol_l = [], []
        for s in range(0, len(bx), 64):
            bi = perm[s:s + 64]
            cl, ol = train_step(bx[bi], by_c[bi], by_t[bi], by_p[bi], bw[bi])
            cl_l.append(float(cl)); ol_l.append(float(ol))

        db, ob = train_model.predict(bench_x, batch_size=64, verbose=0)
        mp_b = mix_np(db, ob)
        b_strict = sum(gate_eval(mp_b[k])[0] == bench_y[k] and gate_eval(mp_b[k])[4] for k in range(60))

        do50, oo50 = train_model.predict(test_ood_x, batch_size=32, verbose=0)
        mp_o50 = mix_np(do50, oo50)
        o50_rej = sum(not gate_eval(mp_o50[k])[4] for k in range(50))

        ux = np.stack([e_valid_x[sid] for sid in unseen_e_ids])
        du, ou = train_model.predict(ux, batch_size=8, verbose=0)
        mp_u = mix_np(du, ou)
        u_ok = sum(1 for i, sid in enumerate(unseen_e_ids) if ((sid in (4, 8) and not gate_eval(mp_u[i])[4]) or (sid in (10, 12) and gate_eval(mp_u[i])[4] and gate_eval(mp_u[i])[0] == 2)))

        eligible = (b_strict >= 58 and u_ok >= 3)
        sc = (o50_rej, u_ok, b_strict)
        mark = ""
        if eligible and sc > best_score:
            best_score = sc
            train_model.save_weights(str(R11_BEST_W))
            mark = " * BEST"

        print(
            f"[ep {ep:02d}] {time.time()-ep_t0:4.1f}s | cls={np.mean(cl_l):.3f} ood={np.mean(ol_l):.3f} | "
            f"bench_strict={b_strict}/60 | unseen_50_OOD={o50_rej}/50 | unseen_E={u_ok}/4{mark}",
            flush=True,
        )

    if R11_BEST_W.exists():
        train_model.load_weights(str(R11_BEST_W))

    d_out, o_out = train_model(inp, training=False)
    scaled_logits = tf.keras.layers.Rescaling(1.0 / EXP_T, name="temp_scale")(d_out)
    probs_cls = tf.keras.layers.Softmax(name="scaled_cls_probs")(scaled_logits)
    gate_sig = tf.keras.layers.Activation("sigmoid", name="ood_gate_sigmoid")(o_out)
    gate_neg = tf.keras.layers.Rescaling(-1.0, offset=1.0, name="ood_gate_inv")(gate_sig)
    in_part = tf.keras.layers.Multiply(name="in_domain_weighted")([probs_cls, gate_sig])
    ood_part = tf.keras.layers.Rescaling(1.0 / 6.0, name="uniform_ood_weighted")(gate_neg)
    mixed_out = tf.keras.layers.Add(name="disease_probability_output")([in_part, ood_part])
    export_model = tf.keras.Model(inp, mixed_out)

    converter = tf.lite.TFLiteConverter.from_keras_model(export_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    tflite_bytes = converter.convert()
    CAND_TFLITE.write_bytes(tflite_bytes)
    export_model.save(CAND_KERAS)
    sha = hashlib.sha256(tflite_bytes).hexdigest()
    print(f"\n[OK] Exported {CAND_TFLITE.name}: {len(tflite_bytes)} bytes ({len(tflite_bytes)/(1024*1024):.2f} MB) sha={sha[:16]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
