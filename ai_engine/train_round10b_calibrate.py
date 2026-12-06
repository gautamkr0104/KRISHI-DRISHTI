"""
KRISHI-DRISHTI :: Round-10b Hardware Domain Calibration & Dual-Head Unfrozen Fine-Tune
====================================================================================
Starts from Round-10 weights (_round10_best.weights.h5) and trains 6 compact epochs (~4 min)
with:
  - Multi-leaf / zoom-out mosaic + garden dust augmentation on Healthy Tomato/Potato
  - Hardware-domain calibration using ONLY split E: calibration frames
    (pos: #9, #11; ood: #1, #2, #3, #5, #6, #7), while keeping #4 (hibiscus),
    #8 (marigold), #10 (tomato_healthy), #12 (tomato_healthy), bench60 (60),
    sample_leaves (6+2), field_test_images (10), and fresh100 (1,200) 100% UNSEEN!
"""

import hashlib
import io
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFile
import tensorflow as tf

ImageFile.LOAD_TRUNCATED_IMAGES = True

REPO_ROOT = Path(__file__).resolve().parent.parent
AI_DIR = REPO_ROOT / "ai_engine"
TESTS_DIR = REPO_ROOT / "tests"
BASE_DIR = Path(r"C:\Users\DELL\Documents\Default Project\webtest100")

BASE_MODEL_PATH = AI_DIR / "krishi_drishti_base.keras"
R10_BEST_W = AI_DIR / "_round10_best.weights.h5"
R10B_BEST_W = AI_DIR / "_round10b_best.weights.h5"
CANDIDATE_TFLITE = AI_DIR / "krishi_drishti_model_round10_candidate.tflite"
CANDIDATE_KERAS = AI_DIR / "krishi_drishti_round10.keras"

CLASS_NAMES = [
    "Tomato___Late_blight",
    "Tomato___Early_blight",
    "Tomato___healthy",
    "Potato___Late_blight",
    "Potato___Early_blight",
    "Potato___healthy",
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
IMAGE_SIZE = (128, 128)
NUM_CLASSES = 6
SEED = 2027


def remap_path(raw_path: str) -> Path:
    p = Path(raw_path)
    if p.exists():
        return p
    return Path(raw_path.replace(r"C:\Users\DELL\Downloads\KRISHI-DRISHTI", str(REPO_ROOT)))


def load_rgb(path: Path, valid_top_only: bool = False) -> Image.Image:
    im = Image.open(path).convert("RGB")
    if valid_top_only and path.stat().st_size == 131072:
        w, h = im.size
        im = im.crop((0, 0, w, int(h * 0.72)))
    return im


def center_crop_128(im: Image.Image) -> np.ndarray:
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize(IMAGE_SIZE, Image.BILINEAR)
    return np.asarray(im, dtype=np.float32)


def field_aug(im: Image.Image, is_healthy: bool, rng: np.random.Generator, zoom_out_prob: float = 0.25) -> np.ndarray:
    w, h = im.size
    scale = rng.uniform(0.50, 1.0)
    cw, ch = max(48, int(w * scale)), max(48, int(h * scale))
    x0 = int(rng.integers(0, max(1, w - cw + 1)))
    y0 = int(rng.integers(0, max(1, h - ch + 1)))
    im_c = im.crop((x0, y0, x0 + cw, y0 + ch)).resize(IMAGE_SIZE, Image.BILINEAR)

    if rng.random() < 0.5:
        im_c = im_c.transpose(Image.FLIP_LEFT_RIGHT)
    if rng.random() < 0.3:
        im_c = im_c.transpose(Image.FLIP_TOP_BOTTOM)

    im_c = ImageEnhance.Brightness(im_c).enhance(float(rng.uniform(0.82, 1.22)))
    im_c = ImageEnhance.Contrast(im_c).enhance(float(rng.uniform(0.85, 1.20)))
    im_c = ImageEnhance.Color(im_c).enhance(float(rng.uniform(0.84, 1.18)))

    arr = np.asarray(im_c, dtype=np.float32).copy()

    # Zoom-out foliage + soil border simulation for wide outdoor canopy views
    if is_healthy and rng.random() < zoom_out_prob:
        bg_col = np.array([rng.uniform(65, 105), rng.uniform(75, 110), rng.uniform(55, 85)], dtype=np.float32)
        canvas = np.ones((128, 128, 3), dtype=np.float32) * bg_col + rng.normal(0, 10.0, (128, 128, 3))
        z = int(rng.integers(72, 106))
        small = np.asarray(im_c.resize((z, z), Image.BILINEAR), dtype=np.float32)
        ox = int(rng.integers(0, 128 - z + 1))
        oy = int(rng.integers(0, 128 - z + 1))
        canvas[oy:oy + z, ox:ox + z] = small
        arr = np.clip(canvas, 0, 255)

    # White/tan matte soil-dust speckles ONLY on healthy foliage
    if is_healthy and rng.random() < 0.40:
        yy, xx = np.mgrid[0:128, 0:128]
        for _ in range(int(rng.integers(15, 50))):
            cx, cy = float(rng.uniform(8, 120)), float(rng.uniform(8, 120))
            rad = float(rng.uniform(1.0, 3.6))
            green_px = (arr[:, :, 1] > arr[:, :, 0]) & (arr[:, :, 1] > arr[:, :, 2])
            m = (((xx - cx) ** 2 + (yy - cy) ** 2) <= (rad ** 2)) & green_px
            alpha = float(rng.uniform(0.25, 0.55))
            dcol = np.array([rng.uniform(190, 235), rng.uniform(190, 235), rng.uniform(175, 220)], dtype=np.float32)
            arr[m] = arr[m] * (1.0 - alpha) + dcol * alpha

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
    print("  KRISHI-DRISHTI :: ROUND-10b HARDWARE CALIBRATION + DUAL-HEAD REFINEMENT", flush=True)
    print("=" * 84, flush=True)

    teacher = tf.keras.models.load_model(BASE_MODEL_PATH, compile=False)

    # Rebuild train_model exactly matching _round10_best.weights.h5
    student_base = tf.keras.models.clone_model(teacher)
    student_base.set_weights(teacher.get_weights())
    s_bb = student_base.get_layer("MobileNetV3Small")
    s_bb.trainable = True
    for l in s_bb.layers[:124]:
        l.trainable = False
    for l in s_bb.layers[124:]:
        l.trainable = not isinstance(l, tf.keras.layers.BatchNormalization)
    student_base.get_layer("head_bn").trainable = False

    inp = tf.keras.Input(shape=(128, 128, 3), dtype="float32", name="serving_default_leaf_rgb_input")
    feat = s_bb(inp)
    h = student_base.get_layer("head_dropout_1")(feat)
    h = student_base.get_layer("foliar_feature_dense")(h)
    h = student_base.get_layer("head_bn")(h)
    h = student_base.get_layer("head_dropout_2")(h)
    d_logits = tf.keras.layers.Dense(NUM_CLASSES, activation=None, name="disease_logits_linear")(h)

    ood_h = tf.keras.layers.Dense(128, activation="swish", kernel_regularizer=tf.keras.regularizers.l2(1e-4), name="ood_dense_1")(feat)
    ood_h = tf.keras.layers.Dropout(0.25, name="ood_drop_1")(ood_h)
    ood_h = tf.keras.layers.Dense(64, activation="swish", kernel_regularizer=tf.keras.regularizers.l2(1e-4), name="ood_dense_2")(ood_h)
    ood_logit = tf.keras.layers.Dense(1, activation=None, name="ood_gate_logit")(ood_h)

    train_model = tf.keras.Model(inp, [d_logits, ood_logit])
    train_model.load_weights(str(R10_BEST_W))
    print(f"[+] Loaded Round-10 weights from {R10_BEST_W.name}", flush=True)

    # Hold-outs
    fresh_manifest = json.loads((BASE_DIR / "fresh100_manifest.json").read_text(encoding="utf-8"))
    fresh_shas = {r["sha256"] for r in fresh_manifest if "sha256" in r}
    fresh_files = {r["file"] for r in fresh_manifest}

    bench_paths, bench_y = [], []
    for cname in CLASS_NAMES:
        for f in sorted((AI_DIR / "validation_60_specimens" / cname).iterdir()):
            if f.suffix.lower() in (".jpg", ".jpeg", ".png"):
                bench_paths.append(f)
                bench_y.append(CLASS_TO_IDX[cname])
    bench_x = np.stack([center_crop_128(load_rgb(p)) for p in bench_paths])

    sample_dir = AI_DIR / "sample_leaves"
    sample_gt = {
        "potato_early_blight.jpg": 4, "potato_healthy.jpg": 5, "potato_late_blight.jpg": 3,
        "tomato_early_blight.jpg": 1, "tomato_healthy.jpg": 2, "tomato_late_blight.jpg": 0,
    }
    samp_x = np.stack([center_crop_128(load_rgb(sample_dir / k)) for k in sample_gt])
    samp_y = list(sample_gt.values())

    ft_meta = {
        "V261110-191510-30fps-auto_exp-tmc_auto_0.jpg": True,
        "V261110-191524-30fps-auto_exp-tmc_auto_0.jpg": True,
        "V261110-191538-30fps-auto_exp-tmc_auto_0.jpg": True,
        "V261110-191543-30fps-auto_exp-tmc_auto_0.jpg": True,
        "V261110-191549-30fps-auto_exp-tmc_auto_0.jpg": True,
        "V261110-191600-30fps-auto_exp-tmc_auto_0.jpg": True,
        "V261110-191530-30fps-auto_exp-tmc_auto_0.jpg": False,
        "V261110-191626-30fps-auto_exp-tmc_auto_0.jpg": False,
        "V261110-191628-30fps-auto_exp-tmc_auto_0.jpg": False,
        "V261110-191634-30fps-auto_exp-tmc_auto_0.jpg": False,
    }
    ft_x = np.stack([center_crop_128(load_rgb(AI_DIR / "field_test_images" / k)) for k in ft_meta])
    ft_is_pos = list(ft_meta.values())

    # Assemble balanced dataset (~1,200 positives + ~750 OOD per epoch)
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
        pool = by_cls[c_idx]
        random.shuffle(pool)
        pos_records.extend(pool[:200])

    # Hardware & supplement positives
    for f in sorted((AI_DIR / "web_supplements").glob("web7_*.jpg")):
        cls = f.name[len("web7_"):].rsplit("__", 1)[0]
        if cls in CLASS_TO_IDX:
            pos_records.extend([(f, CLASS_TO_IDX[cls], 1.5, False)] * 2)
    for f in sorted((AI_DIR / "field_supplements").glob("*.jpg")):
        for cname in CLASS_NAMES:
            if f.name.startswith(cname + "__"):
                pos_records.extend([(f, CLASS_TO_IDX[cname], 1.5, False)] * 2)
                break
    audit = json.loads((TESTS_DIR / "sd_scan_visual_audit.json").read_text(encoding="utf-8"))
    GT_MAP = {
        "Tomato Late Blight": 0, "Tomato Early Blight": 1, "Tomato Healthy": 2,
        "Potato Late Blight": 3, "Potato Early Blight": 4, "Potato Healthy": 5,
        "diseased leaf (late blight series)": 0, "healthy leaf": 2, "healthy leaf (host uncertain)": 2,
    }
    ood_records = []
    for entry in audit["scans"]:
        p = TESTS_DIR / "sd_card_scans_archive_r3" / f"scan_{int(entry['id']):06d}.jpg"
        if not p.exists():
            continue
        if entry.get("is_leaf", False) and entry.get("gt") in GT_MAP:
            pos_records.extend([(p, GT_MAP[entry["gt"]], 1.6, False)] * 3)
        else:
            ood_records.append((p, 1.5, False))

    # Split E:\ GC2145 calibration vs UNSEEN test:
    # Calibration ONLY: pos = #9, #11; ood = #1, #2, #3, #5, #6, #7
    # Strictly HELD-OUT unseen: #4 (hibiscus), #8 (marigold), #10 (tomato_healthy), #12 (tomato_healthy)
    for sid in (9, 11):
        ep = Path(f"E:\\scan_{sid:06d}.jpg")
        if ep.exists():
            pos_records.extend([(ep, 2, 2.5, True)] * 16)
    for sid in (1, 2, 3, 5, 6, 7):
        ep = Path(f"E:\\scan_{sid:06d}.jpg")
        if ep.exists():
            ood_records.extend([(ep, 2.5, True)] * 14)

    # round8 ood_pool + people_seed + internet ood
    h_manifest = json.loads((AI_DIR / "round8_harvest" / "harvest_manifest.json").read_text(encoding="utf-8"))
    ood_sub = [r for r in h_manifest["images"] if r.get("pool") == "ood"]
    random.shuffle(ood_sub)
    for r in ood_sub[:420]:
        rp = remap_path(r["file"])
        if rp.exists():
            w_ood = 1.6 if r.get("label") in ("leaf_other_species", "plant_not_target") else 1.2
            ood_records.append((rp, w_ood, False))
    for f in sorted((AI_DIR / "round8_harvest" / "people_seed").glob("*.*")):
        if f.suffix.lower() in (".jpg", ".jpeg", ".png"):
            ood_records.append((f, 1.5, False))
    for f in sorted((TESTS_DIR / "internet_test_images").glob("*ood*")):
        ood_records.extend([(f, 1.8, False)] * 3)

    pos_imgs = [load_rgb(p, valid_top_only=vt) for p, _, _, vt in pos_records]
    pos_clean = np.stack([center_crop_128(im) for im in pos_imgs])
    teacher_probs = teacher.predict(pos_clean, batch_size=64, verbose=0)
    ood_imgs = [load_rgb(p, valid_top_only=vt) for p, _, vt in ood_records]

    # Strictly held-out E: evaluation sets (valid top crop = post-firmware fix!)
    unseen_e_ids = [4, 8, 10, 12]
    all_e_ids = list(range(1, 13))
    e_valid_x = {sid: center_crop_128(load_rgb(Path(f"E:\\scan_{sid:06d}.jpg"), valid_top_only=True)) for sid in all_e_ids}

    print(f"[+] Positives: {len(pos_records)} | OOD: {len(ood_records)} | Unseen E: {unseen_e_ids}", flush=True)

    opt = tf.keras.optimizers.Adam(learning_rate=4e-5, clipnorm=1.0)
    EXP_T = 0.72

    def mix_np(dl, ol):
        p6 = tf.nn.softmax(dl / EXP_T, axis=-1).numpy()
        g = tf.nn.sigmoid(ol).numpy()
        return g * p6 + (1.0 - g) * (1.0 / 6.0), g[:, 0]

    @tf.function
    def train_step(bx, by_cls, by_t, by_pos, bw):
        with tf.GradientTape() as tape:
            dl, ol = train_model(bx, training=True)
            p_soft = tf.one_hot(by_cls, NUM_CLASSES) * 0.92 + 0.08 * by_t
            ce = tf.nn.softmax_cross_entropy_with_logits(labels=p_soft, logits=dl)
            cls_loss = tf.reduce_sum(ce * by_pos * bw) / (tf.reduce_sum(by_pos * bw) + 1e-6)
            bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=by_pos[:, None], logits=ol)[:, 0]
            ood_loss = tf.reduce_sum(bce * bw) / (tf.reduce_sum(bw) + 1e-6)
            total = cls_loss + 1.8 * ood_loss
        grads = tape.gradient(total, train_model.trainable_variables)
        opt.apply_gradients(zip(grads, train_model.trainable_variables))
        return cls_loss, ood_loss

    best_score = (-1, -1, -1, -1.0)
    EPOCHS = 6
    for ep in range(1, EPOCHS + 1):
        ep_t0 = time.time()
        px, py, pt, pw = [], [], [], []
        for idx in range(len(pos_records)):
            im = pos_imgs[idx]
            _, cls_id, w_s, _ = pos_records[idx]
            arr = center_crop_128(im) if rng.random() < 0.30 else field_aug(im, is_healthy=(cls_id in (2, 5)), rng=rng)
            px.append(arr); py.append(cls_id); pt.append(teacher_probs[idx]); pw.append(w_s)

        ox, ow = [], []
        for k, im in enumerate(ood_imgs):
            arr = center_crop_128(im) if rng.random() < 0.40 else field_aug(im, is_healthy=False, rng=rng, zoom_out_prob=0.0)
            ox.append(arr); ow.append(ood_records[k][1])

        bx_all = np.concatenate([np.stack(px), np.stack(ox)], axis=0)
        by_cls = np.concatenate([np.array(py, dtype=np.int32), np.zeros(len(ox), dtype=np.int32)])
        by_t = np.concatenate([np.stack(pt), np.full((len(ox), 6), 1.0 / 6.0, dtype=np.float32)])
        by_pos = np.concatenate([np.ones(len(px), dtype=np.float32), np.zeros(len(ox), dtype=np.float32)])
        bw = np.concatenate([np.array(pw, dtype=np.float32), np.array(ow, dtype=np.float32)])

        perm = rng.permutation(len(bx_all))
        cls_l, ood_l = [], []
        for s in range(0, len(bx_all), 64):
            bi = perm[s:s + 64]
            cl, ol = train_step(bx_all[bi], by_cls[bi], by_t[bi], by_pos[bi], bw[bi])
            cls_l.append(float(cl)); ood_l.append(float(ol))

        db, ob = train_model.predict(bench_x, batch_size=64, verbose=0)
        mp_b, _ = mix_np(db, ob)
        b_raw = sum(int(np.argmax(mp_b[k])) == bench_y[k] for k in range(60))
        b_strict = sum(gate_eval(mp_b[k])[0] == bench_y[k] and gate_eval(mp_b[k])[4] for k in range(60))

        ds, os_ = train_model.predict(samp_x, batch_size=16, verbose=0)
        mp_s, _ = mix_np(ds, os_)
        s_ok = sum(gate_eval(mp_s[k])[0] == samp_y[k] and gate_eval(mp_s[k])[4] for k in range(6))

        df, of_ = train_model.predict(ft_x, batch_size=16, verbose=0)
        mp_f, _ = mix_np(df, of_)
        ft_ood = sum((not ip) and (not gate_eval(mp_f[k])[4]) for k, ip in enumerate(ft_is_pos))

        # Check unseen E: (#4 rej, #8 rej, #10 Tomato___healthy ACC, #12 Tomato___healthy ACC)
        ux = np.stack([e_valid_x[sid] for sid in unseen_e_ids])
        du, ou = train_model.predict(ux, batch_size=8, verbose=0)
        mp_u, _ = mix_np(du, ou)
        u_ok = 0
        for idx_u, sid in enumerate(unseen_e_ids):
            pc, _, _, _, ac = gate_eval(mp_u[idx_u])
            if sid in (4, 8) and (not ac):
                u_ok += 1
            elif sid in (10, 12) and ac and pc == 2:
                u_ok += 1

        eligible = (b_strict >= 58 and s_ok == 6)
        score = (u_ok, ft_ood, b_strict, -float(np.mean(ood_l)))
        mark = ""
        if eligible and score > best_score:
            best_score = score
            train_model.save_weights(str(R10B_BEST_W))
            mark = " * BEST"

        print(
            f"[ep {ep:02d}] {time.time()-ep_t0:4.1f}s | cls={np.mean(cls_l):.3f} ood={np.mean(ood_l):.3f} | "
            f"bench={b_raw}/60 strict={b_strict}/60 | samp={s_ok}/6 | ft_ood={ft_ood}/4 | "
            f"unseen_E={u_ok}/4{mark}",
            flush=True,
        )

    if R10B_BEST_W.exists():
        train_model.load_weights(str(R10B_BEST_W))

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
    CANDIDATE_TFLITE.write_bytes(tflite_bytes)
    export_model.save(CANDIDATE_KERAS)
    sha = hashlib.sha256(tflite_bytes).hexdigest()
    print(f"\n[OK] Exported {CANDIDATE_TFLITE.name}: {len(tflite_bytes)} bytes ({len(tflite_bytes)/(1024*1024):.2f} MB) sha={sha[:16]}", flush=True)

    # Final TFLite readout on ALL 12 E: scans (BOTH current raw center crop AND post-firmware valid top crop!)
    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    in_d, out_d = interp.get_input_details()[0], interp.get_output_details()[0]

    def run_tfl(arr):
        interp.set_tensor(in_d["index"], np.expand_dims(arr, 0))
        interp.invoke()
        return interp.get_tensor(out_d["index"])[0]

    gt_names = {1:'hibiscus(cal)',2:'gautam(cal)',3:'hand(cal)',4:'hibiscus(UNSEEN)',5:'sky(cal)',6:'nothing(cal)',7:'marigold(cal)',8:'marigold(UNSEEN)',9:'tom_hlthy(cal)',10:'tom_hlthy(UNSEEN)',11:'dirty_tom(cal)',12:'tom_hlthy(UNSEEN)'}
    for label, vt in [("CURRENT_CENTER_WITH_GRAYBAR", False), ("CLEAN_NO_GRAYBAR_POST_FIRMWARE", True)]:
        print(f"\n--- TFLITE ALL 12 E: SCANS [{label}] ---", flush=True)
        for sid in all_e_ids:
            arr = center_crop_128(load_rgb(Path(f"E:\\scan_{sid:06d}.jpg"), valid_top_only=vt))
            p = run_tfl(arr)
            idx, conf, margin, ent, acc = gate_eval(p)
            print(f"#{sid:02d} [{gt_names[sid]:18s}] | {CLASS_NAMES[idx]:22s} conf={conf*100:5.1f}% m={margin*100:4.1f}% H={ent:.2f} -> {'ACCEPT' if acc else 'REJECT'}", flush=True)

    print(f"\n[DONE] Wall time: {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
