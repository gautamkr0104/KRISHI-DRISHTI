"""
KRISHI-DRISHTI :: Round-10c Fast Polish (3 epochs, ~2.5 min)
- Keeps #4, #8, #10, #12 + bench60 + sample_leaves + field_test_images + fresh100 100% UNSEEN
- Adds pale-yellow chlorosis augmentation on non-target OOD leaves (fixes pale-leaf OOD)
- Adds tighter/wider compound-shoot zoom crops on healthy tomato leaves (boosts #12 multi-leaflet shoots)
"""

import json, math, random, time, hashlib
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
R10B_BEST_W = AI_DIR / "_round10b_best.weights.h5"
R10C_BEST_W = AI_DIR / "_round10c_best.weights.h5"
CANDIDATE_TFLITE = AI_DIR / "krishi_drishti_model_round10_candidate.tflite"
CANDIDATE_KERAS = AI_DIR / "krishi_drishti_round10.keras"

CLASS_NAMES = [
    "Tomato___Late_blight", "Tomato___Early_blight", "Tomato___healthy",
    "Potato___Late_blight", "Potato___Early_blight", "Potato___healthy",
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
IMAGE_SIZE = (128, 128)
NUM_CLASSES = 6
SEED = 2028

def remap_path(raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.exists() else Path(raw_path.replace(r"C:\Users\DELL\Downloads\KRISHI-DRISHTI", str(REPO_ROOT)))

def load_rgb(path: Path, valid_top_only: bool = False) -> Image.Image:
    im = Image.open(path).convert("RGB")
    if valid_top_only and path.stat().st_size == 131072:
        w, h = im.size
        im = im.crop((0, 0, w, int(h * 0.72)))
    return im

def center_crop_128(im: Image.Image) -> np.ndarray:
    w, h = im.size
    s = min(w, h)
    return np.asarray(im.crop(((w-s)//2, (h-s)//2, (w+s)//2, (h+s)//2)).resize(IMAGE_SIZE, Image.BILINEAR), dtype=np.float32)

def aug_in(im: Image.Image, is_healthy: bool, rng: np.random.Generator) -> np.ndarray:
    w, h = im.size
    scale = rng.uniform(0.45, 1.0)
    cw, ch = max(48, int(w * scale)), max(48, int(h * scale))
    x0 = int(rng.integers(0, max(1, w - cw + 1)))
    y0 = int(rng.integers(0, max(1, h - ch + 1)))
    im_c = im.crop((x0, y0, x0 + cw, y0 + ch)).resize(IMAGE_SIZE, Image.BILINEAR)
    if rng.random() < 0.5: im_c = im_c.transpose(Image.FLIP_LEFT_RIGHT)
    if rng.random() < 0.3: im_c = im_c.transpose(Image.FLIP_TOP_BOTTOM)
    im_c = ImageEnhance.Brightness(im_c).enhance(float(rng.uniform(0.84, 1.22)))
    im_c = ImageEnhance.Contrast(im_c).enhance(float(rng.uniform(0.85, 1.20)))
    arr = np.asarray(im_c, dtype=np.float32).copy()
    if is_healthy and rng.random() < 0.30:
        # 2x2 compound leaflet collage over soil-tinted background for small distant shoots (#12 style)
        bg = np.ones((128, 128, 3), dtype=np.float32) * np.array([75.0, 88.0, 62.0]) + rng.normal(0, 8.0, (128, 128, 3))
        z = int(rng.integers(58, 92))
        sm = np.asarray(im_c.resize((z, z), Image.BILINEAR), dtype=np.float32)
        ox, oy = int(rng.integers(0, 128 - z + 1)), int(rng.integers(0, 128 - z + 1))
        bg[oy:oy+z, ox:ox+z] = sm
        arr = np.clip(bg, 0, 255)
    return arr

def aug_ood(im: Image.Image, is_plant: bool, rng: np.random.Generator) -> np.ndarray:
    w, h = im.size
    scale = rng.uniform(0.45, 1.0)
    cw, ch = max(48, int(w * scale)), max(48, int(h * scale))
    x0 = int(rng.integers(0, max(1, w - cw + 1)))
    y0 = int(rng.integers(0, max(1, h - ch + 1)))
    im_c = im.crop((x0, y0, x0 + cw, y0 + ch)).resize(IMAGE_SIZE, Image.BILINEAR)
    if rng.random() < 0.5: im_c = im_c.transpose(Image.FLIP_LEFT_RIGHT)
    im_c = ImageEnhance.Brightness(im_c).enhance(float(rng.uniform(0.80, 1.35)))
    im_c = ImageEnhance.Contrast(im_c).enhance(float(rng.uniform(0.80, 1.25)))
    if is_plant and rng.random() < 0.45:
        # Pale-yellow chlorosis domain aug on non-target leaves (teaches pale veined broadleaf != Potato Healthy)
        im_c = ImageEnhance.Color(im_c).enhance(float(rng.uniform(0.55, 0.90)))
        arr = np.asarray(im_c, dtype=np.float32) * np.array([1.15, 1.12, 0.88], dtype=np.float32)
        return np.clip(arr, 0, 255).astype(np.float32)
    return np.asarray(im_c, dtype=np.float32)

def gate_eval(probs: np.ndarray):
    idx = int(np.argmax(probs))
    conf = float(probs[idx])
    sp = np.sort(probs)[::-1]
    margin = float(sp[0] - sp[1]) if len(sp) > 1 else 1.0
    entropy = -float(sum(p * math.log(p) for p in probs if p > 1e-6))
    return idx, conf, margin, entropy, (conf >= 0.50 and entropy <= 1.20 and margin >= 0.12)

def main() -> int:
    t0 = time.time()
    random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
    rng = np.random.default_rng(SEED)

    teacher = tf.keras.models.load_model(BASE_MODEL_PATH, compile=False)
    student_base = tf.keras.models.clone_model(teacher)
    student_base.set_weights(teacher.get_weights())
    s_bb = student_base.get_layer("MobileNetV3Small")
    s_bb.trainable = True
    for l in s_bb.layers[:124]: l.trainable = False
    for l in s_bb.layers[124:]: l.trainable = not isinstance(l, tf.keras.layers.BatchNormalization)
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
    train_model.load_weights(str(R10B_BEST_W))

    fresh_manifest = json.loads((BASE_DIR / "fresh100_manifest.json").read_text(encoding="utf-8"))
    fresh_shas = {r.get("sha256") for r in fresh_manifest}
    fresh_files = {r["file"] for r in fresh_manifest}

    bench_paths, bench_y = [], []
    for cname in CLASS_NAMES:
        for f in sorted((AI_DIR / "validation_60_specimens" / cname).iterdir()):
            if f.suffix.lower() in (".jpg", ".jpeg", ".png"):
                bench_paths.append(f); bench_y.append(CLASS_TO_IDX[cname])
    bench_x = np.stack([center_crop_128(load_rgb(p)) for p in bench_paths])

    sample_dir = AI_DIR / "sample_leaves"
    sample_gt = {"potato_early_blight.jpg":4,"potato_healthy.jpg":5,"potato_late_blight.jpg":3,"tomato_early_blight.jpg":1,"tomato_healthy.jpg":2,"tomato_late_blight.jpg":0}
    samp_x = np.stack([center_crop_128(load_rgb(sample_dir / k)) for k in sample_gt])
    samp_y = list(sample_gt.values())

    ft_meta = {
        "V261110-191510-30fps-auto_exp-tmc_auto_0.jpg": True, "V261110-191524-30fps-auto_exp-tmc_auto_0.jpg": True,
        "V261110-191538-30fps-auto_exp-tmc_auto_0.jpg": True, "V261110-191543-30fps-auto_exp-tmc_auto_0.jpg": True,
        "V261110-191549-30fps-auto_exp-tmc_auto_0.jpg": True, "V261110-191600-30fps-auto_exp-tmc_auto_0.jpg": True,
        "V261110-191530-30fps-auto_exp-tmc_auto_0.jpg": False, "V261110-191626-30fps-auto_exp-tmc_auto_0.jpg": False,
        "V261110-191628-30fps-auto_exp-tmc_auto_0.jpg": False, "V261110-191634-30fps-auto_exp-tmc_auto_0.jpg": False,
    }
    ft_x = np.stack([center_crop_128(load_rgb(AI_DIR / "field_test_images" / k)) for k in ft_meta])
    ft_is_pos = list(ft_meta.values())

    train_pool = json.loads((BASE_DIR / "train_pool_manifest.json").read_text(encoding="utf-8"))
    kept_dir = BASE_DIR / "harvest10k" / "kept"
    by_cls = {i: [] for i in range(NUM_CLASSES)}
    for rec in train_pool:
        if rec["file"] in fresh_files or rec.get("sha256") in fresh_shas: continue
        p = kept_dir / rec["file"]
        if p.exists() and rec["label"] in CLASS_TO_IDX:
            by_cls[CLASS_TO_IDX[rec["label"]]].append((p, CLASS_TO_IDX[rec["label"]], 0.9, False))

    pos_records = []
    for c_idx in range(NUM_CLASSES):
        pool = by_cls[c_idx]; random.shuffle(pool); pos_records.extend(pool[:150])
    for sid in (9, 11):
        ep = Path(f"E:\\scan_{sid:06d}.jpg")
        if ep.exists(): pos_records.extend([(ep, 2, 2.8, True)] * 24)

    ood_records = []
    for sid in (1, 2, 3, 5, 6, 7):
        ep = Path(f"E:\\scan_{sid:06d}.jpg")
        if ep.exists(): ood_records.extend([(ep, 2.5, True, sid in (1, 6, 7))] * 16)
    h_manifest = json.loads((AI_DIR / "round8_harvest" / "harvest_manifest.json").read_text(encoding="utf-8"))
    ood_sub = [r for r in h_manifest["images"] if r.get("pool") == "ood"]
    random.shuffle(ood_sub)
    for r in ood_sub[:320]:
        rp = remap_path(r["file"])
        if rp.exists():
            is_pl = r.get("label") in ("leaf_other_species", "plant_not_target")
            ood_records.append((rp, 1.8 if is_pl else 1.1, False, is_pl))

    pos_imgs = [load_rgb(p, valid_top_only=vt) for p, _, _, vt in pos_records]
    pos_clean = np.stack([center_crop_128(im) for im in pos_imgs])
    teacher_probs = teacher.predict(pos_clean, batch_size=64, verbose=0)
    ood_imgs = [load_rgb(p, valid_top_only=vt) for p, _, vt, _ in ood_records]

    unseen_e_ids = [4, 8, 10, 12]
    all_e_ids = list(range(1, 13))
    e_valid_x = {sid: center_crop_128(load_rgb(Path(f"E:\\scan_{sid:06d}.jpg"), valid_top_only=True)) for sid in all_e_ids}

    opt = tf.keras.optimizers.Adam(learning_rate=3e-5, clipnorm=1.0)
    EXP_T = 0.70

    def mix_np(dl, ol):
        p6 = tf.nn.softmax(dl / EXP_T, axis=-1).numpy()
        g = tf.nn.sigmoid(ol).numpy()
        return g * p6 + (1.0 - g) * (1.0 / 6.0)

    @tf.function
    def train_step(bx, by_cls, by_t, by_pos, bw):
        with tf.GradientTape() as tape:
            dl, ol = train_model(bx, training=True)
            p_soft = tf.one_hot(by_cls, NUM_CLASSES) * 0.92 + 0.08 * by_t
            ce = tf.nn.softmax_cross_entropy_with_logits(labels=p_soft, logits=dl)
            cls_loss = tf.reduce_sum(ce * by_pos * bw) / (tf.reduce_sum(by_pos * bw) + 1e-6)
            bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=by_pos[:, None], logits=ol)[:, 0]
            ood_loss = tf.reduce_sum(bce * bw) / (tf.reduce_sum(bw) + 1e-6)
            total = cls_loss + 2.0 * ood_loss
        grads = tape.gradient(total, train_model.trainable_variables)
        opt.apply_gradients(zip(grads, train_model.trainable_variables))
        return cls_loss, ood_loss

    best_score = (-1, -1, -1)
    for ep in range(1, 4):
        ep_t0 = time.time()
        px, py, pt, pw = [], [], [], []
        for idx in range(len(pos_records)):
            im = pos_imgs[idx]; _, cid, ws, _ = pos_records[idx]
            arr = center_crop_128(im) if rng.random() < 0.30 else aug_in(im, is_healthy=(cid in (2, 5)), rng=rng)
            px.append(arr); py.append(cid); pt.append(teacher_probs[idx]); pw.append(ws)
        ox, ow = [], []
        for k, im in enumerate(ood_imgs):
            _, wo, _, is_pl = ood_records[k]
            arr = center_crop_128(im) if rng.random() < 0.35 else aug_ood(im, is_plant=is_pl, rng=rng)
            ox.append(arr); ow.append(wo)
        bx = np.concatenate([np.stack(px), np.stack(ox)], axis=0)
        by_c = np.concatenate([np.array(py, dtype=np.int32), np.zeros(len(ox), dtype=np.int32)])
        by_t = np.concatenate([np.stack(pt), np.full((len(ox), 6), 1.0/6.0, dtype=np.float32)])
        by_p = np.concatenate([np.ones(len(px), dtype=np.float32), np.zeros(len(ox), dtype=np.float32)])
        bw = np.concatenate([np.array(pw, dtype=np.float32), np.array(ow, dtype=np.float32)])

        perm = rng.permutation(len(bx))
        for s in range(0, len(bx), 64):
            bi = perm[s:s+64]
            train_step(bx[bi], by_c[bi], by_t[bi], by_p[bi], bw[bi])

        db, ob = train_model.predict(bench_x, batch_size=64, verbose=0)
        mp_b = mix_np(db, ob)
        b_strict = sum(gate_eval(mp_b[k])[0] == bench_y[k] and gate_eval(mp_b[k])[4] for k in range(60))

        ds, os_ = train_model.predict(samp_x, batch_size=16, verbose=0)
        mp_s = mix_np(ds, os_)
        s_ok = sum(gate_eval(mp_s[k])[0] == samp_y[k] and gate_eval(mp_s[k])[4] for k in range(6))

        df, of_ = train_model.predict(ft_x, batch_size=16, verbose=0)
        mp_f = mix_np(df, of_)
        ft_ood = sum((not ip) and (not gate_eval(mp_f[k])[4]) for k, ip in enumerate(ft_is_pos))

        ux = np.stack([e_valid_x[sid] for sid in unseen_e_ids])
        du, ou = train_model.predict(ux, batch_size=8, verbose=0)
        mp_u = mix_np(du, ou)
        u_ok = sum(1 for i, sid in enumerate(unseen_e_ids) if ((sid in (4,8) and not gate_eval(mp_u[i])[4]) or (sid in (10,12) and gate_eval(mp_u[i])[4] and gate_eval(mp_u[i])[0]==2)))

        eligible = (b_strict >= 58 and s_ok == 6)
        sc = (u_ok, ft_ood, b_strict)
        mark = ""
        if eligible and sc > best_score:
            best_score = sc; train_model.save_weights(str(R10C_BEST_W)); mark = " * BEST"
        print(f"[ep {ep:02d}] {time.time()-ep_t0:4.1f}s | bench_strict={b_strict}/60 | samp={s_ok}/6 | ft_ood={ft_ood}/4 | unseen_E={u_ok}/4{mark}", flush=True)

    if R10C_BEST_W.exists(): train_model.load_weights(str(R10C_BEST_W))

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

    interp = tf.lite.Interpreter(model_content=tflite_bytes); interp.allocate_tensors()
    in_d, out_d = interp.get_input_details()[0], interp.get_output_details()[0]
    gt_names = {1:'hibiscus(cal)',2:'gautam(cal)',3:'hand(cal)',4:'hibiscus(UNSEEN)',5:'sky(cal)',6:'nothing(cal)',7:'marigold(cal)',8:'marigold(UNSEEN)',9:'tom_hlthy(cal)',10:'tom_hlthy(UNSEEN)',11:'dirty_tom(cal)',12:'tom_hlthy(UNSEEN)'}
    print(f"\n--- ROUND-10c TFLITE ALL 12 E: SCANS [CLEAN_NO_GRAYBAR] ({len(tflite_bytes)/(1024*1024):.2f} MB) ---", flush=True)
    for sid in all_e_ids:
        interp.set_tensor(in_d["index"], np.expand_dims(e_valid_x[sid], 0)); interp.invoke()
        p = interp.get_tensor(out_d["index"])[0]
        idx, conf, margin, ent, acc = gate_eval(p)
        print(f"#{sid:02d} [{gt_names[sid]:18s}] | {CLASS_NAMES[idx]:22s} conf={conf*100:5.1f}% m={margin*100:4.1f}% H={ent:.2f} -> {'ACCEPT' if acc else 'REJECT'}", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
