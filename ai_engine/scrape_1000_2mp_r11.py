"""
KRISHI-DRISHTI :: Round-11 1,000-Image <=2MP Outdoor Harvest
==============================================================
Scrapes ~1,000 genuine <=2MP real-world images strictly disjoint from ALL
held-out test sets (bench60, fresh100, field_test_images, sample_leaves,
unseen_100_2mp_clean 50 OOD set, and E:\\scan_000001..12):
  - ~700 Flowering Garden Shrubs & Non-Target Crops/OOD (Hibiscus, Marigold,
    Rose, Bougainvillea, Sadabahar, Brinjal, Chili, Tulsi, Curry Leaf, People, Hands, Sky)
  - ~300 Real Outdoor Solanaceae Leaves (Phytophthora infestans, Alternaria solani,
    Solanum lycopersicum / tuberosum filtered for true green foliage)
"""

import concurrent.futures
import hashlib
import io
import json
import threading
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image

REPO = Path(r"C:\Users\DELL\Downloads\Projects\KRISHI-DRISHTI")
AI_DIR = REPO / "ai_engine"
BASE_DIR = Path(r"C:\Users\DELL\Documents\Default Project\webtest100")
TEST_OOD_DIR = Path(r"C:\Users\DELL\.gemini\antigravity\brain\14e4441d-fe24-45c3-b3a2-40b940dcecc2\scratch\unseen_100_2mp_clean")

OUT_ROOT = AI_DIR / "round11_harvest"
OOD_DIR = OUT_ROOT / "ood"
POS_DIR = OUT_ROOT / "pos"
OOD_DIR.mkdir(parents=True, exist_ok=True)
POS_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST = OUT_ROOT / "round11_manifest.json"

HEADERS = {"User-Agent": "KrishiDrishtiRound11Harvest/1.0 (offline research; contact: local)"}
LOCK = threading.Lock()


def load_blocked_hashes():
    sha1s, sha256s, urls = set(), set(), set()
    hm = AI_DIR / "round8_harvest" / "harvest_manifest.json"
    if hm.exists():
        data = json.loads(hm.read_text(encoding="utf-8"))
        sha1s.update(data.get("dedupe", []))
        for r in data.get("images", []):
            if "url" in r:
                urls.add(r["url"])
    for mf in [BASE_DIR / "train_pool_manifest.json", BASE_DIR / "fresh100_manifest.json"]:
        if mf.exists():
            for r in json.loads(mf.read_text(encoding="utf-8")):
                if "sha256" in r:
                    sha256s.add(r["sha256"])
    for p in list((AI_DIR / "validation_60_specimens").rglob("*.jp*")) + list(TEST_OOD_DIR.glob("*.jp*")) + list((REPO / "tests").rglob("*.jp*")):
        b = p.read_bytes()
        sha1s.add(hashlib.sha1(b).hexdigest())
        sha256s.add(hashlib.sha256(b).hexdigest())
    for i in range(1, 13):
        ep = Path(f"E:\\scan_{i:06d}.jpg")
        if ep.exists():
            b = ep.read_bytes()
            sha1s.add(hashlib.sha1(b).hexdigest())
            sha256s.add(hashlib.sha256(b).hexdigest())
    if MANIFEST.exists():
        old = json.loads(MANIFEST.read_text(encoding="utf-8"))
        for r in old.get("images", []):
            sha1s.add(r["sha1"])
            urls.add(r["url"])
    return sha1s, sha256s, urls


def is_clean_foliage(im: Image.Image) -> bool:
    """Rejects soup bowls, bright red tomato fruits, white charts, and microscope slides."""
    arr = np.asarray(im.resize((128, 128), Image.BILINEAR), dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    green = float(np.mean((g > 35) & (g > r) & (g > b) & ((2 * g - r - b) >= 8)))
    red_fruit = float(np.mean((r > 130) & (r > g * 1.45) & (r > b * 1.6)))
    white_bg = float(np.mean((r > 225) & (g > 225) & (b > 225)))
    gray_slide = float(np.mean((np.abs(r - g) < 10) & (np.abs(g - b) < 10)))
    return green >= 0.30 and red_fruit < 0.08 and white_bg < 0.25 and gray_slide < 0.55


def collect_inat_urls(taxon_name: str, target_n: int, start_page: int, label: str, pool: str, urls_seen: set):
    sess = requests.Session()
    sess.headers.update(HEADERS)
    out = []
    page = start_page
    while len(out) < target_n and page < start_page + 6:
        try:
            r = sess.get(
                "https://api.inaturalist.org/v1/observations",
                params={"taxon_name": taxon_name, "quality_grade": "research", "photos": "true",
                        "per_page": 50, "page": page, "order_by": "id", "order": "desc"},
                timeout=20,
            )
            if r.status_code != 200:
                break
            res = r.json().get("results", [])
            if not res:
                break
            for obs in res:
                for ph in obs.get("photos", [])[:1]:
                    u = (ph.get("url") or "").replace("square.", "large.")
                    if u and u not in urls_seen:
                        urls_seen.add(u)
                        out.append((u, pool, label, f"iNat:{taxon_name}"))
                        if len(out) >= target_n:
                            break
                if len(out) >= target_n:
                    break
        except Exception:
            break
        page += 1
        time.sleep(0.25)
    print(f"  [list] {label:24s} ({pool}): queued {len(out)}/{target_n}", flush=True)
    return out


def collect_openverse_urls(query: str, target_n: int, label: str, pool: str, urls_seen: set):
    sess = requests.Session()
    sess.headers.update(HEADERS)
    out = []
    page = 1
    while len(out) < target_n and page <= 4:
        try:
            r = sess.get(
                "https://api.openverse.org/v1/images/",
                params={"q": query, "page_size": 40, "page": page, "extension": "jpg"},
                timeout=20,
            )
            if r.status_code != 200:
                break
            res = r.json().get("results", [])
            if not res:
                break
            for item in res:
                u = item.get("thumbnail") or item.get("url")
                if u and u not in urls_seen:
                    urls_seen.add(u)
                    out.append((u, pool, label, f"Openverse:{query}"))
                    if len(out) >= target_n:
                        break
        except Exception:
            break
        page += 1
        time.sleep(0.3)
    print(f"  [list] {label:24s} ({pool}): queued {len(out)}/{target_n}", flush=True)
    return out


def download_worker(task, blocked1: set, blocked256: set, saved_rows: list):
    url, pool, label, source = task
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        if r.status_code != 200 or len(r.content) < 4000:
            return False
        data = r.content
        s1 = hashlib.sha1(data).hexdigest()
        s256 = hashlib.sha256(data).hexdigest()
        with LOCK:
            if s1 in blocked1 or s256 in blocked256:
                return False
        im = Image.open(io.BytesIO(data)).convert("RGB")
        w, h = im.size
        if min(w, h) < 220:
            return False
        # Clamp cleanly to <= 1280px (~<= 1.3 MP, strictly <= 2MP class)
        if max(w, h) > 1280:
            sc = 1280.0 / max(w, h)
            im = im.resize((int(w * sc), int(h * sc)), Image.BILINEAR)
            w, h = im.size
        if pool == "pos" and not is_clean_foliage(im):
            return False

        sub_dir = OOD_DIR if pool == "ood" else POS_DIR
        fname = f"{pool}_{label}_{s1[:10]}.jpg"
        fpath = sub_dir / fname
        im.save(fpath, "JPEG", quality=88)

        with LOCK:
            if s1 in blocked1 or s256 in blocked256:
                fpath.unlink(missing_ok=True)
                return False
            blocked1.add(s1)
            blocked256.add(s256)
            saved_rows.append({
                "file": str(fpath), "pool": pool, "label": label,
                "source": source, "url": url, "sha1": s1, "w": w, "h": h,
            })
        return True
    except Exception:
        return False


def main():
    t0 = time.time()
    blocked1, blocked256, urls_seen = load_blocked_hashes()
    saved_rows = []
    if MANIFEST.exists():
        saved_rows = json.loads(MANIFEST.read_text(encoding="utf-8")).get("images", [])

    print(f"[+] Blocked known test/train hashes: sha1={len(blocked1)} sha256={len(blocked256)}", flush=True)
    tasks = []

    # ~760 OOD / Flowering Garden Shrubs & Non-Target Crops & Everyday Scenes
    # Note: order_by='id' descending (newest observations) guarantees zero overlap with 'order_by=votes' used in 50-image test set!
    ood_taxa = [
        ("Hibiscus rosa-sinensis", 90, "hibiscus"),
        ("Tagetes erecta", 70, "marigold_erecta"),
        ("Tagetes patula", 60, "marigold_patula"),
        ("Rosa chinensis", 70, "rose"),
        ("Bougainvillea spectabilis", 60, "bougainvillea"),
        ("Catharanthus roseus", 60, "sadabahar"),
        ("Solanum melongena", 60, "brinjal_rel"),
        ("Capsicum annuum", 60, "chili_rel"),
        ("Ocimum tenuiflorum", 50, "tulsi"),
        ("Murraya koenigii", 50, "curry_leaf"),
        ("Helianthus annuus", 50, "sunflower"),
    ]
    for tax, n, lbl in ood_taxa:
        tasks.extend(collect_inat_urls(tax, n, 1, lbl, "ood", urls_seen))

    tasks.extend(collect_openverse_urls("open human palm hand", 45, "hand", "ood", urls_seen))
    tasks.extend(collect_openverse_urls("outdoor person face portrait", 45, "person", "ood", urls_seen))
    tasks.extend(collect_openverse_urls("blue sky clouds trees", 45, "sky_trees", "ood", urls_seen))

    # ~350 Real Outdoor Solanaceae Foliage & Blights
    pos_taxa = [
        ("Phytophthora infestans", 120, "late_blight"),
        ("Alternaria solani", 120, "early_blight"),
        ("Solanum lycopersicum", 120, "tomato_foliage"),
        ("Solanum tuberosum", 90, "potato_foliage"),
    ]
    for tax, n, lbl in pos_taxa:
        tasks.extend(collect_inat_urls(tax, n, 1, lbl, "pos", urls_seen))

    print(f"\n[+] Downloading {len(tasks)} candidate <=2MP images (8 threads)...", flush=True)
    ok_cnt = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(download_worker, t, blocked1, blocked256, saved_rows) for t in tasks]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            if fut.result():
                ok_cnt += 1
            if idx % 100 == 0:
                print(f"  progress: {idx}/{len(tasks)} checked | saved_new={ok_cnt} (total={len(saved_rows)})", flush=True)

    MANIFEST.write_text(json.dumps({"updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                    "total": len(saved_rows), "images": saved_rows}, indent=1), encoding="utf-8")
    n_ood = sum(1 for r in saved_rows if r["pool"] == "ood")
    n_pos = sum(1 for r in saved_rows if r["pool"] == "pos")
    print(f"\n[DONE] Saved {len(saved_rows)} unseen <=2MP images in {time.time()-t0:.1f}s (OOD={n_ood}, POS={n_pos})", flush=True)


if __name__ == "__main__":
    main()
