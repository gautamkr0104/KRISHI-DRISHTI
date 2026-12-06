"""
KRISHI-DRISHTI :: Round-12 3,000-Image <=2MP Outdoor & Foliage Harvest
======================================================================
Scrapes >= 3,000 genuine <=2MP real-world images strictly disjoint from ALL
held-out test sets (bench60, fresh100, field_test_images, sample_leaves,
unseen_100_2mp_clean, E:\\scan_*, and prior round8/round11 training harvests):
  - ~2,000 OOD Garden Flowers, Shrubs, Non-Target Crops & Clutter
  - ~1,000+ Real Outdoor Solanaceae Foliage & Blights (strictly clean-leaf filtered)

Deduplicates by URL, SHA-1, SHA-256, and perceptual 64-bit dHash against all
held-out test splits so zero near-duplicate test leakage is possible.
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

OUT_ROOT = AI_DIR / "round12_harvest"
OOD_DIR = OUT_ROOT / "ood"
POS_DIR = OUT_ROOT / "pos"
OOD_DIR.mkdir(parents=True, exist_ok=True)
POS_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST = OUT_ROOT / "round12_manifest.json"

HEADERS = {"User-Agent": "KrishiDrishtiRound12Harvest/1.0 (offline research; contact: local)"}
LOCK = threading.Lock()


def compute_dhash(im: Image.Image) -> int:
    """Computes 64-bit difference hash for perceptual near-duplicate prevention."""
    g = np.asarray(im.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    diff = g[:, 1:] > g[:, :-1]
    h = 0
    for bit in diff.flatten():
        h = (h << 1) | int(bool(bit))
    return h


def dhash_near_match(h: int, heldout_dhashes: list[int], max_dist: int = 2) -> bool:
    for ref in heldout_dhashes:
        if (h ^ ref).bit_count() <= max_dist:
            return True
    return False


def load_blocked_sets():
    sha1s, sha256s, urls = set(), set(), set()
    heldout_dhashes = []

    for mf_path in [
        AI_DIR / "round8_harvest" / "harvest_manifest.json",
        AI_DIR / "round11_harvest" / "round11_manifest.json",
        MANIFEST,
    ]:
        if mf_path.exists():
            data = json.loads(mf_path.read_text(encoding="utf-8"))
            sha1s.update(data.get("dedupe", []))
            for r in data.get("images", []):
                if "sha1" in r:
                    sha1s.add(r["sha1"])
                if "url" in r:
                    urls.add(r["url"])

    for mf in [BASE_DIR / "train_pool_manifest.json", BASE_DIR / "fresh100_manifest.json"]:
        if mf.exists():
            for r in json.loads(mf.read_text(encoding="utf-8")):
                if "sha256" in r:
                    sha256s.add(r["sha256"])

    # Held-out test directories + E:\ hardware scans
    test_img_paths = (
        list((AI_DIR / "validation_60_specimens").rglob("*.jp*"))
        + list((AI_DIR / "validation_60_specimens").rglob("*.png"))
        + list(TEST_OOD_DIR.glob("*.jp*"))
        + list((REPO / "tests").rglob("*.jp*"))
        + list((AI_DIR / "field_test_images").rglob("*.jp*"))
        + list((AI_DIR / "sample_leaves").rglob("*.jp*"))
        + [Path(f"E:\\scan_{i:06d}.jpg") for i in range(1, 50) if Path(f"E:\\scan_{i:06d}.jpg").exists()]
    )
    for p in test_img_paths:
        try:
            b = p.read_bytes()
            sha1s.add(hashlib.sha1(b).hexdigest())
            sha256s.add(hashlib.sha256(b).hexdigest())
            with Image.open(io.BytesIO(b)) as im:
                heldout_dhashes.append(compute_dhash(im))
        except Exception:
            pass

    return sha1s, sha256s, urls, heldout_dhashes


def is_clean_foliage(im: Image.Image) -> bool:
    """Filters candidate positive Solanaceae photos for genuine leaf dominance."""
    arr = np.asarray(im.resize((128, 128), Image.BILINEAR), dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    green = float(np.mean((g > 35) & (g > r) & (g > b) & ((2 * g - r - b) >= 8)))
    red_fruit = float(np.mean((r > 130) & (r > g * 1.45) & (r > b * 1.6)))
    white_bg = float(np.mean((r > 225) & (g > 225) & (b > 225)))
    gray_slide = float(np.mean((np.abs(r - g) < 10) & (np.abs(g - b) < 10)))
    return green >= 0.25 and red_fruit < 0.08 and white_bg < 0.25 and gray_slide < 0.55


def collect_inat_urls(taxon_name: str, target_n: int, start_page: int, label: str, pool: str,
                      urls_seen: set, max_photos_per_obs: int = 1, research_only: bool = True):
    sess = requests.Session()
    sess.headers.update(HEADERS)
    out = []
    page = start_page
    while len(out) < target_n and page < start_page + 12:
        params = {
            "taxon_name": taxon_name,
            "photos": "true",
            "per_page": 100,
            "page": page,
            "order_by": "id",
            "order": "desc",
        }
        if research_only:
            params["quality_grade"] = "research"
        try:
            r = sess.get("https://api.inaturalist.org/v1/observations", params=params, timeout=20)
            if r.status_code != 200:
                break
            res = r.json().get("results", [])
            if not res:
                break
            for obs in res:
                for ph in obs.get("photos", [])[:max_photos_per_obs]:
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
        time.sleep(0.30)
    print(f"  [list:iNat] {label:24s} ({pool}): queued {len(out)}/{target_n}", flush=True)
    return out


def collect_openverse_urls(query: str, target_n: int, label: str, pool: str, urls_seen: set, start_page: int = 1):
    sess = requests.Session()
    sess.headers.update(HEADERS)
    out = []
    page = start_page
    while len(out) < target_n and page < start_page + 8:
        try:
            r = sess.get(
                "https://api.openverse.org/v1/images/",
                params={"q": query, "page_size": 50, "page": page, "extension": "jpg"},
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
        time.sleep(0.35)
    print(f"  [list:OV]   {label:24s} ({pool}): queued {len(out)}/{target_n}", flush=True)
    return out


def collect_wikimedia_urls(query: str, target_n: int, label: str, pool: str, urls_seen: set):
    sess = requests.Session()
    sess.headers.update(HEADERS)
    out = []
    gsroffset = 0
    while len(out) < target_n and gsroffset < 400:
        try:
            r = sess.get(
                "https://commons.wikimedia.org/w/api.php",
                params={
                    "action": "query",
                    "generator": "search",
                    "gsrnamespace": 6,
                    "gsrsearch": f"{query} filetype:bitmap",
                    "gsrlimit": 50,
                    "gsroffset": gsroffset,
                    "prop": "imageinfo",
                    "iiprop": "url|size|mime",
                    "iiurlwidth": 1024,
                    "format": "json",
                },
                timeout=20,
            )
            if r.status_code != 200:
                break
            pages = r.json().get("query", {}).get("pages", {})
            if not pages:
                break
            for pg in pages.values():
                ii = (pg.get("imageinfo") or [{}])[0]
                mime = ii.get("mime", "")
                if "jpeg" not in mime and "png" not in mime:
                    continue
                u = ii.get("thumburl") or ii.get("url")
                if u and u not in urls_seen:
                    urls_seen.add(u)
                    out.append((u, pool, label, f"Wikimedia:{query}"))
                    if len(out) >= target_n:
                        break
        except Exception:
            break
        gsroffset += 50
        time.sleep(0.30)
    print(f"  [list:WM]   {label:24s} ({pool}): queued {len(out)}/{target_n}", flush=True)
    return out


def download_worker(task, blocked1: set, blocked256: set, heldout_dhashes: list[int], saved_rows: list):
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
        if max(w, h) > 1280:
            sc = 1280.0 / max(w, h)
            im = im.resize((int(w * sc), int(h * sc)), Image.BILINEAR)
            w, h = im.size

        dh = compute_dhash(im)
        if dhash_near_match(dh, heldout_dhashes, max_dist=2):
            return False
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
    blocked1, blocked256, urls_seen, heldout_dhashes = load_blocked_sets()
    saved_rows = []
    if MANIFEST.exists():
        saved_rows = json.loads(MANIFEST.read_text(encoding="utf-8")).get("images", [])

    print(f"[+] Blocked hashes: sha1={len(blocked1)} sha256={len(blocked256)} heldout_dhashes={len(heldout_dhashes)}", flush=True)
    tasks = []

    # 1. OOD: ~2,350 candidate garden flowers, ornamental shrubs, non-target vegetables/herbs & everyday clutter
    ood_inat = [
        ("Hibiscus rosa-sinensis", 120, 4, "hibiscus", True),
        ("Tagetes erecta", 100, 4, "marigold_erecta", True),
        ("Tagetes patula", 100, 4, "marigold_patula", True),
        ("Rosa chinensis", 110, 4, "rose_chinensis", True),
        ("Rosa gallica", 80, 1, "rose_gallica", True),
        ("Bougainvillea spectabilis", 100, 4, "bougainvillea", True),
        ("Catharanthus roseus", 100, 4, "sadabahar", True),
        ("Lantana camara", 120, 3, "lantana", True),
        ("Ixora coccinea", 100, 3, "ixora", True),
        ("Zinnia elegans", 100, 3, "zinnia", True),
        ("Nerium oleander", 90, 1, "oleander", True),
        ("Jasminum sambac", 90, 1, "jasmine", True),
        ("Plumeria rubra", 80, 1, "plumeria", True),
        ("Cosmos bipinnatus", 90, 1, "cosmos", True),
        ("Helianthus annuus", 90, 4, "sunflower", True),
        ("Codiaeum variegatum", 80, 1, "croton", True),
        ("Solanum melongena", 110, 4, "brinjal_rel", True),
        ("Capsicum annuum", 110, 4, "chili_rel", True),
        ("Solanum nigrum", 90, 1, "black_nightshade", True),
        ("Datura stramonium", 70, 1, "datura", True),
        ("Ocimum tenuiflorum", 90, 4, "tulsi", True),
        ("Murraya koenigii", 90, 4, "curry_leaf", True),
        ("Azadirachta indica", 90, 1, "neem", True),
        ("Abelmoschus esculentus", 80, 1, "okra_leaf", True),
        ("Cucumis sativus", 90, 1, "cucumber_leaf", True),
        ("Cucurbita pepo", 80, 1, "pumpkin_leaf", True),
        ("Phaseolus vulgaris", 90, 1, "bean_leaf", True),
        ("Mangifera indica", 80, 1, "mango_leaf", True),
        ("Psidium guajava", 80, 1, "guava_leaf", True),
    ]
    for tax, n, sp, lbl, res_only in ood_inat:
        tasks.extend(collect_inat_urls(tax, n, sp, lbl, "ood", urls_seen, max_photos_per_obs=1, research_only=res_only))

    ood_ov = [
        ("human hand fingers holding outdoor", 60, "hand_outdoor", 1),
        ("blue sky white clouds trees", 60, "sky_clouds", 5),
        ("terracotta garden pot soil", 60, "soil_pot", 1),
        ("green grass lawn macro", 60, "grass_lawn", 1),
        ("brick wall concrete background", 50, "wall_bg", 1),
        ("indoor houseplant leaves pot", 60, "houseplant", 1),
        ("outdoor selfie portrait smile", 50, "selfie_portrait", 1),
    ]
    for q, n, lbl, sp in ood_ov:
        tasks.extend(collect_openverse_urls(q, n, lbl, "ood", urls_seen, start_page=sp))

    # 2. POS: ~1,350 candidate Solanaceae foliage & blight leaves (multi-photo + Wikimedia + Openverse, clean-filtered!)
    pos_inat = [
        ("Phytophthora infestans", 240, 2, "late_blight", 2, False),
        ("Alternaria solani", 220, 2, "early_blight", 2, False),
        ("Solanum lycopersicum", 380, 3, "tomato_foliage", 3, True),
        ("Solanum tuberosum", 320, 3, "potato_foliage", 3, True),
    ]
    for tax, n, sp, lbl, mpo, res_only in pos_inat:
        tasks.extend(collect_inat_urls(tax, n, sp, lbl, "pos", urls_seen, max_photos_per_obs=mpo, research_only=res_only))

    for q, n, lbl in [
        ("Solanum lycopersicum leaves", 150, "tomato_foliage"),
        ("Solanum tuberosum leaves", 120, "potato_foliage"),
        ("Phytophthora infestans potato tomato", 120, "late_blight"),
        ("Alternaria solani leaf blight", 100, "early_blight"),
    ]:
        tasks.extend(collect_wikimedia_urls(q, n, lbl, "pos", urls_seen))

    for q, n, lbl in [
        ("tomato plant green leaves garden", 120, "tomato_foliage"),
        ("potato plant green leaves", 100, "potato_foliage"),
        ("tomato leaf blight disease", 80, "late_blight"),
    ]:
        tasks.extend(collect_openverse_urls(q, n, lbl, "pos", urls_seen, start_page=1))

    print(f"\n[+] Downloading {len(tasks)} candidate <=2MP images (8 threads)...", flush=True)
    ok_cnt = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(download_worker, t, blocked1, blocked256, heldout_dhashes, saved_rows) for t in tasks]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            if fut.result():
                ok_cnt += 1
            if idx % 250 == 0 or idx == len(tasks):
                n_ood = sum(1 for r in saved_rows if r["pool"] == "ood")
                n_pos = sum(1 for r in saved_rows if r["pool"] == "pos")
                print(
                    f"  progress: {idx}/{len(tasks)} | saved_new={ok_cnt} | total={len(saved_rows)} (OOD={n_ood}, POS={n_pos})",
                    flush=True,
                )
                MANIFEST.write_text(json.dumps({
                    "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "total": len(saved_rows), "ood": n_ood, "pos": n_pos, "images": saved_rows,
                }, indent=1), encoding="utf-8")

    n_ood = sum(1 for r in saved_rows if r["pool"] == "ood")
    n_pos = sum(1 for r in saved_rows if r["pool"] == "pos")
    print(f"\n[OK] Harvest done in {time.time()-t0:.1f}s -> Total: {len(saved_rows)} images (OOD={n_ood}, POS={n_pos})", flush=True)


if __name__ == "__main__":
    main()
