"""
KRISHI-DRISHTI :: Round-13 6,000-Image <=2MP Outdoor & Foliage Harvest
======================================================================
Scrapes >= 6,000 genuine <=2MP real-world images strictly disjoint from ALL
prior harvests (round8, round11, round12, harvest10k) and ALL held-out test
sets (bench60, fresh100, field_test_images, sample_leaves, unseen_100_2mp_clean,
and E:\\scan_*):
  - ~3,800 OOD Garden Flowers, Shrubs, Non-Target Crops & Everyday Scenes
  - ~2,200+ Real Outdoor Solanaceae Foliage & Blights (clean-foliage filtered)

Deduplicates by URL, SHA-1, SHA-256, and perceptual 64-bit dHash against all
held-out test partitions. Also saves incremental manifest every 250 downloads.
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

OUT_ROOT = AI_DIR / "round13_harvest"
OOD_DIR = OUT_ROOT / "ood"
POS_DIR = OUT_ROOT / "pos"
OOD_DIR.mkdir(parents=True, exist_ok=True)
POS_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST = OUT_ROOT / "round13_manifest.json"

HEADERS = {"User-Agent": "KrishiDrishtiRound13Harvest/1.0 (offline research; contact: local)"}
LOCK = threading.Lock()


def compute_dhash(im: Image.Image) -> int:
    """Computes 64-bit difference hash for near-duplicate rejection."""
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
        AI_DIR / "round12_harvest" / "round12_manifest.json",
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


def collect_inat_urls(
    taxon_name: str, target_n: int, start_page: int, label: str, pool: str,
    urls_seen: set, max_photos_per_obs: int = 1, research_only: bool = True,
    order: str = "desc", max_pages: int = 14,
):
    sess = requests.Session()
    sess.headers.update(HEADERS)
    out = []
    page = start_page
    while len(out) < target_n and page < start_page + max_pages:
        params = {
            "taxon_name": taxon_name,
            "photos": "true",
            "per_page": 100,
            "page": page,
            "order_by": "id",
            "order": order,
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
                    u = (ph.get("url") or "").replace("square.", "medium.")
                    if u:
                        with LOCK:
                            if u not in urls_seen:
                                urls_seen.add(u)
                                out.append((u, pool, label, f"iNat:{taxon_name}:{order}"))
                                if len(out) >= target_n:
                                    break
                if len(out) >= target_n:
                    break
        except Exception:
            break
        page += 1
        time.sleep(0.28)
    print(f"  [list:iNat] {label:24s} ({pool},{order}): queued {len(out)}/{target_n}", flush=True)
    return out


def collect_wikimedia_urls(query: str, target_n: int, label: str, pool: str, urls_seen: set, max_offset: int = 500):
    sess = requests.Session()
    sess.headers.update(HEADERS)
    out = []
    gsroffset = 0
    while len(out) < target_n and gsroffset < max_offset:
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
                if u:
                    with LOCK:
                        if u not in urls_seen:
                            urls_seen.add(u)
                            out.append((u, pool, label, f"Wikimedia:{query}"))
                            if len(out) >= target_n:
                                break
        except Exception:
            break
        gsroffset += 50
        time.sleep(0.28)
    print(f"  [list:WM]   {label:24s} ({pool}): queued {len(out)}/{target_n}", flush=True)
    return out


_TLS = threading.local()


def _get_sess() -> requests.Session:
    if not hasattr(_TLS, "sess"):
        s = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32)
        s.mount("https://", adapter)
        s.mount("http://", adapter)
        s.headers.update(HEADERS)
        _TLS.sess = s
    return _TLS.sess


def download_worker(task, blocked1: set, blocked256: set, heldout_dhashes: list[int], saved_rows: list):
    url, pool, label, source = task
    try:
        r = _get_sess().get(url, timeout=(5, 8))
        if r.status_code != 200 or len(r.content) < 3500:
            return False
        data = r.content
        s1 = hashlib.sha1(data).hexdigest()
        s256 = hashlib.sha256(data).hexdigest()
        with LOCK:
            if s1 in blocked1 or s256 in blocked256:
                return False

        im = Image.open(io.BytesIO(data)).convert("RGB")
        w, h = im.size
        if min(w, h) < 200:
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
    known_files = {r["file"] for r in saved_rows}
    for sub, pl in [(OOD_DIR, "ood"), (POS_DIR, "pos")]:
        for fp in sub.glob("*.jpg"):
            if str(fp) not in known_files:
                try:
                    b = fp.read_bytes()
                    s1 = hashlib.sha1(b).hexdigest()
                    blocked1.add(s1)
                    blocked256.add(hashlib.sha256(b).hexdigest())
                    lbl = fp.stem[len(pl) + 1:].rsplit("_", 1)[0]
                    with Image.open(io.BytesIO(b)) as im:
                        w, h = im.size
                    saved_rows.append({"file": str(fp), "pool": pl, "label": lbl, "source": "resumed", "url": "", "sha1": s1, "w": w, "h": h})
                except Exception:
                    pass

    print(
        f"[+] Blocked sets: sha1={len(blocked1)} sha256={len(blocked256)} heldout_dhashes={len(heldout_dhashes)} | "
        f"already_saved={len(saved_rows)}",
        flush=True,
    )
    queue_cache = OUT_ROOT / "_queued_tasks.json"
    if queue_cache.exists():
        tasks = json.loads(queue_cache.read_text(encoding="utf-8"))
        print(f"[+] Loaded cached candidate queue: {len(tasks)} URLs", flush=True)
    else:
        tasks = []
        ood_inat = [
            ("Hibiscus rosa-sinensis", 160, 1, "hibiscus", True, "asc"),
            ("Tagetes erecta", 130, 1, "marigold_erecta", True, "asc"),
            ("Tagetes patula", 130, 1, "marigold_patula", True, "asc"),
            ("Rosa", 180, 3, "rose_genus", True, "desc"),
            ("Bougainvillea", 160, 1, "bougainvillea", True, "asc"),
            ("Catharanthus roseus", 130, 1, "sadabahar", True, "asc"),
            ("Lantana camara", 160, 1, "lantana", True, "asc"),
            ("Ixora coccinea", 130, 1, "ixora", True, "asc"),
            ("Zinnia", 140, 1, "zinnia_genus", True, "desc"),
            ("Nerium oleander", 130, 1, "oleander", True, "asc"),
            ("Jasminum", 130, 1, "jasmine_genus", True, "desc"),
            ("Dahlia", 130, 1, "dahlia", True, "desc"),
            ("Chrysanthemum", 130, 1, "chrysanthemum", True, "desc"),
            ("Petunia", 120, 1, "petunia", True, "desc"),
            ("Impatiens balsamina", 110, 1, "balsam", True, "desc"),
            ("Portulaca grandiflora", 110, 1, "portulaca", True, "desc"),
            ("Allamanda cathartica", 100, 1, "allamanda", True, "desc"),
            ("Cosmos", 130, 1, "cosmos_genus", True, "asc"),
            ("Helianthus annuus", 130, 1, "sunflower", True, "asc"),
            ("Zea mays", 130, 1, "maize_corn", True, "desc"),
            ("Oryza sativa", 120, 1, "rice_paddy", True, "desc"),
            ("Carica papaya", 120, 1, "papaya_leaf", True, "desc"),
            ("Citrus limon", 120, 1, "lemon_leaf", True, "desc"),
            ("Musa acuminata", 110, 1, "banana_leaf", True, "desc"),
            ("Brassica oleracea", 120, 1, "cabbage_leaf", True, "desc"),
            ("Coriandrum sativum", 110, 1, "coriander", True, "desc"),
            ("Spinacia oleracea", 100, 1, "spinach", True, "desc"),
            ("Solanum melongena", 130, 1, "brinjal_rel", True, "asc"),
            ("Capsicum annuum", 130, 1, "chili_rel", True, "asc"),
            ("Solanum nigrum", 110, 1, "black_nightshade", True, "asc"),
            ("Ocimum tenuiflorum", 110, 1, "tulsi", True, "asc"),
            ("Murraya koenigii", 110, 1, "curry_leaf", True, "asc"),
            ("Azadirachta indica", 110, 1, "neem", True, "asc"),
        ]
        ood_wm = [
            ("human hand fingers holding", 90, "hand_wm"),
            ("portrait face outdoor smile", 90, "person_wm"),
            ("blue sky white clouds", 90, "sky_wm"),
            ("garden soil compost dirt", 90, "soil_wm"),
            ("green grass lawn", 90, "grass_wm"),
            ("brick wall concrete texture", 80, "wall_wm"),
            ("red ripe tomato fruit", 90, "tomato_fruit_wm"),
            ("potatoes basket harvest", 80, "potato_tuber_wm"),
        ]
        pos_inat = [
            ("Solanum lycopersicum", 900, 1, "tomato_foliage", 4, True, "asc"),
            ("Solanum lycopersicum", 700, 12, "tomato_foliage", 4, True, "desc"),
            ("Solanum tuberosum", 800, 1, "potato_foliage", 4, True, "asc"),
            ("Solanum tuberosum", 700, 12, "potato_foliage", 4, True, "desc"),
            ("Phytophthora infestans", 450, 1, "late_blight", 3, False, "asc"),
            ("Phytophthora infestans", 450, 6, "late_blight", 3, False, "desc"),
            ("Alternaria solani", 350, 1, "early_blight", 3, False, "asc"),
            ("Alternaria solani", 350, 1, "early_blight", 3, False, "desc"),
        ]
        pos_wm = [
            ("tomato plant leaf leaves", 250, "tomato_foliage"),
            ("potato plant leaf leaves", 250, "potato_foliage"),
            ("Phytophthora infestans leaf", 200, "late_blight"),
            ("Alternaria solani tomato potato", 180, "early_blight"),
        ]

        list_jobs = []
        for tax, n, sp, lbl, res_only, ord_dir in ood_inat:
            list_jobs.append(("inat", (tax, n, sp, lbl, "ood", urls_seen, 1, res_only, ord_dir, 14)))
        for q, n, lbl in ood_wm:
            list_jobs.append(("wm", (q, n, lbl, "ood", urls_seen, 500)))
        for tax, n, sp, lbl, mpo, res_only, ord_dir in pos_inat:
            list_jobs.append(("inat", (tax, n, sp, lbl, "pos", urls_seen, mpo, res_only, ord_dir, 16)))
        for q, n, lbl in pos_wm:
            list_jobs.append(("wm", (q, n, lbl, "pos", urls_seen, 500)))

        def _run_list(job):
            kind, args = job
            return collect_inat_urls(*args) if kind == "inat" else collect_wikimedia_urls(*args)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as lex:
            for chunk in lex.map(_run_list, list_jobs):
                tasks.extend(chunk)
        queue_cache.write_text(json.dumps(tasks), encoding="utf-8")

    print(f"\n[+] Downloading {len(tasks)} candidate <=2MP images (20 pooled threads)...", flush=True)
    ok_cnt = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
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
