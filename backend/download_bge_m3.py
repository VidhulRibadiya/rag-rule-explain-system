# """
# download_bge_m3.py — Fresh clean download of BAAI/bge-m3 only.
# Run this from: backend folder (where local_models/ lives)

# bge-m3 uses SHARDED safetensors:
#   model-00001-of-00005.safetensors  (~500 MB each)
#   model-00002-of-00005.safetensors
#   model-00003-of-00005.safetensors
#   model-00004-of-00005.safetensors
#   model-00005-of-00005.safetensors
# Total: ~2.3 GB
# """
# import os
# import glob
# import shutil
# from pathlib import Path
# from huggingface_hub import snapshot_download

# TARGET_DIR = "./local_models/bge-m3"

# IGNORE = [
#     "*.bin", "*.onnx", "*.h5", "*.msgpack",
#     "flax_model*", "tf_model*", "rust_model*",
# ]

# print("=" * 58)
# print("  Fresh download: BAAI/bge-m3")
# print("=" * 58)
# print()

# # ── Step 1: Clean up old/corrupted folder ────────────────────────
# if os.path.exists(TARGET_DIR):
#     print(f"Deleting old/corrupted folder: {TARGET_DIR}")
#     shutil.rmtree(TARGET_DIR)
#     print("  Deleted.")

# os.makedirs(TARGET_DIR, exist_ok=True)

# # ── Step 2: Fresh download with force_download=True ───────────────
# print(f"\nDownloading BAAI/bge-m3 → {TARGET_DIR}")
# print("Size: ~2.3 GB (5 shards × ~470 MB each)")
# print("Time: 10-20 min depending on connection")
# print("Do NOT interrupt — partial files cause the 'header too large' error")
# print()

# snapshot_download(
#     repo_id="BAAI/bge-m3",
#     local_dir=TARGET_DIR,
#     ignore_patterns=IGNORE,
#     force_download=True,     # ← ignore any partial cache, start fresh
# )

# print("\nDownload step complete!")

# # ── Step 3: Verify ────────────────────────────────────────────────
# print("\n" + "=" * 58)
# print("  Verifying...")
# print("=" * 58)

# root = Path(TARGET_DIR)

# # Find safetensors at ROOT level (not inside .cache/)
# st_root = [
#     f for f in root.glob("*.safetensors")
#     if f.is_file()
# ]

# # Also check for any .incomplete files (failed download)
# incomplete = list(root.rglob("*.incomplete"))

# print(f"\n  safetensors at root: {len(st_root)} file(s)")
# for f in sorted(st_root):
#     mb = f.stat().st_size / (1024 * 1024)
#     valid = mb > 400  # each shard should be ~470 MB
#     print(f"  {'OK' if valid else 'SMALL?'} {f.name}  ({mb:.0f} MB)")

# print(f"\n  incomplete files: {len(incomplete)}")
# for f in incomplete:
#     print(f"  INCOMPLETE: {f.name}")

# total_gb = sum(
#     f.stat().st_size for f in root.rglob("*") if f.is_file()
# ) / (1024 ** 3)
# print(f"\n  Total folder size: {total_gb:.2f} GB")

# # Final verdict
# ok = (
#     len(st_root) >= 1           # at least 1 safetensors at root
#     and len(incomplete) == 0    # no incomplete files
#     and total_gb >= 2.0         # at least 2 GB
#     and all(
#         f.stat().st_size > 400 * 1024 * 1024
#         for f in st_root
#     )  # each shard > 400 MB
# )

# print()
# if ok:
#     print("=" * 58)
#     print("  bge-m3 VERIFIED ✅")
#     print("=" * 58)
#     print()
#     print("Next steps:")
#     print()
#     print("1. Copy to Docker project backend folder:")
#     print('   xcopy /E /I /Y .\\local_models\\bge-m3\\ "..\\RuleChatbot (RUN)\\RuleChatbot\\backend\\local_models\\bge-m3\\"')
#     print()
#     print("2. Rebuild the FAISS index (inside Docker):")
#     print('   cd "..\\RuleChatbot (RUN)\\RuleChatbot"')
#     print("   docker compose exec backend python app/scripts/build_index.py")
#     print()
#     print("3. Restart backend:")
#     print("   docker compose restart backend")
#     print("   docker compose logs --tail=20 backend")
# else:
#     print("=" * 58)
#     print("  VERIFICATION FAILED ❌")
#     print("=" * 58)
#     print()
#     if incomplete:
#         print("  Still has .incomplete files — download was interrupted.")
#         print("  Re-run this script.")
#     elif len(st_root) == 0:
#         print("  No safetensors found at root level.")
#         print("  Re-run this script.")
#     elif total_gb < 2.0:
#         print(f"  Only {total_gb:.2f} GB — download incomplete.")
#         print("  Re-run this script.")
#     else:
#         print("  Some shards are too small (< 400 MB) — partial download.")
#         print("  Re-run this script.")



"""
download_bge_m3.py — Download BAAI/bge-m3 pytorch_model.bin
Handles corporate SSL interception (verify=False).
Auto-resumes if interrupted. No huggingface_hub used.
"""
import sys, time, warnings
import requests
import urllib3
from pathlib import Path

# ── Suppress SSL warning (intentional bypass for corporate networks) ──
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
warnings.filterwarnings("ignore")

DEST_DIR = Path("./local_models/bge-m3")
BASE_URL  = "https://huggingface.co/BAAI/bge-m3/resolve/main"
CHUNK     = 8 * 1024 * 1024   # 8 MB chunks

# Exact files from HF repo (verified). pytorch_model.bin = 2.27 GB
FILES = [
    ("pytorch_model.bin",             2000),  # 2.27 GB — main weights
    ("config.json",                      0),
    ("tokenizer.json",                   0),
    ("tokenizer_config.json",            0),
    ("sentencepiece.bpe.model",          0),
    ("special_tokens_map.json",          0),
    ("sentence_bert_config.json",        0),
    ("config_sentence_transformers.json",0),
    ("modules.json",                     0),
    ("colbert_linear.pt",                0),
    ("sparse_linear.pt",                 0),
    ("1_Pooling/config.json",            0),
]

def fmt(b):  return f"{b/(1024*1024):,.0f} MB" if b >= 1024*1024 else f"{b} B"
def spd(bps): return f"{bps/(1024*1024):.1f} MB/s" if bps>1024*1024 else f"{bps/1024:.0f} KB/s"

def is_done(fname, min_mb):
    p = DEST_DIR / fname
    if not p.exists(): return False
    mb = p.stat().st_size / (1024*1024)
    return min_mb == 0 or mb >= min_mb

def download(fname, min_mb):
    dest = DEST_DIR / fname
    tmp  = DEST_DIR / (fname + ".partial")
    dest.parent.mkdir(parents=True, exist_ok=True)

    if is_done(fname, min_mb):
        mb = dest.stat().st_size / (1024*1024)
        print(f"  SKIP  {fname}  ({mb:.0f} MB)")
        return True

    resume = tmp.stat().st_size if tmp.exists() else 0
    headers = {"Range": f"bytes={resume}-"} if resume else {}
    note = f"from {fmt(resume)}" if resume else f"~{min_mb} MB" if min_mb else ""
    print(f"  {'RESUME' if resume else 'GET'}  {fname}  ({note})")

    try:
        # verify=False bypasses SSL cert issues on corporate/Windows networks
        r = requests.get(
            f"{BASE_URL}/{fname}",
            headers=headers,
            stream=True,
            verify=False,      # ← SSL bypass — safe for file downloads
            timeout=120,
            allow_redirects=True
        )

        if r.status_code == 416:
            if tmp.exists(): tmp.rename(dest)
            return True
        if r.status_code not in (200, 206):
            print(f"    ERROR HTTP {r.status_code}")
            return False

        server_len = int(r.headers.get("Content-Length", 0))
        total  = resume + server_len
        written = resume
        t0 = tl = time.time()
        bl = 0

        with open(tmp, "ab" if resume else "wb") as f:
            for chunk in r.iter_content(chunk_size=CHUNK):
                if not chunk: continue
                f.write(chunk); written += len(chunk); bl += len(chunk)
                now = time.time()
                if now - tl >= 2.0:
                    pct = written/total*100 if total else 0
                    eta = int((total-written)/(bl/(now-tl))) if bl else 0
                    print(f"\r    {pct:5.1f}%  {fmt(written)}/{fmt(total)}"
                          f"  {spd(bl/(now-tl))}"
                          f"  ETA {eta//60}m{eta%60:02d}s      ",
                          end="", flush=True)
                    tl, bl = now, 0

        print(f"\r    100.0%  {fmt(written)}  Done!                    ")
        if dest.exists(): dest.unlink()
        tmp.rename(dest)

        mb = dest.stat().st_size / (1024*1024)
        if min_mb and mb < min_mb:
            print(f"    WARNING: {mb:.0f} MB < expected {min_mb} MB")
            return False
        return True

    except requests.exceptions.SSLError as e:
        print(f"\n    SSL ERROR: {e}")
        print("    SSL bypass with verify=False should fix this.")
        print("    If still failing, try browser download (see below).")
        return False
    except requests.exceptions.ConnectionError as e:
        print(f"\n    CONNECTION ERROR: {e}")
        print("    Partial file kept — re-run to resume.")
        return False
    except KeyboardInterrupt:
        print("\n    Interrupted. Re-run to resume.")
        sys.exit(0)
    except Exception as e:
        print(f"\n    ERROR: {type(e).__name__}: {e}")
        return False

# ── MAIN ──────────────────────────────────────────────────────────
DEST_DIR.mkdir(parents=True, exist_ok=True)

done_count = sum(1 for f,m in FILES if is_done(f,m))
print("=" * 65)
print("  BAAI/bge-m3 — Direct download  (SSL verify=False for corp networks)")
print("=" * 65)
print(f"  Destination:  {DEST_DIR.resolve()}")
print(f"  Already done: {done_count}/{len(FILES)} files")
print("=" * 65 + "\n")

failed = []
for i, (fname, min_mb) in enumerate(FILES, 1):
    print(f"[{i}/{len(FILES)}] {fname}")
    if not download(fname, min_mb):
        failed.append(fname)
    print()

# ── VERIFY ────────────────────────────────────────────────────────
print("=" * 65)
print("  Final Verification")
print("=" * 65)

bin_path = DEST_DIR / "pytorch_model.bin"
bin_mb   = bin_path.stat().st_size/(1024*1024) if bin_path.exists() else 0
bin_ok   = bin_mb >= 2000
cfg_ok   = (DEST_DIR/"config.json").exists()
tok_ok   = (DEST_DIR/"tokenizer.json").exists()

print(f"  {'✅ OK' if bin_ok else '❌ MISSING'}  pytorch_model.bin  ({bin_mb:.0f} MB)")
print(f"  {'✅ OK' if cfg_ok else '❌ MISSING'}  config.json")
print(f"  {'✅ OK' if tok_ok else '❌ MISSING'}  tokenizer.json")
print()

if bin_ok and cfg_ok and tok_ok and not failed:
    print("=" * 65)
    print("  bge-m3 DOWNLOADED SUCCESSFULLY ✅")
    print("=" * 65)
    print("\nNext steps (run ONE BY ONE):\n")
    print("  1. Copy to Docker project:")
    print('     xcopy /E /I /Y .\\local_models\\bge-m3\\ ^')
    print('       "C:\\Users\\vidhul.ribadiya\\Documents\\backup\\final project backup latest\\backend\\local_models\\bge-m3\\"')
    print()
    print("  2. Rebuild FAISS index inside Docker:")
    print('     cd "C:\\Users\\vidhul.ribadiya\\Documents\\backup\\final project backup latest"')
    print("     docker compose exec backend python app/scripts/build_index.py")
    print()
    print("  3. Restart backend:")
    print("     docker compose restart backend")
    print("     docker compose logs --tail=20 backend")
else:
    if "pytorch_model.bin" in failed:
        print("  pytorch_model.bin still failed.")
        print()
        print("  ALTERNATIVE: Download it manually via browser:")
        print()
        print("  Option A — Direct browser download:")
        print("    Open this URL in Chrome/Edge/Firefox:")
        print("    https://huggingface.co/BAAI/bge-m3/resolve/main/pytorch_model.bin")
        print("    Save to: local_models\\bge-m3\\pytorch_model.bin")
        print()
        print("  Option B — aria2c (if installed):")
        print("    aria2c --check-certificate=false \\")
        print("      https://huggingface.co/BAAI/bge-m3/resolve/main/pytorch_model.bin \\")
        print('      -d ".\\local_models\\bge-m3"')