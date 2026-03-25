# # # import os
# # # from huggingface_hub import snapshot_download

# # # # Create the local folders
# # # bge_dir = "./local_models/bge-large-en-v1.5"
# # # cross_dir = "./local_models/ms-marco-MiniLM-L-6-v2"

# # # os.makedirs(bge_dir, exist_ok=True)
# # # os.makedirs(cross_dir, exist_ok=True)

# # # print("🚀 Starting pure-Python model download...")

# # # print("\n1. Downloading Embedding Model (bge-large-en-v1.5) ...")
# # # # snapshot_download downloads the raw files directly, bypassing PyTorch!
# # # snapshot_download(repo_id="BAAI/bge-large-en-v1.5", local_dir=bge_dir)
# # # print("✅ Embedding Model downloaded!")

# # # print("\n2. Downloading Cross Encoder (ms-marco-MiniLM-L-6-v2) ...")
# # # snapshot_download(repo_id="cross-encoder/ms-marco-MiniLM-L-6-v2", local_dir=cross_dir)
# # # print("✅ Cross Encoder downloaded!")

# # # print("\n🎉 All done! The files are ready for Docker.")








# # import os
# # from huggingface_hub import snapshot_download

# # bge_dir = "./local_models/bge-large-en-v1.5"
# # cross_dir = "./local_models/ms-marco-MiniLM-L-6-v2"

# # os.makedirs(bge_dir, exist_ok=True)
# # os.makedirs(cross_dir, exist_ok=True)

# # print("🚀 Starting optimized pure-Python model download...")

# # print("\n1. Downloading Embedding Model (bge-large-en-v1.5) ...")
# # # Tell Hugging Face to IGNORE the heavy duplicate PyTorch/ONNX files
# # snapshot_download(
# #     repo_id="BAAI/bge-large-en-v1.5", 
# #     local_dir=bge_dir,
# #     ignore_patterns=["*.bin", "*.onnx", "*.h5", "*.msgpack", "*.rust_model"]
# # )
# # print("✅ Embedding Model downloaded!")

# # print("\n2. Downloading Cross Encoder (ms-marco-MiniLM-L-6-v2) ...")
# # snapshot_download(
# #     repo_id="cross-encoder/ms-marco-MiniLM-L-6-v2", 
# #     local_dir=cross_dir,
# #     ignore_patterns=["*.bin", "*.onnx", "*.h5", "*.msgpack"]
# # )
# # print("✅ Cross Encoder downloaded!")

# # print("\n🎉 All done! The files are ready for Docker.")





# import os
# from huggingface_hub import snapshot_download

# # ─── Destination folders (inside backend/) ───────────────────────────────────
# # These map to /app/local_models/ inside the Docker container via volume mount:
# #   ./backend/local_models → /app/local_models
# bge_m3_dir    = "./local_models/bge-m3"
# reranker_dir  = "./local_models/bge-reranker-large"

# os.makedirs(bge_m3_dir,  exist_ok=True)
# os.makedirs(reranker_dir, exist_ok=True)

# # ─── Ignore patterns ─────────────────────────────────────────────────────────
# # We use safetensors format (faster load, smaller memory).
# # Skip old PyTorch .bin, TensorFlow, Flax, ONNX, JAX formats.
# # DO NOT ignore *.py — bge-reranker-large needs modeling_crossencoder.py
# # for trust_remote_code=True to work correctly.
# IGNORE = [
#     "*.bin",       # old PyTorch weights (replaced by safetensors)
#     "*.onnx",      # ONNX runtime files
#     "*.h5",        # Keras/TF weights
#     "*.msgpack",   # JAX/Flax weights
#     "flax_model*", # Flax checkpoint files
#     "tf_model*",   # TensorFlow checkpoint files
#     "rust_model*", # Rust model files
# ]

# print("=" * 55)
# print("  Downloading models for GST Audit RAG System")
# print("=" * 55)
# print()
# print("Models to download:")
# print("  1. BAAI/bge-m3             (~2.1 GB safetensors)")
# print("  2. BAAI/bge-reranker-large (~2.0 GB safetensors)")
# print()
# print("Note: May take 10-30 minutes depending on internet speed.")
# print("      Do NOT interrupt the download.")
# print("=" * 55)

# # ─── 1. Embedding Model: BAAI/bge-m3 ─────────────────────────────────────────
# print("\n[1/2] Downloading BAAI/bge-m3 (embedding model)...")
# print(f"      → {bge_m3_dir}")
# snapshot_download(
#     repo_id="BAAI/bge-m3",
#     local_dir=bge_m3_dir,
#     ignore_patterns=IGNORE,
# )
# print("✅  bge-m3 downloaded!")

# # ─── 2. Reranker Model: BAAI/bge-reranker-large ──────────────────────────────
# print("\n[2/2] Downloading BAAI/bge-reranker-large (reranker model)...")
# print(f"      → {reranker_dir}")
# snapshot_download(
#     repo_id="BAAI/bge-reranker-large",
#     local_dir=reranker_dir,
#     ignore_patterns=IGNORE,
# )
# print("✅  bge-reranker-large downloaded!")

# # ─── Verify files exist ───────────────────────────────────────────────────────
# print("\n" + "=" * 55)
# print("  Verifying downloaded files...")
# print("=" * 55)

# required = {
#     bge_m3_dir:   ["config.json", "tokenizer_config.json"],
#     reranker_dir: ["config.json", "tokenizer_config.json"],
# }

# all_ok = True
# for folder, files in required.items():
#     for fname in files:
#         fpath = os.path.join(folder, fname)
#         exists = os.path.isfile(fpath)
#         if not exists: all_ok = False
#         print(f"  {'✅' if exists else '❌'} {fpath}")

#     has_safetensors = any(
#         f.endswith(".safetensors")
#         for f in os.listdir(folder)
#         if os.path.isfile(os.path.join(folder, f))
#     )
#     if not has_safetensors: all_ok = False
#     print(f"  {'✅' if has_safetensors else '❌'} {folder}/*.safetensors")

# print()
# if all_ok:
#     print("All models downloaded and verified!")
#     print()
#     print("Next step: run DEPLOY_ALL.ps1")
# else:
#     print("Some files missing — re-run this script to retry.")









"""
download_models.py — Downloads bge-m3 and bge-reranker-large
Handles all snapshot_download folder structures including:
  - Direct files (model.safetensors)
  - Sharded files (model-00001-of-00005.safetensors)
  - HF blob store (.cache/huggingface/download/ with no extension)
  - Incomplete downloads (*.incomplete)
"""
import os
import glob
import shutil
from pathlib import Path
from huggingface_hub import snapshot_download

bge_m3_dir    = "./local_models/bge-m3"
reranker_dir  = "./local_models/bge-reranker-large"

os.makedirs(bge_m3_dir,   exist_ok=True)
os.makedirs(reranker_dir, exist_ok=True)

IGNORE = [
    "*.bin",
    "*.onnx",
    "*.h5",
    "*.msgpack",
    "flax_model*",
    "tf_model*",
    "rust_model*",
]

print("=" * 58)
print("  Downloading models for GST Audit RAG System")
print("=" * 58)
print("  1. BAAI/bge-m3             (~2.3 GB, sharded)")
print("  2. BAAI/bge-reranker-large (~2.2 GB)")
print("=" * 58)

# ── Download ──────────────────────────────────────────────────────
print("\n[1/2] Downloading BAAI/bge-m3 ...")
snapshot_download(repo_id="BAAI/bge-m3",             local_dir=bge_m3_dir,   ignore_patterns=IGNORE)
print("  Done!\n")

print("[2/2] Downloading BAAI/bge-reranker-large ...")
snapshot_download(repo_id="BAAI/bge-reranker-large", local_dir=reranker_dir, ignore_patterns=IGNORE)
print("  Done!")


# ── Verification ──────────────────────────────────────────────────
def find_model_files(folder):
    """
    Find model weight files in any snapshot_download structure.
    Handles:
      - Direct: model.safetensors
      - Sharded: model-00001-of-NNNNN.safetensors
      - HF blobs: .cache/huggingface/download/<hash> (large files, no extension)
      - Incomplete: *.incomplete (download not finished)
    Returns dict with keys: safetensors, blobs, incomplete, total_gb
    """
    root = Path(folder)
    results = {
        "safetensors": [],
        "blobs":       [],
        "incomplete":  [],
        "total_gb":    0.0,
    }

    all_files = list(root.rglob("*"))
    total_bytes = sum(f.stat().st_size for f in all_files if f.is_file())
    results["total_gb"] = total_bytes / (1024 ** 3)

    for f in all_files:
        if not f.is_file():
            continue
        name = f.name
        size = f.stat().st_size

        if name.endswith(".safetensors"):
            results["safetensors"].append(f)
        elif name.endswith(".incomplete"):
            results["incomplete"].append(f)
        elif size > 50 * 1024 * 1024:  # > 50 MB with no known extension = blob
            ext = f.suffix
            if ext not in (".json", ".txt", ".py", ".md", ".model", ".vocab",
                           ".config", ".lock", ".bin", ".onnx"):
                results["blobs"].append(f)

    return results


def check_and_fix(folder, label, min_size_gb):
    print(f"\n── {label} ──")
    info = find_model_files(folder)

    print(f"   Total size:    {info['total_gb']:.2f} GB")
    print(f"   safetensors:   {len(info['safetensors'])} file(s)")
    print(f"   blobs (large): {len(info['blobs'])} file(s)")
    print(f"   incomplete:    {len(info['incomplete'])} file(s)")

    # ── Case 1: safetensors found directly ────────────────────────
    if info["safetensors"]:
        for f in sorted(info["safetensors"]):
            mb = f.stat().st_size / (1024 * 1024)
            print(f"   ✅ {f.name}  ({mb:.0f} MB)")
        print(f"   ✅ Model weights verified!")
        return True

    # ── Case 2: blobs found (HF cache format without extension) ───
    if info["blobs"]:
        print()
        print(f"   ⚠ Safetensors not found by extension, but {len(info['blobs'])} large")
        print(f"     blob file(s) found — these ARE the model weights stored")
        print(f"     in HuggingFace cache format (no .safetensors extension).")
        print()
        print(f"   Fixing: copying blobs → safetensors files in {folder}/")

        # Sort blobs by size descending (largest = main model shards)
        blobs_sorted = sorted(info["blobs"], key=lambda f: f.stat().st_size, reverse=True)

        if len(blobs_sorted) == 1:
            dst = Path(folder) / "model.safetensors"
            if not dst.exists():
                shutil.copy2(blobs_sorted[0], dst)
                print(f"   ✅ Copied → model.safetensors ({dst.stat().st_size/(1024**2):.0f} MB)")
            else:
                print(f"   ✅ model.safetensors already exists")
        else:
            for i, blob in enumerate(blobs_sorted, 1):
                n = len(blobs_sorted)
                dst = Path(folder) / f"model-{i:05d}-of-{n:05d}.safetensors"
                if not dst.exists():
                    shutil.copy2(blob, dst)
                    mb = dst.stat().st_size / (1024 * 1024)
                    print(f"   ✅ Copied → {dst.name}  ({mb:.0f} MB)")
                else:
                    print(f"   ✅ {dst.name} already exists")
        return True

    # ── Case 3: incomplete files ───────────────────────────────────
    if info["incomplete"]:
        print(f"   ❌ {len(info['incomplete'])} incomplete file(s) — download did not finish.")
        print(f"      Delete the folder and re-run:")
        print(f"      Remove-Item -Recurse -Force {folder}")
        print(f"      python download_models.py")
        return False

    # ── Case 4: folder too small ───────────────────────────────────
    if info["total_gb"] < min_size_gb * 0.5:
        print(f"   ❌ Folder is only {info['total_gb']:.2f} GB (expected ≥ {min_size_gb} GB).")
        print(f"      Re-run this script to retry the download.")
        return False

    # ── Case 5: big folder but no identifiable weights ────────────
    print(f"   ⚠ Folder is {info['total_gb']:.2f} GB but no weight files identified.")
    print(f"     Listing all files > 10 MB:")
    root = Path(folder)
    for f in sorted(root.rglob("*")):
        if f.is_file() and f.stat().st_size > 10 * 1024 * 1024:
            mb = f.stat().st_size / (1024 * 1024)
            print(f"     {f.relative_to(root)}  ({mb:.0f} MB)")
    return False


print("\n" + "=" * 58)
print("  Verifying downloaded files...")
print("=" * 58)

ok1 = check_and_fix(bge_m3_dir,   "BAAI/bge-m3",             min_size_gb=2.0)
ok2 = check_and_fix(reranker_dir, "BAAI/bge-reranker-large",  min_size_gb=2.0)

print()
if ok1 and ok2:
    print("=" * 58)
    print("  ALL MODELS READY ✅")
    print("=" * 58)
    print()
    print("Next steps (run in order):")
    print()
    print("  1. Copy local_models to Docker project:")
    print('     xcopy /E /I /Y .\\local_models\\ "..\\RuleChatbot\\backend\\local_models\\"')
    print()
    print("  2. Deploy:")
    print('     cd "..\\RuleChatbot (RUN)\\RuleChatbot"')
    print("     docker compose down")
    print("     docker compose build backend")
    print("     docker compose up -d")
    print()
    print("  3. Rebuild FAISS index (wait ~2 min for backend to start first):")
    print("     docker compose exec backend python app/scripts/build_index.py")
    print()
    print("  4. Restart backend:")
    print("     docker compose restart backend")
else:
    print("=" * 58)
    print("  SOME MODELS NOT READY — follow instructions above")
    print("=" * 58)