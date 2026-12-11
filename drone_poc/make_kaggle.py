"""Build a self-contained Kaggle script (connectome embedded) + kernel metadata, ready for `kaggle kernels push`."""
import base64, json, os, sys
user = sys.argv[1]
baked = [x for x in sys.argv[2:] if x != '--gpu']  # e.g. --variants w0.25_shuffled --n_env 96
os.makedirs("kaggle", exist_ok=True)
src = open("hybrid_drone.py").read()
b64 = base64.b64encode(open("connectome_looming.npz", "rb").read()).decode()
src = src.replace('CONNECTOME_B64 = ""', f'CONNECTOME_B64 = "{b64}"', 1)
src = src.replace("KAGGLE_ARGS = None", f"KAGGLE_ARGS = {baked!r} or None", 1)
src = src.replace('ap.add_argument("--out", default="out")', 'ap.add_argument("--out", default="/kaggle/working/out")', 1)
open("kaggle/hybrid_drone_kaggle.py", "w").write(src)
json.dump({"id": f"{user}/hybrid-drone-connectome-poc", "title": "hybrid-drone-connectome-poc", "code_file": "hybrid_drone_kaggle.py",
           "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": "--gpu" in baked, "enable_internet": False,
           "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [], "kernel_sources": []},
          open("kaggle/kernel-metadata.json", "w"), indent=1)
print("ok", len(src))
