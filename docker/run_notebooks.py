"""Run the code cells of the authors' two test notebooks, unmodified except for
the substitutions listed in SUBS (paths, plot magic, unused imports) and those
given to run() below (number of frames, label filter). Each one is printed."""
import json
import os
import runpy
import sys
import tempfile

import numpy as np

DATA = os.environ.get("DATA_DIR", "/data")
TEST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "test")
SUBS = [
    ("%matplotlib inline", ""),
    ("from logger import Logger", ""),  # train/logger.py: TensorFlow, not used here
    ("pretrained=True", "pretrained=False"),  # overwritten by vgg_on_voc800
    ("/mnt/hdd1/aashi/cmu_data/", DATA + "/"),
    ("/mnt/hdd1/aashi/", DATA + "/"),
    ("/home/aashi/the_conclusion/model_files/", DATA + "/"),
    ("'vgg_on_voc' + str(800)", "'" + DATA + "/vgg_on_voc800'"),
    ("'" + DATA + "/' + '" + DATA + "/vgg", "'" + DATA + "/vgg"),
    ("h5py.File('6ImageTest.h5'", "h5py.File('" + DATA + "/6ImageTest.h5'"),
]


def run(name, extra=()):
    with open(os.path.join(TEST, name), encoding="utf-8") as handle:
        cells = json.load(handle)["cells"]
    source = "\n\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    for old, new in list(extra) + SUBS:
        if old in source:
            print(f"{name}: {old!r} -> {new!r}")
            source = source.replace(old, new)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "notebook.py")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(source)
        result = runpy.run_path(path)
    err = np.asarray(result["err"], dtype=np.float64).reshape(-1)
    print(f"[notebook] {name}: n={len(err)} mean={err.mean():.4f} std={err.std():.4f}", flush=True)


if __name__ == "__main__":
    # The published notebook builds a 3-frame network; the released weights have 6.
    run("6ImageVideo.ipynb", [("16*7*7*3", "16*7*7*6")])
    run("SingleImageVideo.ipynb")
    # The published notebook skips labels below 4.0 s; without these two lines it uses all samples.
    print("SingleImageVideo.ipynb again, all labels:")
    run("SingleImageVideo.ipynb", [("    if (gt < 4.0):\n        continue\n", "")])
    sys.exit(0)
