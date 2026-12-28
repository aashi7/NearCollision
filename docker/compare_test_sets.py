"""Compare the labels of the images that are in both test files, and run the
single-image network on the windows of the 6-image file (inference only)."""
import argparse
import os
from collections import Counter

import h5py
import numpy as np
import torch

from evaluate import load, predict, scalar, single_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="/data")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--labels-only", action="store_true", help="do not run the network")
    args = parser.parse_args()
    with h5py.File(os.path.join(args.data, "SingleImageTest.h5"), "r") as h5:
        images, labels = h5["rgb"][()], h5["labels"][()].reshape(-1)
        mean, var = scalar(h5["Mean"]), scalar(h5["Variance"])
    with h5py.File(os.path.join(args.data, "6ImageTest.h5"), "r") as h5:
        windows, window_labels = h5["rgb"][()], h5["labels"][()].reshape(-1)

    copies = Counter(img.tobytes() for img in images)
    print(f"single-image file: {len(images)} images, {len(copies)} different")
    single = {img.tobytes(): lab for img, lab in zip(images, labels) if copies[img.tobytes()] == 1}

    steps = Counter()
    for i in range(len(windows) - 1):
        if np.array_equal(windows[i, 1:], windows[i + 1, :-1]):
            steps[round(float(window_labels[i + 1] - window_labels[i]), 1)] += 1
    print("order of the frames: windows that continue the previous one, by change of the label (s):",
          steps.most_common(3))

    for j in range(windows.shape[1]):
        diff = Counter()
        for win, lab in zip(windows, window_labels):
            other = single.get(win[j].tobytes())
            if other is not None:
                diff[round(float(lab - other), 1) + 0.0] += 1
        value, count = diff.most_common(1)[0]
        print(f"frame {j + 1} of 6: {sum(diff.values())} images also in the single-image file; "
              f"window label - image label = {value:+.1f} s in {count}")
    if args.labels_only:
        return

    net = single_model()
    net.load_state_dict(load(os.path.join(args.data, "SingleImage6s_047")), strict=True)
    net = net.to(args.device).eval()
    for j in (2, 5):
        pred = predict(net, {"rgb": windows[:, j]}, args.device, 16, 0) * var + mean
        err = np.abs(pred - window_labels)
        print(f"single-image network on frame {j + 1} of the {len(err)} windows: {err.mean():.4f} +/- {err.std():.4f}")


if __name__ == "__main__":
    main()
