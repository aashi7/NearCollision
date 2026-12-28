"""Independent evaluation of the released NearCollision weights (inference only).

Network definitions follow the shapes in the checkpoints; no upstream code is
imported. Prints the numbers of Tables II, III and IV next to the paper's.
"""
import argparse
import os
import sys
import time

import h5py
import numpy as np
import torch
from torch import nn
from torchvision.models import vgg16

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
TABLE4 = [(348, 0.6027), (211, 0.6446), (188, 0.7547), (147, 0.7189), (86, 0.9502), (58, 1.8369)]


class MultiStream(nn.Module):
    def __init__(self, frames):
        super().__init__()
        base = vgg16(weights=None)
        self.rgb_net = nn.Sequential(*list(base.children())[:-1])
        self.conv_layer = nn.Conv2d(512, 16, 3, 1, 1)
        self.final_layer = nn.Sequential(
            nn.ReLU(), nn.Linear(16 * 7 * 7 * frames, 2048), nn.ReLU(), nn.Dropout(), nn.Linear(2048, 1))

    def forward(self, x):
        b, n = x.shape[:2]
        feats = self.conv_layer(self.rgb_net(x.flatten(0, 1)))
        return self.final_layer(feats.reshape(b, n * 16 * 7 * 7))


def single_model():
    net = vgg16(weights=None)
    net.classifier = nn.Sequential(
        *list(net.classifier.children())[:-1], nn.Linear(4096, 2048), nn.ReLU(), nn.Linear(2048, 1))
    return net


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def scalar(dataset):
    return float(np.asarray(dataset[()]).reshape(-1)[0])


def predict(net, h5, device, batch, limit):
    rgb = h5["rgb"]
    total = min(len(rgb), limit) if limit else len(rgb)
    out = []
    with torch.no_grad():
        for start in range(0, total, batch):
            arr = torch.from_numpy(np.asarray(rgb[start:min(start + batch, total)]))
            if arr.dtype != torch.uint8 or arr.shape[-3:] != (224, 224, 3):
                raise ValueError(f"unexpected images: {arr.dtype} {tuple(arr.shape)}")
            lead = arr.shape[:-3]
            x = arr.reshape(-1, 224, 224, 3).permute(0, 3, 1, 2).float() / 255.0
            x = ((x - IMAGENET_MEAN) / IMAGENET_STD).reshape(*lead, 3, 224, 224)
            out.append(net(x.to(device)).cpu().numpy().reshape(-1))
    return np.concatenate(out)


def line(name, err, paper):
    mean, std = float(np.mean(err)), float(np.std(err))
    good = abs(mean - paper[0]) <= 0.02 and abs(std - paper[1]) <= 0.02
    print(f"{name:34s} n={len(err):5d}  {mean:.4f} +/- {std:.4f}  paper {paper[0]:.3f} +/- {paper[1]:.3f}  "
          f"{'OK' if good else 'DIFFERENT'}")
    return good


def table4(labels, err, right_closed):
    good = len(err) == sum(n for n, _ in TABLE4)
    for i, (count, value) in enumerate(TABLE4):
        if right_closed:
            sel = (labels <= i + 1) & ((labels > i) | (i == 0))
        else:
            sel = (labels >= i) & ((labels < i + 1) | (i == 5))
        mae = float(err[sel].mean()) if sel.any() else float("nan")
        row = abs(int(sel.sum()) - count) <= 3 and abs(mae - value) <= 0.05
        good = good and row
        print(f"  {i}-{i + 1} s  n={int(sel.sum()):4d} (paper {count:3d})  MAE {mae:.4f} (paper {value:.4f})  "
              f"{'OK' if row else 'DIFFERENT'}")
    return good


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="/data")
    parser.add_argument("--out", default=os.environ.get("OUT_DIR"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-samples", type=int, default=0, help="only the first N samples (no verdict)")
    args = parser.parse_args()
    print("device", args.device, "torch", torch.__version__)
    good = {}
    saved = {}

    state = load(os.path.join(args.data, "6Image6s_027"))
    width = state["final_layer.1.weight"].shape[1]
    frames = width // (16 * 7 * 7)
    print(f"6Image6s_027: first fully connected layer has {width} inputs = 16*7*7*{frames}")
    multi = MultiStream(frames)
    multi.load_state_dict(state, strict=True)
    single = single_model()
    single.load_state_dict(load(os.path.join(args.data, "SingleImage6s_047")), strict=True)
    good["C0"] = frames == 6

    for key, name, net, batch in (("six", "6ImageTest.h5", multi, 4), ("one", "SingleImageTest.h5", single, 16)):
        with h5py.File(os.path.join(args.data, name), "r") as h5:
            print(name, {k: (h5[k].shape, str(h5[k].dtype)) for k in h5})
            mean, var = scalar(h5["Mean"]), scalar(h5["Variance"])
            labels = np.asarray(h5["labels"][()], dtype=np.float64).reshape(-1)
            print(f"  Mean {mean:.4f}  Variance {var:.4f}  labels {labels.min():.3f}..{labels.max():.3f}  "
                  f"mean of test labels {labels.mean():.4f}")
            net = net.to(args.device).eval()
            t0 = time.time()
            raw = predict(net, h5, args.device, batch, args.max_samples)
            print(f"  {len(raw)} samples in {time.time() - t0:.0f} s")
        net.cpu()
        pred = raw * (var if key == "one" else 1.0) + mean
        saved.update({f"{key}_pred": pred, f"{key}_label": labels[:len(pred)], f"{key}_mean": mean})
        if key == "one":
            keep = saved["one_label"] >= 4.0
            sub = np.abs(pred - saved["one_label"])[keep]
            if len(sub):
                print(f"  labels >= 4.0 s only: n={len(sub)} {sub.mean():.4f} +/- {sub.std():.4f} "
                      "(notebook output: 134, 1.8487, 0.8437)")
    if args.out:
        np.savez(os.path.join(args.out, "predictions.npz"), **saved)

    six = np.abs(saved["six_pred"] - saved["six_label"])
    one = np.abs(saved["one_pred"] - saved["one_label"])
    good["C1"] = line("Multi-stream VGG, 6 frames", six, (0.753, 0.687))
    good["C2"] = line("Multi-stream VGG, 1 frame", one, (0.879, 0.762))
    print("Table IV, intervals (i-1, i]:")
    good["C3"] = table4(saved["six_label"], six, True)
    print("Table IV, intervals [i-1, i), for information:")
    table4(saved["six_label"], six, False)
    good["C4"] = line("Constant 2.23 s, 6-image labels", np.abs(saved["six_label"] - 2.23), (1.382, 0.839))
    for key in ("six", "one"):
        const = saved[f"{key}_mean"]
        line(f"Constant {const:.3f} s (file), {key}", np.abs(saved[f"{key}_label"] - const), (1.382, 0.839))
    line("Constant 2.23 s, 1-image labels", np.abs(saved["one_label"] - 2.23), (1.382, 0.839))

    print("[demo] criteria:", " ".join(f"{k}={'ok' if v else 'no'}" for k, v in sorted(good.items())))
    if args.max_samples:
        print("[demo] RESULT: SMOKE TEST ONLY (part of the samples, no comparison with the paper)")
        return 0
    passed = all(good[k] for k in ("C0", "C1", "C2", "C3"))
    print("[demo] RESULT:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
