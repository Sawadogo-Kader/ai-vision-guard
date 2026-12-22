"""Export du détecteur léger en ONNX, pour le navigateur (onnxruntime-web).

Usage (depuis la racine du projet) :
    python src/export_onnx.py --ckpt checkpoints_light/last.pt --out docs/face.onnx

Le modèle exporté prend une image (1, 3, H, W) entre 0 et 1, H et W multiples de 32,
et renvoie :
    hm  (1, 1, H/4, W/4) : probabilité de centre de visage, maxima locaux seulement
    wh  (1, 2, H/4, W/4) : log(largeur / 4), log(hauteur / 4)
    off (1, 2, H/4, W/4) : décalage du centre dans la case
Le décodage en boîtes se fait ensuite en JavaScript (quelques lignes).
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from light_model import LightFaceNet, peaks


class Exported(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        hm, wh, off = self.model(x)
        return peaks(hm), wh, off


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints_light/last.pt")
    p.add_argument("--out", default="docs/face.onnx")
    args = p.parse_args()

    model = LightFaceNet(pretrained=False)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model"])
    net = Exported(model).eval()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.rand(1, 3, 480, 640)
    torch.onnx.export(
        net, (dummy,), str(out), input_names=["image"], output_names=["hm", "wh", "off"],
        dynamic_axes={"image": {2: "H", 3: "W"}, "hm": {2: "h", 3: "w"},
                      "wh": {2: "h", 3: "w"}, "off": {2: "h", 3: "w"}},
        opset_version=17, dynamo=False)

    # Vérification : ONNX Runtime doit donner la même chose que PyTorch, à deux tailles
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    for shape in [(1, 3, 480, 640), (1, 3, 320, 256)]:
        x = torch.rand(*shape)
        with torch.no_grad():
            ref = [t.numpy() for t in net(x)]
        got = sess.run(None, {"image": x.numpy()})
        err = max(float(np.abs(a - b).max()) for a, b in zip(ref, got))
        print(f"entrée {shape[2]}x{shape[3]} : écart max PyTorch/ONNX = {err:.2e}")

    print(f"Modèle exporté : {out} ({out.stat().st_size / 1e6:.1f} Mo, epoch {ckpt.get('epoch')})")


if __name__ == "__main__":
    main()
