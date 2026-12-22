"""Détecteur de visages léger pour mobile / navigateur (style CenterNet).

Au lieu de proposer des boîtes puis de les vérifier (Faster R-CNN, 2 étapes),
le réseau prédit directement, sur une grille 4x plus petite que l'image :
  - hm  : une "carte de chaleur" (1 canal) : probabilité qu'un centre de visage soit là
  - wh  : la taille du visage (2 canaux : log largeur, log hauteur)
  - off : le décalage fin du centre à l'intérieur de la case (2 canaux)
Les visages = les maxima locaux de la carte de chaleur. Pas d'ancres, pas de NMS.

Base : MobileNetV3-Large pré-entraîné sur ImageNet, + un petit FPN jusqu'à la
résolution 1/4 pour garder les petits visages.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

STRIDE = 4


def conv_bn(c_in, c_out, k=1, groups=1):
    return nn.Sequential(nn.Conv2d(c_in, c_out, k, padding=k // 2, groups=groups, bias=False),
                         nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


def dw_block(c_in, c_out):
    """Convolution séparable en profondeur : bien moins de calculs qu'une 3x3 classique."""
    return nn.Sequential(conv_bn(c_in, c_in, 3, groups=c_in), conv_bn(c_in, c_out, 1))


class LightFaceNet(nn.Module):
    def __init__(self, pretrained=True, ch=64):
        super().__init__()
        f = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.DEFAULT if pretrained else None).features
        # Sorties de MobileNetV3 aux résolutions 1/4, 1/8, 1/16, 1/32
        self.c4, self.c8, self.c16, self.c32 = f[:4], f[4:7], f[7:13], f[13:]
        self.lat = nn.ModuleList(conv_bn(c, ch) for c in (24, 40, 112, 960))
        self.smooth = nn.ModuleList(dw_block(ch, ch) for _ in range(3))
        self.head = dw_block(ch, ch)
        self.hm = nn.Conv2d(ch, 1, 1)
        self.wh = nn.Conv2d(ch, 2, 1)
        self.off = nn.Conv2d(ch, 2, 1)
        nn.init.constant_(self.hm.bias, -4.6)      # au départ : ~1 % de chance d'être un visage
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        """x : (B, 3, H, W), valeurs entre 0 et 1, H et W multiples de 32."""
        x = (x - self.mean) / self.std
        c4 = self.c4(x)
        c8 = self.c8(c4)
        c16 = self.c16(c8)
        c32 = self.c32(c16)
        p = self.lat[3](c32)
        for c, lat, smooth in zip((c16, c8, c4), (self.lat[2], self.lat[1], self.lat[0]), self.smooth):
            p = smooth(lat(c) + F.interpolate(p, scale_factor=2, mode="nearest"))
        h = self.head(p)
        return self.hm(h), self.wh(h), self.off(h)


# ====================== Perte ======================

def compute_loss(p_hm, p_wh, p_off, hm, wh, off, mask):
    """Focal loss sur la carte de chaleur + L1 sur taille et décalage (aux centres seulement)."""
    p = p_hm.float().sigmoid().clamp(1e-4, 1 - 1e-4)
    pos = hm.eq(1).float()
    n_pos = pos.sum().clamp(min=1)
    pos_loss = (torch.log(p) * (1 - p) ** 2 * pos).sum()
    neg_loss = (torch.log(1 - p) * p ** 2 * (1 - hm) ** 4 * (1 - pos)).sum()
    l_hm = -(pos_loss + neg_loss) / n_pos

    n_mask = mask.sum().clamp(min=1)
    l_wh = (F.l1_loss(p_wh.float(), wh, reduction="none") * mask).sum() / n_mask
    l_off = (F.l1_loss(p_off.float(), off, reduction="none") * mask).sum() / n_mask
    return {"hm": l_hm, "wh": l_wh, "off": l_off}


# ====================== Décodage ======================

def peaks(hm_logits):
    """Probabilités, en ne gardant que les maxima locaux (3x3) : remplace la NMS."""
    hm = hm_logits.sigmoid()
    return hm * (F.max_pool2d(hm, 3, stride=1, padding=1) == hm).float()


def decode(hm, wh, off, thr=0.05, topk=1000):
    """Sorties du réseau (1 image) -> boîtes (N, 4) x1y1x2y2 et scores (N,)."""
    scores = hm[0, 0].flatten()
    s, idx = scores.topk(min(topk, scores.numel()))
    keep = s >= thr
    s, idx = s[keep], idx[keep]
    W = hm.shape[-1]
    ys, xs = (idx // W).float(), (idx % W).float()
    cx = (xs + off[0, 0].flatten()[idx]) * STRIDE
    cy = (ys + off[0, 1].flatten()[idx]) * STRIDE
    w = wh[0, 0].flatten()[idx].exp() * STRIDE
    h = wh[0, 1].flatten()[idx].exp() * STRIDE
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=1), s


class LightDetector:
    """Image (3, H, W) entre 0 et 1 -> boîtes et scores dans les coordonnées de l'image."""

    def __init__(self, ckpt_path, device, size=1024, thr=0.05):
        self.model = LightFaceNet(pretrained=False)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(ckpt["model"])
        self.model.to(device).eval()
        self.epoch = ckpt.get("epoch")
        self.device, self.size, self.thr = device, size, thr

    @torch.inference_mode()
    def __call__(self, image):
        _, H, W = image.shape
        scale = self.size / max(H, W)
        nh, nw = round(H * scale), round(W * scale)
        x = F.interpolate(image[None].to(self.device), size=(nh, nw), mode="bilinear", align_corners=False)
        x = F.pad(x, (0, (-nw) % 32, 0, (-nh) % 32))          # multiples de 32
        with torch.autocast("cuda", dtype=torch.float16):
            hm, wh, off = self.model(x)
        boxes, scores = decode(peaks(hm.float()), wh.float(), off.float(), self.thr)
        return (boxes / scale).cpu(), scores.cpu()
