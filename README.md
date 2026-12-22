# AI Vision Guard

Détection et anonymisation automatique des visages dans les vidéos, du PC jusqu'au téléphone.

**Démo en direct (caméra du téléphone) :** https://sawadogo-kader.github.io/ai-vision-guard/
Tout est calculé dans le navigateur : aucune image ne quitte le téléphone.

## Pipeline

```
Image → CNN (détection) → boîtes + scores → suivi ByteTrack → règles → flou
        └─ perception ─┘                    └──────── décision (symbolique) ────────┘
```

Approche hybride : le réseau de neurones *voit*, des règles explicites *décident*
(seuil de score, formes impossibles rejetées, boîtes élargies de 20 %, un visage perdu
reste flouté quelques images).

## Modèles (WIDER FACE, validation : 3 226 images, 39 112 visages)

| Modèle | Taille | AP (IoU 0,5) | Recall petits / moyens / grands (seuil 0,3) | Vitesse (RTX 3050) |
|---|---|---|---|---|
| Faster R-CNN ResNet50-FPN, 1024 px | 165 Mo | 73,4 % | 51,8 / 87,8 / 96,5 % | 9,9 img/s |
| Faster R-CNN ResNet50-FPN, 1600 px | 165 Mo | 78,7 % | 64,1 / 88,7 / 95,3 % | 2,6 img/s |
| **Léger : MobileNetV3 + CenterNet**, 1024 px | **12 Mo** | 70,2 % | 55,9 / 81,8 / 89,8 % | **66,5 img/s** |

Petits : < 16 px de haut, moyens : 16–64 px, grands : > 64 px.
Le Faster R-CNN sert de référence de précision ; le modèle léger tourne sur téléphone.

## Utilisation

```bash
python -m venv venv && source venv/bin/activate
pip install torch torchvision opencv-python matplotlib onnx onnxruntime onnxscript
```

WIDER FACE doit être placé dans `data/raw/` (`WIDER_train/`, `WIDER_val/`, `wider_face_split/`).

| Commande | Rôle |
|---|---|
| `python src/train.py` | entraîner le Faster R-CNN |
| `python src/train_light.py` | entraîner le modèle léger |
| `python src/evaluate.py --ckpt checkpoints/epoch_11.pt` | évaluer (ajouter `--arch light` pour le léger) |
| `python src/anonymize_video.py --input video.mp4` | anonymiser une vidéo (`--debug` : afficher le suivi) |
| `python src/export_onnx.py` | exporter le modèle léger pour le navigateur (`docs/face.onnx`) |
| `python -m http.server -d docs 8000` | tester la démo en local sur `http://localhost:8000` |

## Organisation

- `src/` : modèles, entraînement, évaluation, suivi (`tracker.py`), anonymisation vidéo
- `docs/` : la démo web (onnxruntime-web), publiée avec GitHub Pages
- `reports/` : résultats d'évaluation et courbes precision-recall
- `notebooks/` : exploration du dataset
- `plan.tex` / `plan.pdf` : plan du projet
