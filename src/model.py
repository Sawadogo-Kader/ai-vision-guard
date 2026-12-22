import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


def build_model(num_classes=2):
    # 1. Faster R-CNN pré-entraîné sur COCO
    model = fasterrcnn_resnet50_fpn(
        weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT,
        min_size=640, max_size=640,      # pas d'agrandissement des découpes 640x640
        box_detections_per_img=500,      # beaucoup de visages dans les foules
    )

    # 2. Ancres adaptées aux petits visages : une taille par niveau du FPN (5 niveaux)
    #    3 formes par taille (comme à l'origine) -> la tête RPN pré-entraînée reste compatible
    model.rpn.anchor_generator = AnchorGenerator(
        sizes=((8,), (16,), (32,), (64,), (128,)),
        aspect_ratios=((0.75, 1.0, 1.5),) * 5,   # visages : à peu près carrés, un peu plus hauts
    )

    # 3. Nouvelle tête de classification : fond + visage
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def set_eval_resolution(model, size=1024):
    """En évaluation : images entières à 1024 px, sans redimensionnement."""
    model.transform.min_size = (size,)
    model.transform.max_size = size