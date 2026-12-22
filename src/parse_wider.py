from pathlib import Path


def parse_wider(annotation_file):
    lines = Path(annotation_file).read_text().strip().split("\n")
    images = []
    i = 0
    while i < len(lines):
        path = lines[i].strip()        # ligne i   : chemin de l'image
        n = int(lines[i + 1])          # ligne i+1 : nombre de visages
        boxes, attrs = [], []

        # TODO 1 : lire les n lignes de visages
        for j in range(n):
            values = list(map(int, lines[i + 2 + j].split()))
            boxes.append(values[:4])   # x, y, w, h
            attrs.append(values[4:])   # blur, expression, illum, invalid, occlusion, pose

        images.append({"path": path, "boxes": boxes, "attrs": attrs})

        # TODO 2 : avancer i
        # chemin (1) + nombre (1) + lignes de visages
        # piège : si n == 0, il y a quand même 1 ligne de zéros
        i += 2 + max(n, 1)

    return images


if __name__ == "__main__":
    train = parse_wider("data/raw/wider_face_split/wider_face_train_bbx_gt.txt")

    # TODO 3 : statistiques
    n_images = len(train)
    n_faces = sum(len(img["boxes"]) for img in train)
    n_empty = sum(1 for img in train if len(img["boxes"]) == 0)

    print(f"Images         : {n_images}")
    print(f"Visages        : {n_faces}")
    print(f"Images vides   : {n_empty}")
    print(f"Moyenne/image  : {n_faces / n_images:.1f}")
    print("Exemple :", train[0])