"""Конвертер LabelMe JSON -> YOLO формат для датасета LED.

Создаёт dataset/{images,labels}/{train,val}/: картинки — симлинки на
оригиналы (без копирования 4 ГБ), разметка — YOLO txt.
"""
import json
import os
import random
import glob

SRC = "/Users/ivan/Downloads/Visual LED Status Dataset for Machine Learning Applications/Visual LED Status Dataset for Machine Learning Applications"
OUT = "/Users/ivan/whereislamp/dataset"

# классы: id -> имя; маппинг LabelMe-метки -> id
CLASSES = [
    "white_on", "white_off",
    "red_on", "red_off",
    "green_on", "green_off",
    "yellow_on", "yellow_off",
]
LABEL_MAP = {
    "LED_ON": 0, "LED_OFF": 1,
    "RED_LED_ON": 2, "RED_LED_OFF": 3,
    "GREEN_LED_ON": 4, "GREEN_LED_OFF": 5,
    "YELLOW_LED_ON": 6, "YELLOW_LED_OFF": 7,
}
FOLDERS = ["White LEDs", "Coloured LEDs"]

VAL_RATIO = 0.1
SEED = 42


def convert_one(json_path, folder):
    with open(json_path) as f:
        data = json.load(f)
    w, h = data["imageWidth"], data["imageHeight"]
    boxes = []
    for s in data["shapes"]:
        cls = LABEL_MAP.get(s["label"])
        if cls is None or s["shape_type"] != "rectangle" or len(s["points"]) != 2:
            continue
        (x1, y1), (x2, y2) = s["points"]
        cx = ((x1 + x2) / 2) / w
        cy = ((y1 + y2) / 2) / h
        bw = abs(x2 - x1) / w
        bh = abs(y2 - y1) / h
        if bw <= 0 or bh <= 0:
            continue
        boxes.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return boxes, data["imagePath"]


def main():
    random.seed(SEED)
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            os.makedirs(os.path.join(OUT, kind, split), exist_ok=True)

    n_used = n_skipped = 0
    per_class = [0] * len(CLASSES)
    samples = []
    for folder in FOLDERS:
        samples += [(folder, p) for p in sorted(glob.glob(os.path.join(SRC, folder, "*.json")))]
    random.shuffle(samples)
    n_val = int(len(samples) * VAL_RATIO)

    for i, (folder, json_path) in enumerate(samples):
        split = "val" if i < n_val else "train"
        boxes, img_name = convert_one(json_path, folder)
        if not boxes:
            n_skipped += 1
            continue
        src_img = os.path.join(SRC, folder, img_name)
        if not os.path.exists(src_img):
            n_skipped += 1
            continue
        stem = f"{folder.replace(' ', '_')}_{os.path.splitext(img_name)[0]}"
        img_link = os.path.join(OUT, "images", split, stem + ".jpg")
        lbl_out = os.path.join(OUT, "labels", split, stem + ".txt")
        if not os.path.lexists(img_link):
            os.symlink(src_img, img_link)
        with open(lbl_out, "w") as f:
            f.write("\n".join(boxes) + "\n")
        for b in boxes:
            per_class[int(b.split()[0])] += 1
        n_used += 1

    yaml_path = os.path.join(OUT, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"path: {OUT}\ntrain: images/train\nval: images/val\n\n")
        f.write("names:\n")
        for i, name in enumerate(CLASSES):
            f.write(f"  {i}: {name}\n")

    print(f"использовано: {n_used}, пропущено (нет нужных классов): {n_skipped}")
    print("боксов по классам:", dict(zip(CLASSES, per_class)))
    print(f"yaml: {yaml_path}")


if __name__ == "__main__":
    main()
