"""Session-scoped, explicitly confirmed detection samples."""
import hashlib
import json
import zipfile
from pathlib import Path
from uuid import uuid4

from PIL import Image

from src.evaluation import validate_boxes
from src.far_ppe_trainer import TARGET_NAMES
from src.query_plan import ALIASES


def current_sample(ctrl):
    if ctrl.active or ctrl.selected is None:
        raise ValueError("请等待识别完成并选择图片或视频关键帧。")
    if ctrl.kind == "video":
        index = int(ctrl.selected)
        record = ctrl.video.record
        frame = record["frames"][index]
        rows = [[obj.get("label", "person"), *obj["bbox"]]
                for obj in frame.get("objects", frame.get("persons", []))]
        return Path(ctrl.video.frame_path(index, original=True)), rows, record["id"], frame["time"]
    _, rows, _ = ctrl.images.details(ctrl.selected)
    return Path(ctrl.selected_image_path()), rows, ctrl.selected, None


def load_sample(ctrl):
    path, rows, source, time = current_sample(ctrl)
    with Image.open(path) as image:
        size = image.size
    return str(path), rows, (source, time), f"原图 {size[0]} × {size[1]} 像素，请补齐所有训练类别的框并删除错框。"


def collect_sample(ctrl, key, rows):
    path, _, source, time = current_sample(ctrl)
    if key != (source, time):
        raise ValueError("当前素材已变化，请重新载入标注。")
    boxes = []
    for row in rows:
        if all(value is None or str(value).strip() == "" for value in row):
            continue
        if len(row) != 5 or not isinstance(row[0], str) or not row[0].strip():
            raise ValueError("请填写类别与四个边界坐标。")
        label = row[0].strip().lower()
        try:
            coords = [float(v) for v in row[1:]]
        except (ValueError, TypeError):
            raise ValueError("四个坐标均需填写数字。") from None
        boxes.append({"label": ALIASES.get(label, label), "bbox": coords})
    if not boxes:
        raise ValueError("请至少确认一个目标框。")
    with Image.open(path) as image:
        validate_boxes(boxes, image.size)
        size = image.size
    content = path.read_bytes()
    identity = hashlib.sha256(content).hexdigest()
    folder = ctrl.images.workspace.directory / "confirmed"
    folder.mkdir(exist_ok=True)
    temp = folder / (uuid4().hex + ".tmp")
    metadata = dict(source=source, time=time, size=size, boxes=boxes)
    with zipfile.ZipFile(temp, "w") as archive:
        archive.writestr("image.png", content)
        archive.writestr("annotation.json", json.dumps(metadata, ensure_ascii=False))
    temp.replace(folder / (identity + ".zip"))
    return f"已确认 {len(boxes)} 个框。本次会话共 {len(list(folder.glob('*.zip')))} 张，重复图片采用最新标注。"


def export_samples(ctrl):
    folder = ctrl.images.workspace.directory / "confirmed"
    samples = sorted(folder.glob("*.zip"))
    if not samples:
        raise ValueError("请先确认并收录样本。")
    output = folder / (uuid4().hex + ".dataset")
    names = list(TARGET_NAMES.values())
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for sample in samples:
            with zipfile.ZipFile(sample) as item:
                metadata = item.read("annotation.json")
                data = json.loads(metadata)
                archive.writestr(f"images/train/{sample.stem}.png", item.read("image.png"))
                archive.writestr(f"annotations/{sample.stem}.json", metadata)
            width, height = data["size"]
            lines = []
            for obj in data["boxes"]:
                label = obj["label"]
                if label not in names:
                    names.append(label)
                x1, y1, x2, y2 = obj["bbox"]
                lines.append(f"{names.index(label)} {(x1+x2)/(2*width)} {(y1+y2)/(2*height)} {(x2-x1)/width} {(y2-y1)/height}")
            archive.writestr(f"labels/train/{sample.stem}.txt", "\n".join(lines) + "\n")
        archive.writestr("classes.txt", "\n".join(names) + "\n")
    final = folder.parent / f"reviewed-{uuid4().hex}.zip"
    output.replace(final)
    return str(final)
