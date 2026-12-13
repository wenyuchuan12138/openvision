from ultralytics import YOLO

from src.local_verifier import build_distant_context_windows
from src.safety_geometry import calculate_iou, get_pose_body_region, person_regions
from src.sliced_detection import merge_slice_detections


def refine_distant_poses(image, persons, poses, predict):
    """Recheck native-resolution crops around already detected small workers."""
    regions = person_regions(persons, poses)
    unresolved = [i for i, region in enumerate(regions) if not region["body_reliable"]]
    windows = build_distant_context_windows([persons[i] for i in unresolved], image.size,
                                            window_size=512, max_windows=4)
    candidates = []
    for window in windows:
        left, top, right, bottom = window["crop_box"]
        for pose in predict(image.crop((left, top, right, bottom))):
            x1, y1, x2, y2 = pose["bbox"]
            if ((left and x1 <= 2) or (top and y1 <= 2)
                    or (right < image.width and x2 >= right-left-2)
                    or (bottom < image.height and y2 >= bottom-top-2)):
                continue
            if get_pose_body_region(pose) is None:
                continue
            candidates.append({**pose, "bbox": [x1+left, y1+top, x2+left, y2+top],
                               "keypoints": [[x+left, y+top] if x > 0 and y > 0 else [0, 0]
                                             for x, y in pose["keypoints"]]})

    refined = list(poses)
    rescued = set()
    for candidate in merge_slice_detections(candidates):
        overlaps = sorted(((calculate_iou(p["bbox"], candidate["bbox"]), i)
                           for i, p in enumerate(persons)), reverse=True)
        overlap, owner = overlaps[0]
        if (overlap < .5 or owner not in unresolved or owner in rescued
                or (len(overlaps) > 1 and overlap - overlaps[1][0] < .1)):
            continue
        if persons[owner]["bbox"][3] - persons[owner]["bbox"][1] > 140:
            continue
        index = regions[owner]["pose_index"]
        if index is None:
            refined.append(candidate)
        else:
            refined[index] = candidate
        rescued.add(owner)
    return refined

class YOLOPoseDetector:
    """
    YOLO Pose人体关键点检测
    """

    def __init__(
        self,
        model_path = "yolo11n-pose.pt"
    ):
        self.model = YOLO(model_path)

    def predict(
        self,
        image_path,
        conf = 0.3,
        imgsz = None
    ):
        if imgsz is None:
            from src.execution_context import SMALL_OBJECTS
            imgsz = 1280 if SMALL_OBJECTS.get() else 640
        results = self.model(
            image_path,
            conf = conf,
            imgsz = int(imgsz),
            verbose = False
        )

        persons = []

        for result in results:

            boxes = result.boxes

            keypoints = result.keypoints

            for i, box in enumerate(boxes):

                x1, y1, x2, y2 = (
                    box.xyxy[0]
                    .cpu()
                    .numpy()
                )

                score = (
                    box.conf[0]
                    .cpu()
                    .item()
                )

                kp = None
                kp_conf = None

                if keypoints is not None:
                    kp = (
                        keypoints.xy[i]
                        .cpu()
                        .numpy()
                        .tolist()
                    )
                    if keypoints.conf is not None:
                        kp_conf = keypoints.conf[i].cpu().numpy().tolist()

                persons.append({
                    "label": "person",
                    "score": round(score, 4),
                    "bbox": [
                        float(x1),
                        float(y1),
                        float(x2),
                        float(y2)
                    ],
                    "keypoints": kp,
                    "keypoint_scores": kp_conf,
                    "source": "YOLO-Pose"
                })

        return persons
