"""Stage 1: Vehicle Motion-State Recognition -> Explicit State Tokens.

Distinguishes stationary/parked vehicles (<STATE_STATIC>) from moving/driving vehicles
(<STATE_MOVING>) or ambiguous cases (<STATE_UNCERTAIN>) before running Chinese traffic
violation rules, preventing dynamic cars from being falsely cited for illegal parking
and parked cars from being falsely cited for red-light running or lane crossing.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from src.safety_geometry import area, box_center, intersection

TOKEN_STATIC = "<STATE_STATIC>"
TOKEN_MOVING = "<STATE_MOVING>"
TOKEN_UNCERTAIN = "<STATE_UNCERTAIN>"

MOTION_LABEL_ZH = {
    TOKEN_STATIC: "静态停放",
    TOKEN_MOVING: "动态行驶",
    TOKEN_UNCERTAIN: "动静待复核",
}


@dataclass
class MotionStateToken:
    token: str
    label_zh: str
    prob_moving: float
    prob_static: float
    source: str
    cues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "motion_token": self.token,
            "motion_label_zh": self.label_zh,
            "prob_moving": round(float(self.prob_moving), 3),
            "prob_static": round(float(self.prob_static), 3),
            "source": self.source,
            "cues": list(self.cues),
        }


def _blur_and_lamp_cues(image, bbox):
    """Extract directional motion-blur anisotropy and luminous headlight/taillight cues."""
    if image is None:
        return 0.0, 0.0, []
    w, h = image.size
    x1 = max(0, int(round(bbox[0])))
    y1 = max(0, int(round(bbox[1])))
    x2 = min(w, int(round(bbox[2])))
    y2 = min(h, int(round(bbox[3])))
    bw, bh = x2 - x1, y2 - y1
    if bw < 28 or bh < 24:
        return 0.0, 0.0, []

    crop = np.asarray(image.crop((x1, y1, x2, y2)).convert("RGB"))
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)

    # 1. Wheel / lower-body directional gradient anisotropy
    wheel_band = gray[int(bh * 0.52):, :]
    gx = cv2.Sobel(wheel_band, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(wheel_band, cv2.CV_32F, 0, 1, ksize=3)
    ex = float(np.mean(np.abs(gx))) + 1e-5
    ey = float(np.mean(np.abs(gy))) + 1e-5
    aniso = max(ex / ey, ey / ex)
    lap_var = float(cv2.Laplacian(wheel_band, cv2.CV_32F).var())

    mv, st = 0.0, 0.0
    cues = []
    if aniso >= 1.85 and lap_var < 260.0:
        mv += 0.28
        cues.append(f"车轮/下缘呈方向性运动模糊（各向异性 {aniso:.2f}）")
    elif aniso <= 1.28 and lap_var >= 380.0:
        st += 0.20
        cues.append("车轮与车身边缘清晰无拖影")

    # 2. Luminous taillight/brake-light (bright red) & headlight (bright white/amber) cues
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    mid_band = hsv[int(bh * 0.25):int(bh * 0.72), :]
    sat = mid_band[:, :, 1]
    val = mid_band[:, :, 2]
    hue = mid_band[:, :, 0]
    total = max(1, mid_band.shape[0] * mid_band.shape[1])

    red_lamp = (val >= 195) & (sat >= 135) & ((hue <= 10) | (hue >= 168))
    white_lamp = (val >= 242) & (sat <= 38)
    red_ratio = float(red_lamp.sum()) / total
    white_ratio = float(white_lamp.sum()) / total
    if 0.004 <= red_ratio <= 0.12:
        mv += 0.22
        cues.append("检测到尾灯/刹车灯点亮特征")
    elif 0.005 <= white_ratio <= 0.10:
        mv += 0.14
        cues.append("检测到前照灯/日行灯高亮特征")

    return mv, st, cues


def _vlm_motion_cue(image, bbox, vlm):
    """Optional Qwen3-VL semantic motion-state token check when GPU VLM is enabled."""
    if vlm is None or image is None or not hasattr(vlm, "ask"):
        return 0.0, 0.0, []
    try:
        w, h = image.size
        bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad_x, pad_y = bw * 0.35, bh * 0.35
        crop = image.crop((
            max(0, int(round(bbox[0] - pad_x))),
            max(0, int(round(bbox[1] - pad_y))),
            min(w, int(round(bbox[2] + pad_x))),
            min(h, int(round(bbox[3] + pad_y))),
        ))
        prompt = (
            "判断图中主体车辆当前是正在道路上动态行驶还是静态停放。"
            "只输出 <STATE_MOVING> 或 <STATE_STATIC> 或 <STATE_UNCERTAIN>，后跟一句简短视觉理由。"
        )
        reply = str(vlm.ask(crop, prompt) or "")
        if TOKEN_MOVING in reply:
            return 0.55, 0.0, ["VLM语义判定：动态行驶"]
        if TOKEN_STATIC in reply:
            return 0.0, 0.55, ["VLM语义判定：静态停放"]
    except Exception:
        pass
    return 0.0, 0.0, []


def estimate_image_motion_token(
    image,
    vehicle_box,
    vehicle_type: str,
    context_dets: list[dict],
    *,
    image_size: tuple[int, int] | None = None,
    has_rider: bool | None = None,
    peer_vehicles: list[dict] | None = None,
    vlm=None,
) -> MotionStateToken:
    """Infer <STATE_STATIC> / <STATE_MOVING> / <STATE_UNCERTAIN> token for a single image vehicle."""
    if image_size is None and image is not None:
        image_size = image.size
    img_w, img_h = image_size or (1280, 720)
    x1, y1, x2, y2 = (float(v) for v in vehicle_box)
    vw, vh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    vcx, vcy = box_center(vehicle_box)
    foot = [x1, y2 - 0.28 * vh, x2, y2]
    foot_area = max(1e-9, area(foot))

    moving_score = 0.0
    static_score = 0.0
    cues: list[str] = []

    # 1. Visual blur & lamp cues
    mv_vis, st_vis, vis_cues = _blur_and_lamp_cues(image, vehicle_box)
    moving_score += mv_vis
    static_score += st_vis
    cues.extend(vis_cues)

    # 2. Motorcycle / bicycle rider presence is a strong physical motion indicator
    if vehicle_type in ("motorcycle", "bicycle"):
        if has_rider is True:
            moving_score += 0.65
            cues.append("检测到骑手在位骑行")
        elif has_rider is False:
            static_score += 0.70
            cues.append("车辆无骑手在位，呈静态停放")

    # 2b. Peer-vehicle parking formation cue (parked queues / parking-lot rows vs isolated lane driving)
    if peer_vehicles:
        close_peers = 0
        for pv in peer_vehicles:
            pb = pv.get("bbox")
            if not pb or pb == vehicle_box:
                continue
            pw, ph = max(1.0, pb[2] - pb[0]), max(1.0, pb[3] - pb[1])
            pcx, pcy = box_center(pb)
            if abs(pcx - vcx) < 2.0 and abs(pcy - vcy) < 2.0:
                continue
            scale_sim = min(ph, vh) / max(ph, vh)
            if scale_sim >= 0.48 and abs(pcx - vcx) <= 1.85 * max(vw, pw) and abs(pb[3] - y2) <= 0.75 * max(vh, ph):
                close_peers += 1
        if close_peers >= 2:
            static_score += 0.46
            cues.append(f"与相邻 {close_peers} 辆同尺度车辆呈成排停放队列")
        elif close_peers == 0 and len(peer_vehicles) >= 12 and 0.20 * img_w <= vcx <= 0.85 * img_w and y2 >= 0.55 * img_h:
            moving_score += 0.34
            cues.append("独立位于开阔行车通道中央")

    # 3. Spatial road-context & parking geometry cues
    sidewalks = [d for d in context_dets if d.get("label") == "sidewalk"]
    crosswalks = [d for d in context_dets if d.get("label") == "crosswalk"]
    no_parking = [d for d in context_dets if d.get("label") == "no parking sign"]
    hydrants = [d for d in context_dets if d.get("label") == "fire hydrant"]
    red_lights = [d for d in context_dets if d.get("label") in ("red traffic light", "traffic light")]

    on_sidewalk = any(intersection(foot, sw["bbox"]) / foot_area >= 0.45 for sw in sidewalks)
    on_crosswalk = any(intersection(foot, cw["bbox"]) / foot_area >= 0.28 for cw in crosswalks)
    near_no_park = any(
        abs(box_center(s["bbox"])[0] - vcx) <= max(1.25 * vw, 110.0)
        and box_center(s["bbox"])[1] <= y2 + 0.35 * vh
        for s in no_parking
    )
    near_hydrant = any(
        abs(box_center(h["bbox"])[0] - vcx) <= max(1.15 * vw, 95.0)
        and abs(box_center(h["bbox"])[1] - y2) <= max(0.85 * vh, 80.0)
        for h in hydrants
    )

    if on_sidewalk:
        static_score += 0.60
        cues.append("车底位于人行道停放区域")
    if near_hydrant or near_no_park:
        # Curbside parking next to hydrant / no-parking sign without active intersection signal
        if not red_lights:
            static_score += 0.42
            cues.append("贴近路缘消防栓/禁停标志区域")
    if red_lights and (on_crosswalk or (0.18 * img_w <= vcx <= 0.82 * img_w and y2 >= 0.36 * img_h)):
        moving_score += 0.55
        cues.append("位于信号灯路口机动车道通行区")
    elif on_crosswalk and not red_lights and not on_sidewalk:
        # Crosswalk without traffic light: check whether parked curbside or driving through center
        if vcx < 0.22 * img_w or vcx > 0.78 * img_w:
            static_score += 0.35
            cues.append("靠近路侧斑马线边缘停靠")
        else:
            moving_score += 0.25
            cues.append("位于道路中央斑马线通行区")

    # 4. Optional VLM semantic confirmation
    mv_vlm, st_vlm, vlm_cues = _vlm_motion_cue(image, vehicle_box, vlm)
    moving_score += mv_vlm
    static_score += st_vlm
    cues.extend(vlm_cues)

    # Normalize into probabilities and emit discrete state token
    total = moving_score + static_score
    if total <= 1e-6:
        prob_moving, prob_static = 0.5, 0.5
        token = TOKEN_UNCERTAIN
        cues.append("单图缺乏明确动静线索，标记为待复核")
    else:
        prob_moving = moving_score / total
        prob_static = static_score / total
        if (moving_score - static_score) >= 0.22:
            token = TOKEN_MOVING
        elif (static_score - moving_score) >= 0.22:
            token = TOKEN_STATIC
        else:
            token = TOKEN_UNCERTAIN
            cues.append("动静线索相近，保守标记为待复核")

    return MotionStateToken(
        token=token,
        label_zh=MOTION_LABEL_ZH[token],
        prob_moving=prob_moving,
        prob_static=prob_static,
        source="image_multicue" + ("+vlm" if vlm_cues else ""),
        cues=cues,
    )


def estimate_video_motion_token(
    speed_norm: float,
    displacement_norm: float,
    dwell_seconds: float,
    *,
    move_speed_thr: float = 0.020,
    static_disp_thr: float = 0.018,
    min_dwell_sec: float = 1.2,
) -> MotionStateToken:
    """Emit high-confidence physical motion token from continuous video tracking."""
    if speed_norm >= move_speed_thr and displacement_norm > static_disp_thr:
        return MotionStateToken(
            token=TOKEN_MOVING,
            label_zh=MOTION_LABEL_ZH[TOKEN_MOVING],
            prob_moving=0.95,
            prob_static=0.05,
            source="video_kinematics",
            cues=[f"视频轨迹连续位移（速度 {speed_norm:.3f} 帧对角/秒）"],
        )
    if dwell_seconds >= min_dwell_sec and displacement_norm <= static_disp_thr:
        return MotionStateToken(
            token=TOKEN_STATIC,
            label_zh=MOTION_LABEL_ZH[TOKEN_STATIC],
            prob_moving=0.05,
            prob_static=0.95,
            source="video_kinematics",
            cues=[f"视频轨迹持续静止 {dwell_seconds:.1f} 秒"],
        )
    return MotionStateToken(
        token=TOKEN_UNCERTAIN,
        label_zh=MOTION_LABEL_ZH[TOKEN_UNCERTAIN],
        prob_moving=0.5,
        prob_static=0.5,
        source="video_kinematics",
        cues=["视频轨迹观察时长较短，动静状态待确认"],
    )
