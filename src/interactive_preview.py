"""Zero-clutter adaptive image preview: auto-trims uniform letterbox padding, scales cleanly to fit,
click to zoom/restore, mouseover box for high-contrast floating tooltip, plus vivid violation badges."""
import base64
import html
import io
import uuid

import numpy as np


STATE_COLORS = {
    "compliant": "#10b981",
    "satisfied": "#10b981",
    "violation": "#ff3b30",
    "not_satisfied": "#ff3b30",
    "uncertain": "#f59e0b",
    "unknown": "#f59e0b",
}


def detect_uniform_letterbox(image, tol=8.0, min_border_ratio=0.06, min_content_ratio=0.20):
    """Detect uniform solid padding borders (e.g. gray letterbox frames) without cropping real photos.

    Returns (x1, y1, x2, y2) content crop box if a uniform border is found, else None.
    """
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    if h < 48 or w < 48:
        return None

    corners = np.stack([arr[0, 0], arr[0, w - 1], arr[h - 1, 0], arr[h - 1, w - 1]], axis=0)
    bg = np.median(corners, axis=0)
    if float(np.max(np.abs(corners - bg))) > tol:
        return None

    diff = np.max(np.abs(arr - bg), axis=-1)
    row_fg = (diff > tol).mean(axis=1) > 0.015
    col_fg = (diff > tol).mean(axis=0) > 0.015
    if not row_fg.any() or not col_fg.any():
        return None

    ys = np.where(row_fg)[0]
    xs = np.where(col_fg)[0]
    y1, y2 = int(ys[0]), int(ys[-1]) + 1
    x1, x2 = int(xs[0]), int(xs[-1]) + 1

    trimmed_h = (y1 + (h - y2)) / float(h)
    trimmed_w = (x1 + (w - x2)) / float(w)
    if trimmed_h < min_border_ratio and trimmed_w < min_border_ratio:
        return None
    if (x2 - x1) < w * min_content_ratio or (y2 - y1) < h * min_content_ratio:
        return None

    strips = []
    if y1 >= 4:
        strips.append(arr[:y1, :])
    if h - y2 >= 4:
        strips.append(arr[y2:, :])
    if x1 >= 4:
        strips.append(arr[y1:y2, :x1])
    if w - x2 >= 4:
        strips.append(arr[y1:y2, x2:])
    if not strips:
        return None
    for strip in strips:
        if strip.size > 0 and float(np.std(strip)) > 4.5:
            return None
    return (x1, y1, x2, y2)


def interactive_boxes_html(
    image,
    boxes,
    title="",
    crop_region=None,
    jpeg_quality=90,
    show_legend=True,
    enable_zoom=True,
):
    """Render an aspect-adaptive image (no letterbox background panel) with:
    - Auto-trim of uniform solid padding borders so small centered frames expand cleanly
    - Responsive full-width adaptive scaling up to 74vh while preserving exact aspect ratio
    - High-contrast persistent badges on violating boxes + AAA-legibility hover tooltips
    - Single click on image to zoom into fullscreen, single click again to restore
    """
    view_img = image.convert("RGB")
    ox = oy = 0
    if crop_region is None:
        crop_region = detect_uniform_letterbox(view_img)
    if crop_region is not None:
        cx1, cy1, cx2, cy2 = (int(round(v)) for v in crop_region)
        cx1, cy1 = max(0, cx1), max(0, cy1)
        cx2, cy2 = min(view_img.width, cx2), min(view_img.height, cy2)
        if cx2 > cx1 and cy2 > cy1:
            view_img = view_img.crop((cx1, cy1, cx2, cy2))
            ox, oy = cx1, cy1

    iw, ih = max(1, view_img.width), max(1, view_img.height)
    buf = io.BytesIO()
    view_img.save(buf, format="JPEG", quality=int(jpeg_quality))
    data_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    uid = "ovp-" + uuid.uuid4().hex[:8]
    chk_id = uid + "-zoom"

    style = f"""
<style>
#{uid} {{font-family:Segoe UI,Microsoft YaHei,sans-serif;display:block;width:100%;max-width:100%;margin:2px 0;padding:0;background:transparent!important;border:0!important}}
#{uid} .ovp-zoom-chk {{display:none!important;position:absolute!important;opacity:0!important;pointer-events:none!important;width:0!important;height:0!important}}
#{uid} label.ovp-viewport {{display:block!important;width:100%!important;max-width:100%!important;padding:0!important;margin:0!important;border:0!important;background:transparent!important;line-height:0!important;cursor:{'zoom-in' if enable_zoom else 'default'}}}
#{uid} .ovp-stage {{position:relative;display:block;width:min(100%,calc(74vh * {iw} / {ih}));max-width:100%;margin:0 auto;line-height:0;background:transparent}}
#{uid} .ovp-stage>img {{display:block;width:100%;height:auto;border-radius:8px;margin:0;box-shadow:0 1px 6px rgba(15,23,42,.08)}}
#{uid} .ovp-box {{position:absolute;box-sizing:border-box;cursor:inherit;outline:none;z-index:2;transition:box-shadow .1s ease}}
#{uid} .ovp-box-viol {{z-index:8;box-shadow:0 0 0 1px rgba(0,0,0,.62),0 0 9px rgba(255,59,48,.48)}}
#{uid} .ovp-box::before {{content:"";position:absolute;inset:-5px;background:transparent}}
#{uid} .ovp-box:hover {{z-index:35;box-shadow:0 0 0 2px #ffffff,0 0 12px rgba(250,204,21,.9)}}
#{uid} .ovp-vbadge {{position:absolute;left:-2px;padding:2px 7px!important;border-radius:5px!important;
  background:#b91c1c!important;color:#fef08a!important;-webkit-text-fill-color:#fef08a!important;
  border:1.5px solid #fde047!important;font-size:12px!important;font-weight:800!important;line-height:1.3!important;
  white-space:nowrap!important;box-shadow:0 2px 7px rgba(0,0,0,.72)!important;text-shadow:0 1px 2px rgba(0,0,0,.92)!important;
  pointer-events:none!important;z-index:12;letter-spacing:.2px}}
#{uid} .ovp-tip {{display:none;position:absolute;width:max-content;min-width:130px;max-width:280px;padding:8px 12px!important;border-radius:8px!important;
  background:rgba(15,23,42,.97)!important;color:#ffffff!important;font-size:13px!important;font-weight:600!important;line-height:1.5!important;white-space:normal;
  box-shadow:0 8px 22px rgba(0,0,0,.58)!important;pointer-events:none;z-index:45;text-align:left}}
#{uid} .ovp-tip-viol {{background:linear-gradient(180deg,#450a0a 0%,#240404 100%)!important;border:2px solid #fde047!important}}
#{uid} .ovp-tip-warn {{background:rgba(28,25,23,.97)!important;border:2px solid #fbbf24!important}}
#{uid} .ovp-tip-ok {{background:rgba(15,23,42,.97)!important;border:1.5px solid #34d399!important}}
#{uid} .ovp-box:hover>.ovp-tip {{display:block}}
#{uid} .ovp-tip strong {{display:block;font-size:14px!important;font-weight:800!important;margin-bottom:3px;color:#ffffff!important;-webkit-text-fill-color:#ffffff!important}}
#{uid} .ovp-tip .ovp-detail-viol {{color:#fde047!important;-webkit-text-fill-color:#fde047!important;font-size:13.5px!important;font-weight:800!important;letter-spacing:.2px}}
#{uid} .ovp-tip .ovp-detail-warn {{color:#fcd34d!important;-webkit-text-fill-color:#fcd34d!important;font-size:13px!important;font-weight:700!important}}
#{uid} .ovp-tip .ovp-detail-ok {{color:#6ee7b7!important;-webkit-text-fill-color:#6ee7b7!important;font-size:13px!important;font-weight:700!important}}
#{uid} .ovp-tip .ovp-meta {{color:#cbd5e1!important;-webkit-text-fill-color:#cbd5e1!important;font-size:11.5px!important;font-weight:500!important;margin-top:3px}}
#{uid} .ovp-zoom-chk:checked+label.ovp-viewport {{position:fixed!important;inset:0!important;width:100vw!important;max-width:100vw!important;height:100vh!important;
  z-index:9999!important;background:rgba(15,23,42,.88)!important;backdrop-filter:blur(3px);display:flex!important;align-items:center!important;justify-content:center!important;
  padding:20px!important;box-sizing:border-box!important;cursor:zoom-out!important}}
#{uid} .ovp-zoom-chk:checked+label.ovp-viewport .ovp-stage {{width:min(92vw,calc(88vh * {iw} / {ih}))!important;max-width:92vw!important;margin:0!important}}
#{uid} .ovp-zoom-chk:checked+label.ovp-viewport .ovp-stage>img {{width:100%!important;height:auto!important;max-height:88vh!important;border-radius:10px;box-shadow:0 16px 48px rgba(0,0,0,.5)}}
#{uid} .ovp-vstrip {{display:flex;flex-wrap:wrap;align-items:center;gap:7px;margin-top:8px;padding:8px 11px;border-radius:8px;background:#1e1b18;border:1.5px solid #dc2626;line-height:1.45}}
#{uid} .ovp-vstrip-title {{font-size:13px!important;font-weight:800!important;color:#fde047!important;-webkit-text-fill-color:#fde047!important;margin-right:2px}}
#{uid} .ovp-vpill {{display:inline-block;padding:2px 9px;border-radius:999px;background:#b91c1c!important;color:#fef08a!important;-webkit-text-fill-color:#fef08a!important;border:1px solid #fde047;font-size:12.5px!important;font-weight:700!important}}
#{uid} .ovp-legend {{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px;line-height:1.4}}
#{uid} .ovp-chip {{font-size:12px;padding:2px 8px;border-radius:999px;background:#0f172a;color:#f1f5f9!important}}
</style>
""".strip()

    overlays = []
    chips = []
    violation_pills = []
    placed_badge_slots: list[tuple[float, float]] = []
    indexed = list(enumerate(boxes or [], 1))
    viol_count = sum(str(b.get("state") or "") in ("violation", "not_satisfied") for _, b in indexed)

    for idx, b in indexed:
        st_raw = str(b.get("state") or "")
        if st_raw in ("violation", "not_satisfied") and (b.get("badge") or b.get("detail")):
            lbl_clean = html.escape(str(b.get("label") or f"#{idx}"))
            rsn_clean = html.escape(str(b.get("badge") or b.get("detail") or "违规"))
            violation_pills.append(f'<span class="ovp-vpill">{lbl_clean}：{rsn_clean}</span>')

    # Place smaller boxes later in DOM so tiny nested boxes win :hover hit-testing
    for idx, b in sorted(
        indexed,
        key=lambda item: (item[1]["bbox"][2] - item[1]["bbox"][0]) * (item[1]["bbox"][3] - item[1]["bbox"][1]),
        reverse=True,
    ):
        bx1, by1, bx2, by2 = (float(v) for v in b["bbox"])
        x1, y1, x2, y2 = bx1 - ox, by1 - oy, bx2 - ox, by2 - oy
        if x2 <= 0 or y2 <= 0 or x1 >= iw or y1 >= ih:
            continue
        x1, y1 = max(0.0, x1), max(0.0, y1)
        x2, y2 = min(float(iw), x2), min(float(ih), y2)
        pw, ph = max(0.4, (x2 - x1) * 100.0 / iw), max(0.4, (y2 - y1) * 100.0 / ih)
        px, py = x1 * 100.0 / iw, y1 * 100.0 / ih
        state = str(b.get("state") or "")
        is_viol = state in ("violation", "not_satisfied")
        is_warn = state in ("uncertain", "unknown")
        color = STATE_COLORS.get(state, "#10b981")
        dashed = "dashed" if is_warn else "solid"
        border_w = "2.5px" if is_viol else "2px"
        box_cls = "ovp-box ovp-box-viol" if is_viol else "ovp-box"
        tip_cls = "ovp-tip ovp-tip-viol" if is_viol else ("ovp-tip ovp-tip-warn" if is_warn else "ovp-tip ovp-tip-ok")
        det_cls = "ovp-detail-viol" if is_viol else ("ovp-detail-warn" if is_warn else "ovp-detail-ok")

        label = html.escape(str(b.get("label") or "目标"))
        detail = html.escape(str(b.get("detail") or ""))
        badge_raw = str(b.get("badge") or "").strip()
        score_str = f" ({round(float(b['score'])*100)}%)" if "score" in b and b["score"] is not None and not state else ""
        size_px = f"{round(bx2 - bx1)}×{round(by2 - by1)} px"

        v_pos = "bottom:calc(100% + 8px)" if py > 20 else "top:calc(100% + 8px)"
        h_pos = "right:0" if px > 62 else "left:0"
        detail_html = f'<div class="{det_cls}">{detail}</div>' if detail else ""
        prefix = "" if ("#" in label or label.startswith(("人员", "轨迹", "违规", "车辆", "T"))) else f"#{idx} "
        meta_html = "" if b.get("compact") else f'<div class="ovp-meta">框像素：{size_px}</div>'

        badge_html = ""
        if is_viol and badge_raw:
            badge_y = py - 3.5 if py > 6 else (py + ph + 1.0)
            # Avoid overlapping persistent badges when many violating cars line up closely
            min_dx = 11.5 if viol_count > 6 else 7.5
            too_close = any(abs(px - sx) < min_dx and abs(badge_y - sy) < 4.5 for sx, sy in placed_badge_slots)
            if not too_close:
                placed_badge_slots.append((px, badge_y))
                b_pos = "bottom:calc(100% + 3px)" if py > 6 else "top:calc(100% + 3px)"
                short_id = label.split()[0] if label.startswith(("#", "T")) else f"#{idx}"
                badge_text = html.escape(f"{short_id} {badge_raw}")
                badge_html = f'<span class="ovp-vbadge" style="{b_pos}">{badge_text}</span>'

        overlays.append(
            f'<div class="{box_cls}" style="left:{px:.2f}%;top:{py:.2f}%;width:{pw:.2f}%;height:{ph:.2f}%;'
            f'border:{border_w} {dashed} {color}">'
            f'{badge_html}'
            f'<div class="{tip_cls}" style="{v_pos};{h_pos}">'
            f'<strong>{prefix}{label}{score_str}</strong>'
            f'{detail_html}'
            f'{meta_html}'
            f'</div></div>'
        )

    if show_legend:
        for idx, b in indexed:
            state = str(b.get("state") or "")
            color = STATE_COLORS.get(state, "#10b981")
            label = html.escape(str(b.get("label") or "目标"))
            chips.append(f'<span class="ovp-chip" style="border:1.5px solid {color}">#{idx} {label}</span>')

    header = (
        f'<div style="font-size:13px;font-weight:600;color:#334155;margin-bottom:4px">'
        f'{html.escape(title)}（鼠标移至框上显示说明，点击图片放大/恢复）</div>'
        if title else ""
    )
    vstrip = ""
    if violation_pills:
        shown = violation_pills[:16]
        more = (
            f'<span class="ovp-vpill">…共 {len(violation_pills)} 项违规（悬停红框查看逐车详情）</span>'
            if len(violation_pills) > 16 else ""
        )
        vstrip = (
            f'<div class="ovp-vstrip">'
            f'<span class="ovp-vstrip-title">违规详情（共 {len(violation_pills)} 辆）：</span>'
            f'{"".join(shown)}{more}'
            f'</div>'
        )
    legend = (
        f'<div class="ovp-legend">{"".join(chips)}</div>'
        if show_legend and chips else ""
    )
    stage_inner = f'<div class="ovp-stage"><img src="{data_url}" alt="识别画面">{"".join(overlays)}</div>'
    if enable_zoom:
        body = (
            f'<input type="checkbox" id="{chk_id}" class="ovp-zoom-chk" hidden>'
            f'<label for="{chk_id}" class="ovp-viewport">{stage_inner}</label>'
        )
    else:
        body = stage_inner
    return f'{style}<div id="{uid}">{header}{body}{vstrip}{legend}</div>'
