"""Zero-clutter adaptive image preview: click to zoom/restore, mouseover box for floating tooltip."""
import base64
import html
import io
import uuid


STATE_COLORS = {
    "compliant": "#24e3a4",
    "satisfied": "#24e3a4",
    "violation": "#ef4444",
    "not_satisfied": "#ef4444",
    "uncertain": "#f1b543",
    "unknown": "#f1b543",
}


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
    - Pure CSS :hover floating tooltips on detection boxes (disappears immediately on mouseleave)
    - Single click on image to zoom into fullscreen, single click again to restore
    """
    view_img = image.convert("RGB")
    ox = oy = 0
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
#{uid} {{font-family:Segoe UI,Microsoft YaHei,sans-serif;display:block;width:fit-content;max-width:100%;margin:2px 0;padding:0;background:transparent!important;border:0!important}}
#{uid} label.ovp-viewport {{display:inline-block!important;width:fit-content!important;max-width:100%!important;padding:0!important;margin:0!important;border:0!important;background:transparent!important;line-height:0!important;cursor:{'zoom-in' if enable_zoom else 'default'}}}
#{uid} .ovp-stage {{position:relative;display:inline-block;width:fit-content;max-width:100%;line-height:0;background:transparent}}
#{uid} .ovp-stage>img {{display:block;width:auto;height:auto;max-width:100%;max-height:62vh;border-radius:8px;margin:0;box-shadow:0 1px 6px rgba(15,23,42,.08)}}
#{uid} .ovp-box {{position:absolute;box-sizing:border-box;cursor: inherit;outline:none;z-index:2;transition:box-shadow .1s ease}}
#{uid} .ovp-box::before {{content:"";position:absolute;inset:-5px;background:transparent}}
#{uid} .ovp-box:hover {{z-index:30;box-shadow:0 0 0 2px #ffffff,0 0 10px rgba(56,189,248,.75)}}
#{uid} .ovp-tip {{display:none;position:absolute;min-width:200px;max-width:320px;padding:8px 11px;border-radius:8px;
  background:rgba(15,23,42,.95);color:#f8fafc!important;font-size:12.5px!important;font-weight:400!important;line-height:1.5!important;white-space:normal;
  box-shadow:0 8px 24px rgba(0,0,0,.45);pointer-events:none;z-index:40;text-align:left}}
#{uid} .ovp-box:hover>.ovp-tip {{display:block}}
#{uid} .ovp-tip strong {{display:block;font-size:13px;font-weight:600;margin-bottom:2px;color:#fff!important}}
#{uid} .ovp-tip .ovp-meta {{color:#94a3b8!important;font-size:11.5px;margin-top:2px}}
#{uid} .ovp-zoom-chk:checked+label.ovp-viewport {{position:fixed!important;inset:0!important;width:100vw!important;max-width:100vw!important;height:100vh!important;
  z-index:9999!important;background:rgba(15,23,42,.86)!important;backdrop-filter:blur(3px);display:flex!important;align-items:center!important;justify-content:center!important;
  padding:20px!important;box-sizing:border-box!important;cursor:zoom-out!important}}
#{uid} .ovp-zoom-chk:checked+label.ovp-viewport .ovp-stage>img {{width:min(92vw,calc(88vh * {iw} / {ih}))!important;max-width:92vw!important;max-height:88vh!important;height:auto!important;border-radius:10px;box-shadow:0 16px 48px rgba(0,0,0,.5)}}
#{uid} .ovp-legend {{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px;line-height:1.4}}
#{uid} .ovp-chip {{font-size:12px;padding:2px 8px;border-radius:999px;background:#0f172a;color:#f1f5f9}}
</style>
""".strip()

    overlays = []
    chips = []
    indexed = list(enumerate(boxes or [], 1))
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
        color = STATE_COLORS.get(state, "#24e3a4")
        dashed = "dashed" if state in ("uncertain", "unknown") else "solid"
        label = html.escape(str(b.get("label") or "目标"))
        detail = html.escape(str(b.get("detail") or ""))
        score_str = f" ({round(float(b['score'])*100)}%)" if "score" in b and b["score"] is not None and not state else ""
        size_px = f"{round(bx2 - bx1)}×{round(by2 - by1)} px"

        v_pos = "bottom:calc(100% + 8px)" if py > 20 else "top:calc(100% + 8px)"
        h_pos = "right:0" if px > 62 else "left:0"
        detail_html = f"<div>{detail}</div>" if detail else ""
        prefix = "" if label.startswith(("#", "人员#", "轨迹")) else f"#{idx} "
        overlays.append(
            f'<div class="ovp-box" style="left:{px:.2f}%;top:{py:.2f}%;width:{pw:.2f}%;height:{ph:.2f}%;'
            f'border:2px {dashed} {color}">'
            f'<div class="ovp-tip" style="{v_pos};{h_pos};border:1.5px solid {color}">'
            f'<strong>{prefix}{label}{score_str}</strong>'
            f'{detail_html}'
            f'<div class="ovp-meta">框像素：{size_px}</div>'
            f'</div></div>'
        )

    if show_legend:
        for idx, b in indexed:
            state = str(b.get("state") or "")
            color = STATE_COLORS.get(state, "#24e3a4")
            label = html.escape(str(b.get("label") or "目标"))
            chips.append(f'<span class="ovp-chip" style="border:1.5px solid {color}">#{idx} {label}</span>')

    header = (
        f'<div style="font-size:13px;font-weight:600;color:#334155;margin-bottom:4px">'
        f'{html.escape(title)}（鼠标移至框上显示说明，点击图片放大/恢复）</div>'
        if title else ""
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
    return f'{style}<div id="{uid}">{header}{body}{legend}</div>'
