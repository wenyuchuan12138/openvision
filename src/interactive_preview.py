"""Zero-clutter interactive image preview with pure-CSS hover/click floating detail bubbles."""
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


def interactive_boxes_html(image, boxes, title="", crop_region=None, jpeg_quality=90):
    """Render clean bounding boxes (no inline text clutter) with hover/focus floating bubbles.

    Uses percentage-positioned hitboxes + pure CSS :hover/:focus-within so it works
    reliably inside Colab/Jupyter HTML outputs, Gradio HTML blocks, and mobile taps.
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

    style = f"""
<style>
#{uid} {{font-family:Segoe UI,Microsoft YaHei,sans-serif;max-width:100%;margin:8px 0;color:#e2e8f0}}
#{uid} .ovp-stage {{position:relative;display:inline-block;max-width:100%;line-height:0;border-radius:10px;overflow:visible;background:#0f172a}}
#{uid} .ovp-stage img {{display:block;max-width:100%;height:auto;border-radius:10px}}
#{uid} .ovp-box {{position:absolute;box-sizing:border-box;cursor:pointer;outline:none;z-index:2;transition:box-shadow .12s ease}}
#{uid} .ovp-box::before {{content:"";position:absolute;inset:-6px;background:transparent}}
#{uid} .ovp-box:hover,#{uid} .ovp-box:focus {{z-index:20;box-shadow:0 0 0 2px #ffffff,0 0 12px rgba(56,189,248,.75)}}
#{uid} .ovp-tip {{display:none;position:absolute;min-width:210px;max-width:320px;padding:8px 11px;border-radius:8px;
  background:rgba(15,23,42,.95);color:#f8fafc;font-size:12.5px;line-height:1.5;white-space:normal;
  box-shadow:0 8px 24px rgba(0,0,0,.45);pointer-events:none;z-index:30}}
#{uid} .ovp-box:hover .ovp-tip,#{uid} .ovp-box:focus .ovp-tip {{display:block}}
#{uid} .ovp-tip strong {{display:block;font-size:13px;margin-bottom:2px;color:#fff}}
#{uid} .ovp-tip .ovp-meta {{color:#94a3b8;font-size:11.5px;margin-top:2px}}
#{uid} .ovp-legend {{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px;line-height:1.4}}
#{uid} .ovp-chip {{font-size:12px;padding:2px 8px;border-radius:999px;background:#0f172a;color:#f1f5f9}}
</style>
""".strip()

    overlays = []
    chips = []
    # Sort smaller boxes later in DOM / higher priority so tiny inner boxes stay easy to hover
    indexed = list(enumerate(boxes or [], 1))
    for idx, b in sorted(indexed, key=lambda item: (item[1]["bbox"][2]-item[1]["bbox"][0])*(item[1]["bbox"][3]-item[1]["bbox"][1]), reverse=True):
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
        score_str = f" ({round(float(b['score'])*100)}%)" if "score" in b and not state else ""
        size_px = f"{round(bx2 - bx1)}×{round(by2 - by1)} px"

        # Smart edge alignment so tooltips stay inside the image bounds
        v_pos = "bottom:calc(100% + 8px)" if py > 20 else "top:calc(100% + 8px)"
        h_pos = "right:0" if px > 62 else "left:0"
        detail_html = f"<div>{detail}</div>" if detail else ""
        overlays.append(
            f'<div class="ovp-box" tabindex="0" style="left:{px:.2f}%;top:{py:.2f}%;width:{pw:.2f}%;height:{ph:.2f}%;'
            f'border:2px {dashed} {color}">'
            f'<div class="ovp-tip" style="{v_pos};{h_pos};border:1.5px solid {color}">'
            f'<strong>#{idx} {label}{score_str}</strong>'
            f'{detail_html}'
            f'<div class="ovp-meta">框像素：{size_px}</div>'
            f'</div></div>'
        )

    for idx, b in indexed:
        state = str(b.get("state") or "")
        color = STATE_COLORS.get(state, "#24e3a4")
        label = html.escape(str(b.get("label") or "目标"))
        chips.append(f'<span class="ovp-chip" style="border:1.5px solid {color}">#{idx} {label}</span>')

    header = f'<div style="font-size:13px;font-weight:600;color:#334155;margin-bottom:4px">{html.escape(title)}（鼠标移至框上或点击弹出详情）</div>' if title else ""
    legend = f'<div class="ovp-legend">{"".join(chips)}</div>' if chips else '<div style="font-size:12px;color:#64748b;margin-top:4px">未检出目标</div>'
    return (
        f'{style}<div id="{uid}">{header}'
        f'<div class="ovp-stage"><img src="{data_url}" alt="detection preview">{"".join(overlays)}</div>'
        f'{legend}</div>'
    )
