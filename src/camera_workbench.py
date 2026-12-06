"""Colab detection with browser-local motion tracking and far-range ROI/HD modes."""
import base64
import html
import io
import json
import math
import threading
import time
from pathlib import Path
from PIL import ImageDraw
from src.camera_vocabulary import camera_plan
from src.execution_context import MODEL_LOCK

FAR_TRANSFER_LABEL = '远距离（1600）'
FOCUS_ZONES = {
    '全画面远距增强（1:1 原画全幅）': [0.0, 0.0, 1.0, 1.0],
    '标准全画面': None,
}


def _min_box_summary(boxes):
    sizes = [
        (round(b['bbox'][2] - b['bbox'][0]), round(b['bbox'][3] - b['bbox'][1]))
        for b in (boxes or [])
        if isinstance(b, dict) and isinstance(b.get('bbox'), (list, tuple)) and len(b['bbox']) == 4
    ]
    if not sizes:
        return ''
    smallest = min(sizes, key=lambda s: s[0] * s[1])
    return f' · 最小框 {smallest[0]}×{smallest[1]} px'


class CameraSession:
    def __init__(self, detector=None):
        self.detector = detector
        self.guard = threading.RLock()
        self.version = 0
        self.enabled = False
        self.query = ''
        self.mode = '通用识别'

    def __deepcopy__(self, memo):
        return CameraSession()

    def configure(self, query, enabled=True, mode='通用识别'):
        with self.guard:
            self.version += 1
            self.query = (query or '').strip()
            self.mode = mode
            self.enabled = enabled and (bool(self.query) or mode == '工地检查')

    def close(self):
        self.configure('', False)

    def process(self, image, threshold=.25, details=False, far_range=False):
        result = self._process(image, threshold, far_range=far_range)
        return result if details else result[:2]

    def _process(self, image, threshold, far_range=False):
        if image is None:
            return None, '请先开启摄像头。', []
        max_dim = (1920, 1080) if far_range else (960, 720)
        frame = image.convert('RGB').copy()
        frame.thumbnail(max_dim)
        with self.guard:
            version, query, enabled, mode = self.version, self.query, self.enabled, self.mode
        if not enabled:
            return frame, '识别已暂停；输入目标并点击开始。', []
        started = time.monotonic()
        if mode == '工地检查':
            if not MODEL_LOCK.acquire(blocking=False):
                return None, '模型忙，跳过当前帧。', None
            boxes = None
            try:
                from src.camera_construction import inspect_frame
                outcome = inspect_frame(frame, float(threshold), far_range, True)
                if isinstance(outcome, tuple) and len(outcome) >= 3:
                    frame, message, boxes = outcome[0], outcome[1], outcome[2]
                else:
                    frame, message = outcome[0], outcome[1]
                tag = '工地远距级联检查' if far_range else '工地检查'
                message = f'{tag}（处理 {time.monotonic()-started:.2f} 秒{_min_box_summary(boxes)}；未检出不代表安全）\n' + message
            except Exception as error:
                message = '工地检查未完成：' + str(error)
            finally:
                MODEL_LOCK.release()
            with self.guard:
                return (None, None, None) if version != self.version else (frame, message, boxes)
        found = []
        try:
            plan = camera_plan(query)
            if not plan.targets or plan.action != 'detect' or plan.attributes or plan.position or plan.relation or plan.relations:
                raise ValueError('摄像头模式请输入物体类别，例如杯子、手机、人；暂不支持属性和关系条件。')
            # Busy models cause a skipped frame, never a growing video backlog.
            if not MODEL_LOCK.acquire(blocking=False):
                return None, '模型忙，跳过当前帧。', []
            try:
                if self.detector is None:
                    from src.camera_detector import get_camera_detector
                    self.detector = get_camera_detector()
                if far_range and getattr(self.detector, 'supports_far_range', False):
                    found = self.detector.predict_targets(frame, plan.targets, conf=float(threshold), far_range=True)
                    engine = '开放词汇远距分块联合检测'
                else:
                    found = self.detector.predict_targets(frame, plan.targets, conf=float(threshold))
                    engine = '开放词汇联合检测'
            finally:
                MODEL_LOCK.release()
            draw = ImageDraw.Draw(frame)
            for d in found:
                draw.rectangle(d['bbox'], outline='#18b88b', width=2)
                if (d['bbox'][2] - d['bbox'][0]) >= 68 and (d['bbox'][3] - d['bbox'][1]) >= 56:
                    draw.text(d['bbox'][:2], d['label'], fill='#18b88b', stroke_width=1, stroke_fill='black')
            count_msg = f'当前帧：{len(found)} 个目标{_min_box_summary(found)}' if found else '当前帧未发现目标'
            message = f'识别目标：{query}\n{count_msg} · {engine} · 处理 {time.monotonic()-started:.2f} 秒'
        except Exception as error:
            frame = image.convert('RGB').copy()
            frame.thumbnail(max_dim)
            message = '识别未完成：' + str(error)
            found = []
        with self.guard:
            if version != self.version:
                return None, None, None  # A stopped/retargeted inference must not paint stale boxes.
        return frame, message, found


def decode_camera_frame(data, max_size=(960, 720), max_bytes=2000000):
    from PIL import Image
    if not isinstance(data, str) or not data.startswith('data:image/jpeg;base64,') or len(data) > max_bytes:
        raise ValueError('摄像头帧格式无效或过大')
    raw = base64.b64decode(data.split(',', 1)[1], validate=True)
    with Image.open(io.BytesIO(raw)) as image:
        if image.width > max_size[0] or image.height > max_size[1]:
            raise ValueError('摄像头帧尺寸过大')
        return image.convert('RGB').copy()


def _validate_roi(roi):
    if roi is None:
        return None
    if (not isinstance(roi, list) or len(roi) != 4
            or not all(type(v) in (int, float) and math.isfinite(v) for v in roi)):
        raise ValueError('关注区域坐标无效')
    x1, y1, x2, y2 = (float(v) for v in roi)
    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0) or (x2 - x1) < 0.1 or (y2 - y1) < 0.1:
        raise ValueError('关注区域范围无效')
    return [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]


def unpack_camera_payload(data, max_bytes=2100000):
    """Validate frame time and request identity before decoding its image."""
    if not isinstance(data, str) or len(data) > max_bytes:
        raise ValueError('摄像头数据过大或格式无效')
    packet = json.loads(data)
    captured = packet.get('captured_ms') if isinstance(packet, dict) else None
    if type(captured) not in (int, float) or not math.isfinite(captured) or not 0 <= captured <= 1e15:
        raise ValueError('摄像头时间戳无效')
    epoch, seq = packet.get('epoch'), packet.get('seq')
    if not isinstance(epoch, str) or not 1 <= len(epoch) <= 80 or type(seq) is not int or not 0 <= seq <= 1e15:
        raise ValueError('摄像头请求序号无效')
    if 'roi' in packet:
        packet['roi'] = _validate_roi(packet.get('roi'))
    return packet


def build_camera_workbench():
    import gradio as gr
    browser_source = '\n'.join((Path(__file__).parent / name).read_text(encoding='utf-8')
                               for name in ('camera_tracking.js', 'camera_browser.js'))
    start_js = """(state,q,mode)=>{
        const root=document.getElementById('ov-camera-v4');
        root.dataset.epoch=crypto.randomUUID();root.dataset.active='true';root._ov?.sync();
        const canvas=document.getElementById('ov-live-result');if(canvas)canvas.style.display='block';
        const still=document.getElementById('ov-still-result');if(still){still.style.display='none';still.removeAttribute('src');}
        return [state,q,mode];
    }"""
    stop_js = """(...args)=>{
        const root=document.getElementById('ov-camera-v4');
        root.dataset.active='false';root.dataset.epoch=crypto.randomUUID();root._ov?.sync();
        const still=document.getElementById('ov-still-result');if(still){still.style.display='none';still.removeAttribute('src');}
        const canvas=document.getElementById('ov-live-result');if(canvas)canvas.style.display='block';
        return args;
    }"""
    with gr.Tab('摄像头识别'):
        gr.Markdown('先开启摄像头，再开始识别。黄色虚线表示待复核；远处目标可调整下方画质或关注区。')
        state = gr.State(CameraSession, time_to_live=3600, delete_callback=lambda c: c.close())
        with gr.Row():
            mode = gr.Radio(['通用识别', '工地检查'], value='通用识别', label='识别用途', scale=1, min_width=240)
            query = gr.Textbox(label='识别目标', value='所有物体', placeholder='所有物体，或指定目标，例如人、汽车、保温杯、手机', scale=3)
        with gr.Row(elem_id='camera-actions'):
            open_button = gr.Button('开启摄像头', min_width=130)
            start = gr.Button('开始 / 更新目标', variant='primary', min_width=160)
            pause = gr.Button('暂停识别', min_width=130)
            close = gr.Button('关闭摄像头', variant='stop', min_width=130)
        with gr.Row(elem_id='camera-views'):
            gr.HTML(
                '<section id="ov-camera-v4" data-roi="0,0,1,1" style="margin:0;padding:0">'
                '<div style="box-sizing:border-box;height:48px;margin:0 0 8px 0;padding:0;display:flex;flex-direction:column;justify-content:center">'
                '<p class="camera-status" role="status" style="margin:0!important;padding:0!important;line-height:1.4;font-size:13px;color:#33465a">摄像头未开启</p>'
                '</div>'
                '<video autoplay playsinline muted style="box-sizing:border-box;display:block;width:100%;height:380px;margin:0;object-fit:contain;background:#14202c;border-radius:12px"></video>'
                '<div style="box-sizing:border-box;min-height:26px;margin:8px 0 0 0;font-size:12.5px;color:#64748b">本机实时取景</div>'
                '</section>'
            )
            gr.HTML(
                '<section style="margin:0;padding:0">'
                '<div style="box-sizing:border-box;height:48px;margin:0 0 8px 0;padding:0;display:flex;flex-direction:column;justify-content:center">'
                '<p id="ov-result-rate" style="margin:0!important;padding:0!important;line-height:1.4;font-size:13px;color:#33465a">检测更新：等待画面</p>'
                '<p id="ov-track-status" style="margin:0!important;padding:0!important;line-height:1.4;font-size:13px;color:#33465a">实时跟踪：等待摄像头</p>'
                '</div>'
                '<div id="ov-canvas-shell" style="margin:0;padding:0">'
                '<canvas id="ov-live-result" style="box-sizing:border-box;display:block;width:100%;height:380px;margin:0;object-fit:contain;background:#14202c;border-radius:12px"></canvas>'
                '</div>'
                '<img id="ov-still-result" alt="工地单帧复核" style="box-sizing:border-box;display:none;width:100%;height:380px;margin:0;object-fit:contain;background:#14202c;border-radius:12px">'
                '<div id="ov-target-chips" style="box-sizing:border-box;display:flex;flex-wrap:wrap;gap:6px;margin:8px 0 0 0;min-height:26px;font-size:12.5px;color:#64748b">鼠标移至检测框显示浮动说明，移走消失；单击画面可放大/恢复</div>'
                '</section>'
            )
        result = gr.HTML(label='当前识别画面', elem_id='ov-camera-packet')
        status = gr.Textbox(label='识别状态与检查报告', value='请先开启摄像头，再点击开始识别。', interactive=False, lines=2, max_lines=12)
        result.change(fn=None, inputs=result, outputs=[], queue=False, js="""(html) => {
            const label=document.getElementById('ov-result-rate');
            if(!label) return [];
            const root=document.getElementById('ov-camera-v4');
            const parsed=new DOMParser().parseFromString(html||'','text/html');
            const packet=parsed.querySelector('[data-ov-detection]');
            if(packet){
                const data=JSON.parse(packet.textContent);
                if(data.still){
                    if(root.dataset.active==='true' && data.epoch===root.dataset.epoch){
                        root._ov?.clear();
                        document.getElementById('ov-live-result').style.display='none';
                        const still=document.getElementById('ov-still-result');still.src=data.still;still.style.display='block';
                        label.textContent='工地单帧复核 · 采集到返回 '+Math.max(0,Date.now()-data.captured_ms)+' 毫秒';
                        document.getElementById('ov-track-status').textContent='工地复核结果；非实时视频';
                    }
                    return [];
                }
                document.getElementById('ov-still-result').style.display='none';
                document.getElementById('ov-live-result').style.display='block';
                const accepted=root?._ov?.accept(data);
                if(accepted){
                    const now=performance.now(),last=Number(label.dataset.last||0);
                    label.dataset.last=String(now);
                    label.textContent='检测更新：'+(last ? (1000/(now-last)).toFixed(1)+' 次/秒' : '首帧')+
                        ' · 检测往返 '+Math.max(0,Date.now()-data.captured_ms)+' 毫秒';
                } else if(root?.dataset.active==='true' && data.epoch===root.dataset.epoch &&
                          Date.now()-data.captured_ms>=(root._ov?.tracker.ttl||15000)) {
                    label.textContent='检测返回耗时 '+Math.max(0,Date.now()-data.captured_ms)+
                        ' 毫秒，结果已过期，未叠加旧框；正在获取新画面';
                }
                return [];
            }
            delete label.dataset.last;
            root?._ov?.clear();label.textContent='检测更新：等待画面';
            return [];
        }""")
        payload = gr.Textbox(visible=False)
        threshold = gr.Slider(.1, .9, value=.25, step=.05, label='检测阈值')
        with gr.Row():
            transfer = gr.Radio([FAR_TRANSFER_LABEL, '高清（960）', '清晰（640）', '流畅（480）'], value='高清（960）', label='传输画面大小', info='10–20 米目标优先选“远距离（1600）”；网络慢可选 640 或 480。上限取决于本机摄像头实际分辨率。')
            focus_zone = gr.Radio(list(FOCUS_ZONES), value='全画面远距增强（1:1 原画全幅）', label='远距关注区域', info='覆盖整幅摄像头画面并按原始像素（最高 1920×1080）执行全图远距分块与上下文复核。')
        timer = gr.Timer(.1, active=False)
        def configure(c, q, selected_mode='通用识别'):
            c.configure(q, mode=selected_mode)
            return None, '目标已更新，等待摄像头画面。' if c.enabled else '请输入目标。', gr.Timer(active=c.enabled)
        start.click(configure, [state, query, mode], [result, status, timer], queue=False, js=start_js)
        query.submit(configure, [state, query, mode], [result, status, timer], queue=False, js=start_js)
        def suspend(c, message):
            c.close()
            return None, message, gr.Timer(active=False)
        query.input(lambda c: suspend(c, '目标已修改，请点击开始或按回车。'), state, [result, status, timer], queue=False, js=stop_js)
        pause.click(lambda c: suspend(c, '已暂停识别和帧上传，镜头预览保留。'), state, [result, status, timer], queue=False, js=stop_js)
        mode.change(lambda c, m: (*suspend(c, '用途已切换，请点击开始。'), gr.update(visible=m == '通用识别')), [state, mode], [result, status, timer, query], queue=False, js=stop_js)
        def received(c, data, confidence, transfer_mode='高清（960）'):
            with c.guard:
                if not c.enabled:
                    return gr.skip(), gr.skip()
            if not data:
                with c.guard:
                    return (gr.skip(), '尚未收到画面，请点击“开启摄像头”并检查预览。') if c.enabled else (gr.skip(), gr.skip())
            far_range = transfer_mode == FAR_TRANSFER_LABEL
            max_frame_bytes = 4500000 if far_range else 2000000
            max_size = (1920, 1080) if far_range else (960, 720)
            try:
                packet = unpack_camera_payload(data, max_bytes=max_frame_bytes + 120000)
                if packet.get('roi'):
                    far_range = True
                    max_size = (1920, 1080)
                    max_frame_bytes = 4500000
                frame = decode_camera_frame(packet.get('image'), max_size=max_size, max_bytes=max_frame_bytes)
            except Exception as error:
                return None, '画面接收失败：' + str(error)
            pic, message, boxes = c.process(frame, confidence, details=True, far_range=far_range)
            if message is None:
                return gr.skip(), gr.skip()
            if pic is None:
                return gr.skip(), message
            response = dict(epoch=packet['epoch'], seq=packet['seq'], captured_ms=packet['captured_ms'],
                            width=frame.width, height=frame.height, boxes=boxes)
            if packet.get('roi'):
                response['roi'] = packet['roi']
            if boxes is None:
                buffer = io.BytesIO()
                pic.save(buffer, format='JPEG', quality=82)
                response['still'] = 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')
            return '<div data-ov-detection hidden>' + html.escape(json.dumps(response, ensure_ascii=False)) + '</div>', message
        # Single-flight in the browser; direct requests avoid a queue/SSE round trip
        # for each frame. MODEL_LOCK still protects the shared models server-side.
        timer.tick(received, [state, payload, threshold, transfer], [result, status], queue=False,
                   trigger_mode='once', show_progress='hidden',
                   js="""(state, unused, confidence, transfer) => {
                       const root=document.getElementById('ov-camera-v4');
                       const maxWidth=transfer==='流畅（480）' ? 480 : transfer==='清晰（640）' ? 640 : transfer==='远距离（1600）' ? 1600 : 960;
                       return [state,root?._ov?.capture(maxWidth)||'',confidence,transfer];
                   }""")
        open_button.click(fn=None, inputs=[], outputs=[], queue=False, js="async () => {\n" + browser_source + "\n" + """
            const root=document.getElementById('ov-camera-v4');
            const video=root.querySelector('video'), status=root.querySelector('.camera-status');
            const runtime=installOpenVisionCamera(root);
            if(root.dataset.opening==='true' || video.srcObject) return [];
            root.dataset.opening='true';
            const token=String(Number(root.dataset.token||0)+1);root.dataset.token=token;
            status.textContent='正在连接摄像头（优先请求 1080p）…';
            try {
                let stream;
                try {
                    stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:'user',width:{ideal:1920},height:{ideal:1080}},audio:false});
                } catch(_) {
                    stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:'user',width:{ideal:1280},height:{ideal:720}},audio:false});
                }
                if(!root.isConnected || root.dataset.token!==token){stream.getTracks().forEach(t=>t.stop());return [];}
                video.srcObject=stream;video.muted=true;await video.play();
                runtime.sync();runtime.run();
                const spec=(video.videoWidth&&video.videoHeight)?('（实际镜头分辨率 '+video.videoWidth+'×'+video.videoHeight+'）'):'';
                status.textContent='摄像头已开启'+spec+'；点击开始识别';
            } catch(error) {
                if(root.dataset.token!==token)return [];
                if(video.srcObject)video.srcObject.getTracks().forEach(t=>t.stop());
                video.srcObject=null;status.textContent='摄像头连接失败：'+error.name+' / '+error.message;
            } finally {if(root.dataset.token===token)root.dataset.opening='false';}
            return [];
        }""")
        close.click(lambda c: suspend(c, '摄像头已关闭；可点击“开启摄像头”重新连接。'),
                    state, [result, status, timer], queue=False, js="""(state) => {
                        const root=document.getElementById('ov-camera-v4');
                        root.dataset.token=String(Number(root.dataset.token||0)+1);
                        root.dataset.opening='false';
                        root.dataset.active='false';root.dataset.epoch=crypto.randomUUID();root._ov?.shutdown();
                        const still=document.getElementById('ov-still-result');if(still){still.style.display='none';still.removeAttribute('src');}
                        const video=root.querySelector('video');
                        if(video.srcObject)video.srcObject.getTracks().forEach(t=>t.stop());
                        video.pause();video.srcObject=null;
                        root.querySelector('.camera-status').textContent='摄像头已关闭';
                        return [state];
                    }""")
        focus_zone.change(fn=None, inputs=focus_zone, outputs=[], queue=False, js="""(zone) => {
            const root=document.getElementById('ov-camera-v4');
            if(!root) return [];
            root.dataset.roi=zone==='全画面远距增强（1:1 原画全幅）' ? '0,0,1,1' : '';
            root._ov?.clear();
            return [];
        }""")
        gr.Markdown('右侧为实时画面与运动跟踪框，检测更新率与画面帧率分别显示。受广角镜头物理像素限制，超远小目标将提示“像素过小·待复核”，不会误报未戴或假判合规。')
    return {'configure': configure, 'received': received, 'suspend': suspend}
