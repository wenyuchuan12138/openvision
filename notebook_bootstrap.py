"""Run by absolute file path, before importing src, to detect stale notebook code."""
import hashlib
import json
import sys
from pathlib import Path


def verify_runtime(root):
    root=Path(root).resolve()
    stale=[]
    for name,module in tuple(sys.modules.items()):
        if name=='src' or name.startswith('src.'):
            path=getattr(module,'__file__',None)
            if path and not Path(path).resolve().is_relative_to(root):
                stale.append((name,path))
    print('本次代码目录:',root)
    if stale:
        print('仍在内存中的旧模块:',stale[:8])
        raise RuntimeError('检测到旧版 Python 模块缓存。请先保存项目，重启 Colab 会话，然后从第 1 步重新上传代码包并依次运行。仅重新运行界面单元格无效。')
    manifest=root/'build_manifest.json'
    if manifest.exists():
        for name,digest in json.loads(manifest.read_text(encoding='utf-8')).items():
            path=(root/name).resolve()
            if not path.is_relative_to(root) or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                raise RuntimeError('代码包校验失败: '+name)
    source=(root/'src/studio_widgets.py').read_text(encoding='utf-8-sig')
    if '本机前置摄像头' not in source or not (root/'src/camera_notebook.py').exists():
        raise RuntimeError('当前代码目录不包含摄像头升级，请上传最新代码包。')
    camera = root / 'src/camera_workbench.py'
    for name in ('camera_browser.js', 'camera_tracking.js', 'camera_detector.py'):
        if not (root / 'src' / name).is_file():
            raise RuntimeError('摄像头代码包不完整：' + name)
    print('摄像头：开放词汇联合检测与遮挡跟踪 | 构建标识：' + hashlib.sha256(camera.read_bytes()).hexdigest()[:12])
    return root


if __name__=='__main__':
    verify_runtime(Path(__file__).resolve().parent)
