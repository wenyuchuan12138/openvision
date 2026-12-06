"""One authenticated external page for all recognition features."""
import secrets


def launch_web(page=None, *, share=True, provider='gradio', ngrok_token=None):
    if provider not in ('gradio', 'ngrok'):
        raise ValueError('未知网页连接方式。')
    if provider == 'ngrok' and (not share or not ngrok_token):
        raise ValueError('ngrok 需要私密输入账号令牌。')
    if page is None:
        from app import demo
        page = demo
    password = secrets.token_urlsafe(18) if share else None
    try:
        page.launch(share=share and provider == 'gradio', inline=False, prevent_thread_lock=True,
                    auth=('openvision', password) if share else None,
                    show_error=False)
        url = page.share_url if share else page.local_url
        if provider == 'ngrok':
            from pyngrok import conf, ngrok
            config = conf.PyngrokConfig(auth_token=ngrok_token)
            try:
                tunnel = ngrok.connect(addr=page.local_url, proto='http', bind_tls=True, pyngrok_config=config)
            except Exception:
                raise RuntimeError('ngrok 连接失败，请检查账号令牌、配额和网络。') from None
            url = tunnel.public_url
            original_close = page.close
            disconnected = False
            def close(*args, **kwargs):
                nonlocal disconnected
                try:
                    if not disconnected:
                        disconnected = True
                        ngrok.disconnect(url, pyngrok_config=config)
                finally:
                    page.close = original_close
                    original_close(*args, **kwargs)
            page.close = close
            if not url.startswith('https://'):
                raise RuntimeError('分享通道未返回 HTTPS 地址，已停止启动。')
        if not url:
            raise RuntimeError(
                '网页分享通道未建立。请查看上方连接错误；证书或服务故障不能通过重新上传模型解决。'
            )
    except Exception:
        page.close()
        raise
    print('OpenVision 网页：', url)
    if password:
        print('登录用户名：openvision')
        print('本次临时密码：', password)
    return page
