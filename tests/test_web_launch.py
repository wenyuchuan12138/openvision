import contextlib
import io
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
from src.web_launch import launch_web


class WebLaunchTests(unittest.TestCase):
    def test_backup_tunnel_keeps_login_and_closes_with_page(self):
        page = Mock(local_url='http://127.0.0.1:7860')
        original_close = page.close
        ngrok = Mock()
        ngrok.connect.return_value.public_url = 'https://test.ngrok.app'
        conf = Mock()
        with patch.dict('sys.modules', {'pyngrok': SimpleNamespace(conf=conf, ngrok=ngrok)}), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            launch_web(page, provider='ngrok', ngrok_token='private-token')
            page.close()
        self.assertFalse(page.launch.call_args.kwargs['share'])
        self.assertEqual(page.launch.call_args.kwargs['auth'][0], 'openvision')
        self.assertNotIn('private-token', output.getvalue())
        ngrok.disconnect.assert_called_once()
        original_close.assert_called_once()

    def test_backup_without_token_does_not_start_server(self):
        page = Mock()
        with self.assertRaises(ValueError):
            launch_web(page, provider='ngrok')
        page.launch.assert_not_called()

    def test_failed_share_closes_server_without_printing_credentials(self):
        page = Mock(share_url=None)
        output = io.StringIO()
        with contextlib.redirect_stdout(output), self.assertRaises(RuntimeError):
            launch_web(page)
        page.close.assert_called_once()
        self.assertNotIn('密码', output.getvalue())

    def test_success_uses_auth_and_prints_real_link(self):
        page = Mock(share_url='https://example.gradio.live')
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertIs(launch_web(page), page)
        self.assertIn(page.share_url, output.getvalue())
        options = page.launch.call_args.kwargs
        self.assertFalse(options['inline'])
        self.assertEqual(options['auth'][0], 'openvision')
        self.assertGreater(len(options['auth'][1]), 20)
        page.close.assert_not_called()

    def test_launch_error_closes_server(self):
        page = Mock()
        page.launch.side_effect = OSError('network')
        with self.assertRaises(OSError):
            launch_web(page)
        page.close.assert_called_once()
