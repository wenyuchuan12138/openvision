import unittest
from unittest.mock import Mock, patch
from src.camera_notebook import camera_notebook, open_camera_notebook


class NotebookCameraTests(unittest.TestCase):
    def test_legacy_command_uses_same_standalone_page(self):
        page = Mock()
        with patch('src.camera_standalone.launch_camera_page',return_value=page) as launch:
            self.assertIs(open_camera_notebook(), page)
            launch.assert_called_once_with()

    def test_panel_starts_only_on_click_and_allows_retry_on_failure(self):
        with patch('src.camera_notebook.open_camera_notebook',side_effect=[RuntimeError('offline'),Mock()]) as launch:
            panel=camera_notebook()
            launch.assert_not_called()
            button=panel.children[1]
            button.click()
            self.assertFalse(button.disabled)
            button.click()
            self.assertTrue(button.disabled)
            self.assertEqual(launch.call_count,2)
