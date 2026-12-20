# Updated: 2026-12-20
"""Tests that worker threads receive plain values and never access tk.Variable."""

import ast
import unittest
from unittest.mock import MagicMock, patch

import smile_uvi


def _create_mock_app():
    """Create a SmileUviApp-like object with mocked tkinter internals.

    Returns (app, mock_thread) where mock_thread is a MagicMock that
    replaces threading.Thread so we can inspect the call args without
    actually spawning threads.
    """
    app = MagicMock()
    app._busy = False

    # Mock the panel's tk variables to return plain values.
    app.panel.var_date.get.return_value = "2025-06-15"
    app.panel.var_samples.get.return_value = 48
    app.panel.var_prefix.get.return_value = "SMILE_UVI_QL_AURORA_"
    app.panel.var_fps.get.return_value = 5

    # Mock the app-level var_source.
    app.var_source.get.return_value = smile_uvi.SOURCE_ESA

    return app


class TestStartDownloadPassesValues(unittest.TestCase):
    """Verify start_download reads tk variables and passes them as args."""

    @patch("smile_uvi.threading.Thread")
    def test_args_are_captured_at_start(self, MockThread):
        """start_download must read vars on the main thread and pass them."""
        app = _create_mock_app()
        # Bind the real method so we can call it with the mock.
        smile_uvi.SmileUviApp.start_download(app)

        MockThread.assert_called_once()
        call_kwargs = MockThread.call_args
        target = call_kwargs.kwargs.get("target") or call_kwargs[1].get("target")
        args = call_kwargs[1].get("args") if len(call_kwargs) > 1 else call_kwargs.kwargs.get("args")

        # If args passed as positional tuple in the second element of call_args:
        if args is None:
            args = call_kwargs[1].get("args")

        self.assertIsNotNone(args, "threading.Thread must receive args=...")
        self.assertEqual(args[0], "2025-06-15")
        self.assertEqual(args[1], 48)
        self.assertEqual(args[2], "SMILE_UVI_QL_AURORA_")
        self.assertEqual(args[3], smile_uvi.SOURCE_ESA)
        self.assertEqual(target, app._worker_download)

    @patch("smile_uvi.threading.Thread")
    def test_no_busy_blocks(self, MockThread):
        """If _busy is True, start_download must not launch a thread."""
        app = _create_mock_app()
        app._busy = True
        smile_uvi.SmileUviApp.start_download(app)
        MockThread.assert_not_called()


class TestStartVideoPassesValues(unittest.TestCase):
    """Verify start_video reads tk variables and passes them as args."""

    @patch("smile_uvi.threading.Thread")
    def test_args_are_captured_at_start(self, MockThread):
        """start_video must read vars on the main thread and pass them."""
        app = _create_mock_app()
        smile_uvi.SmileUviApp.start_video(app)

        MockThread.assert_called_once()
        call_kwargs = MockThread.call_args
        args = call_kwargs[1].get("args") if len(call_kwargs) > 1 else call_kwargs.kwargs.get("args")
        if args is None:
            args = call_kwargs[1].get("args")

        self.assertIsNotNone(args, "threading.Thread must receive args=...")
        self.assertEqual(args[0], "2025-06-15")
        self.assertEqual(args[1], 48)
        self.assertEqual(args[2], 5)


class TestWorkersNoTkVariableAccess(unittest.TestCase):
    """Worker function bodies must not call .get() on tk variables."""

    def _worker_body(self, func_name):
        """Return the AST body of a method from SmileUviApp."""
        with open("smile_uvi.py", "r", encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), filename="smile_uvi.py")

        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == func_name:
                return node
        self.fail(f"Function {func_name!r} not found in smile_uvi.py")

    def test_worker_download_no_get_on_panel(self):
        """_worker_download must not call .get() on any attribute."""
        func = self._worker_body("_worker_download")
        for node in ast.walk(func):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"
            ):
                # Check if it's accessing a tk variable (panel.var_* or self.var_*)
                attr = node.func
                if isinstance(attr.value, ast.Attribute):
                    # e.g. self.panel.var_date.get()
                    if attr.value.attr.startswith("var_"):
                        self.fail(
                            f"_worker_download accesses tk variable "
                            f"'{attr.value.attr}' via .get()"
                        )
                elif isinstance(attr.value, ast.Name):
                    # e.g. self.var_source.get()
                    if attr.value.id in ("self",):
                        # Check if the attribute itself is a var_
                        if attr.attr.startswith("var_"):
                            self.fail(
                                f"_worker_download accesses tk variable "
                                f"'{attr.attr}' via .get()"
                            )

    def test_worker_video_no_get_on_panel(self):
        """_worker_video must not call .get() on any attribute."""
        func = self._worker_body("_worker_video")
        for node in ast.walk(func):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"
            ):
                attr = node.func
                if isinstance(attr.value, ast.Attribute):
                    if attr.value.attr.startswith("var_"):
                        self.fail(
                            f"_worker_video accesses tk variable "
                            f"'{attr.value.attr}' via .get()"
                        )
                elif isinstance(attr.value, ast.Name):
                    if attr.value.id == "self" and attr.attr.startswith("var_"):
                        self.fail(
                            f"_worker_video accesses tk variable "
                            f"'{attr.attr}' via .get()"
                        )

    def test_worker_download_accepts_plain_params(self):
        """_worker_download signature must be (self, day_str, samples, prefix, source)."""
        func = self._worker_body("_worker_download")
        param_names = [arg.arg for arg in func.args.args]
        self.assertEqual(
            param_names,
            ["self", "day_str", "samples", "prefix", "source"],
        )

    def test_worker_video_accepts_plain_params(self):
        """_worker_video signature must be (self, day_str, samples, fps)."""
        func = self._worker_body("_worker_video")
        param_names = [arg.arg for arg in func.args.args]
        self.assertEqual(
            param_names,
            ["self", "day_str", "samples", "fps"],
        )

    def test_render_loop_uses_source_img(self):
        """The local variable in the render loop must be 'source_img', not 'source'."""
        func = self._worker_body("_worker_download")
        # Find the render_frame call and check its first argument.
        for node in ast.walk(func):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "render_frame"
            ):
                first_arg = node.args[0]
                if isinstance(first_arg, ast.Name):
                    self.assertEqual(
                        first_arg.id, "source_img",
                        "render_frame first arg should be 'source_img' "
                        "to avoid shadowing the 'source' parameter",
                    )


class TestVersionBump(unittest.TestCase):
    """Check the current application version."""

    def test_version(self):
        self.assertEqual(smile_uvi.__version__, "1.11.7")


if __name__ == "__main__":
    unittest.main()
