"""Review findings: failure diagnosis, append invariant, prompt guard."""

import unittest
from unittest.mock import Mock, patch

import requests

from anylabeling.services.auto_labeling.remote_server import RemoteServer

MODELS_INFO = {
    "locateanything": {
        "display_name": "LocateAnything",
        "available_tasks": [{"id": "grounding", "name": "Grounding"}],
    }
}


def _make_server(model_id="locateanything"):
    on_message = Mock()
    with patch(
        "anylabeling.services.auto_labeling.model.get_config",
        return_value={"remote_server_settings": {}},
    ):
        server = RemoteServer(
            {"type": "remote_server", "display_name": "Remote", "timeout": 30},
            on_message,
        )
    server.on_message = on_message
    server.models_info = MODELS_INFO
    if model_id == "locateanything":
        server.set_model_id("locateanything")
        server.set_task("grounding")
    return server


class TestFailureIsDistinguishableFromNoMatch(unittest.TestCase):
    """A failed request must not look like an empty, successful one."""

    def setUp(self):
        self.server = _make_server()

    def _run(self, post_patch):
        with post_patch:
            return self.server.predict_shapes(
                object(), __file__, text_prompt="red aircraft"
            )

    def test_connection_error_marks_the_result_as_failed(self):
        result = self._run(
            patch(
                "anylabeling.services.auto_labeling.remote_server.requests.post",
                side_effect=requests.ConnectionError("refused"),
            )
        )

        self.assertTrue(getattr(result, "failed", False))

    def test_http_error_marks_the_result_as_failed(self):
        response = Mock()
        response.raise_for_status.side_effect = requests.HTTPError("500")
        result = self._run(
            patch(
                "anylabeling.services.auto_labeling.remote_server.requests.post",
                return_value=response,
            )
        )

        self.assertTrue(getattr(result, "failed", False))

    def test_invalid_shape_marks_the_result_as_failed(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "data": {"shapes": [{"label": "object", "shape_type": "rectangle"}]}
        }
        result = self._run(
            patch(
                "anylabeling.services.auto_labeling.remote_server.requests.post",
                return_value=response,
            )
        )

        self.assertTrue(getattr(result, "failed", False))

    def test_genuine_empty_result_is_not_marked_failed(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"data": {"shapes": []}}
        result = self._run(
            patch(
                "anylabeling.services.auto_labeling.remote_server.requests.post",
                return_value=response,
            )
        )

        self.assertFalse(getattr(result, "failed", False))


class TestAppendInvariantOnEarlyReturns(unittest.TestCase):
    """Every early return must append when LocateAnything is selected."""

    def test_image_none_appends(self):
        server = _make_server()
        server.replace = True  # the toggle was never locked by the UI

        result = server.predict_shapes(None, None, text_prompt="x")

        self.assertFalse(result.replace)

    def test_no_model_selected_appends(self):
        server = _make_server()
        server.replace = True
        server.current_model_id = None

        result = server.predict_shapes(object(), __file__, text_prompt="x")

        self.assertFalse(result.replace)

    def test_unreadable_image_appends(self):
        server = _make_server()
        server.replace = True

        result = server.predict_shapes(
            object(), "/nonexistent/does-not-exist.png", text_prompt="x"
        )

        self.assertFalse(result.replace)


class TestEmptyPromptGuard(unittest.TestCase):
    """A prompt-less LocateAnything request must not reach the network."""

    def test_blank_prompt_does_not_post(self):
        server = _make_server()

        with patch(
            "anylabeling.services.auto_labeling.remote_server.requests.post"
        ) as post:
            result = server.predict_shapes(object(), __file__, text_prompt="   ")

        self.assertFalse(post.called)
        self.assertEqual(result.shapes, [])
        self.assertFalse(result.replace)

    def test_missing_prompt_does_not_post(self):
        server = _make_server()

        with patch(
            "anylabeling.services.auto_labeling.remote_server.requests.post"
        ) as post:
            result = server.predict_shapes(object(), __file__)

        self.assertFalse(post.called)
        self.assertEqual(result.shapes, [])

    def test_other_models_still_post_without_prompt(self):
        server = _make_server(model_id="yolo11n")
        server.current_model_id = "yolo11n"
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"data": {"shapes": []}}

        with patch(
            "anylabeling.services.auto_labeling.remote_server.requests.post",
            return_value=response,
        ) as post:
            server.predict_shapes(object(), __file__)

        self.assertTrue(post.called)


class TestShapeLabelHandling(unittest.TestCase):
    def test_locateanything_accepts_rectangles_without_a_label_field(self):
        server = _make_server()
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "data": {
                "shapes": [
                    {
                        "shape_type": "rectangle",
                        "points": [
                            [1.0, 2.0],
                            [3.0, 2.0],
                            [3.0, 4.0],
                            [1.0, 4.0],
                        ],
                    }
                ]
            }
        }

        with patch(
            "anylabeling.services.auto_labeling.remote_server.requests.post",
            return_value=response,
        ):
            result = server.predict_shapes(
                object(), __file__, text_prompt="red aircraft"
            )

        self.assertEqual(len(result.shapes), 1)
        self.assertEqual(result.shapes[0].label, "red aircraft")


if __name__ == "__main__":
    unittest.main()
