"""LocateAnything protocol tests: prompt labels and append-only results."""

import json
import unittest
from unittest.mock import Mock, patch

from anylabeling.services.auto_labeling.remote_server import RemoteServer

MODELS_INFO = {
    "locateanything": {
        "display_name": "LocateAnything",
        "batch_processing_mode": "text_prompt",
        "available_tasks": [
            {
                "id": "grounding",
                "name": "Grounding",
                "active_widgets": {"edit_text": {}, "button_send": {}},
            }
        ],
    }
}


def _make_server():
    with patch(
        "anylabeling.services.auto_labeling.model.get_config",
        return_value={"remote_server_settings": {}},
    ):
        server = RemoteServer(
            {
                "type": "remote_server",
                "display_name": "Remote Server",
                "timeout": 30,
            },
            Mock(),
        )
    server.models_info = json.loads(json.dumps(MODELS_INFO))
    server.set_model_id("locateanything")
    server.set_task("grounding")
    return server


def _shape(label, points):
    return {
        "label": label,
        "shape_type": "rectangle",
        "points": points,
        "score": None,
        "description": None,
        "difficult": False,
        "direction": 0,
        "attributes": {},
        "flags": None,
        "group_id": None,
        "kie_linking": [],
    }


class TestLocateAnythingGrounding(unittest.TestCase):
    def setUp(self):
        self.server = _make_server()
        # An image path that exists keeps encoding off the Qt image path,
        # avoiding the Windows temp-file reopen issue in the older tests.
        self.image_path = __file__

    def _post(self, data):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"data": data}
        return patch(
            "anylabeling.services.auto_labeling.remote_server.requests.post",
            return_value=response,
        )

    def test_prompt_is_forwarded_and_shapes_use_the_prompt_as_label(self):
        data = {
            "shapes": [
                _shape("object", [[1.0, 2.0], [30.0, 2.0], [30.0, 40.0], [1.0, 40.0]]),
                _shape("<ref>person</ref>", [[5.0, 6.0], [7.0, 6.0], [7.0, 8.0], [5.0, 8.0]]),
            ],
            "replace": True,
            "description": "",
        }
        with self._post(data) as post:
            result = self.server.predict_shapes(
                object(), self.image_path, text_prompt="red aircraft"
            )

        params = post.call_args.kwargs["json"]["params"]
        self.assertEqual(params["text_prompt"], "red aircraft")
        self.assertEqual(params["current_task"], "grounding")
        self.assertEqual(
            [shape.label for shape in result.shapes], ["red aircraft", "red aircraft"]
        )
        self.assertTrue(
            all(shape.shape_type == "rectangle" for shape in result.shapes)
        )
        # A server that still says replace=True must not replace anything.
        self.assertFalse(result.replace)

    def test_batch_processing_is_not_exposed(self):
        self.assertIsNone(self.server.get_batch_processing_mode())

    def test_other_remote_models_keep_their_batch_mode(self):
        self.server.models_info["yolo"] = {"batch_processing_mode": "text_prompt"}
        self.server.set_model_id("yolo")
        self.server.set_task(None)

        self.assertEqual(self.server.get_batch_processing_mode(), "text_prompt")

    def test_other_remote_models_keep_replace_semantics(self):
        self.server.models_info["yolo"] = {}
        self.server.set_model_id("yolo")
        data = {"shapes": [], "replace": True}
        with self._post(data):
            result = self.server.predict_shapes(
                object(), self.image_path, text_prompt="person"
            )

        self.assertTrue(result.replace)


if __name__ == "__main__":
    unittest.main()


class TestLocateAnythingCompletionStatus(unittest.TestCase):
    def setUp(self):
        self.server = _make_server()
        self.image_path = __file__

    def _run(self, shapes):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"data": {"shapes": shapes}}
        with patch(
            "anylabeling.services.auto_labeling.remote_server.requests.post",
            return_value=response,
        ):
            return self.server.predict_shapes(
                object(), self.image_path, text_prompt="red aircraft"
            )

    def test_added_count_is_reported(self):
        result = self._run(
            [
                _shape("object", [[1.0, 2.0], [30.0, 2.0], [30.0, 40.0], [1.0, 40.0]]),
                _shape("object", [[5.0, 6.0], [7.0, 6.0], [7.0, 8.0], [5.0, 8.0]]),
            ]
        )

        self.assertEqual(len(result.shapes), 2)
        self.assertEqual(result.description, "")

    def test_empty_result_is_not_an_error(self):
        result = self._run([])

        self.assertEqual(result.shapes, [])
        self.assertFalse(result.replace)
        self.server.on_message.assert_not_called()
