"""LocateAnything failure safety: bad responses never touch annotations."""

import unittest
from unittest.mock import Mock, patch

import requests

from anylabeling.services.auto_labeling.remote_server import RemoteServer

MODELS_INFO = {
    "locateanything": {
        "display_name": "LocateAnything",
        "batch_processing_mode": "text_prompt",
        "available_tasks": [{"id": "grounding", "name": "Grounding"}],
    }
}


def _make_server():
    on_message = Mock()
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
            on_message,
        )
    server.on_message = on_message
    server.models_info = MODELS_INFO
    server.set_model_id("locateanything")
    server.set_task("grounding")
    return server


def _shape(shape_type="rectangle", points=None):
    return {
        "label": "object",
        "shape_type": shape_type,
        "points": points
        if points is not None
        else [[1.0, 2.0], [3.0, 2.0], [3.0, 4.0], [1.0, 4.0]],
    }


class TestLocateAnythingFailureSafety(unittest.TestCase):
    def setUp(self):
        self.server = _make_server()
        self.image_path = __file__

    def _predict(self, post_patch):
        with post_patch:
            return self.server.predict_shapes(
                object(), self.image_path, text_prompt="red aircraft"
            )

    def _assert_empty_append(self, result):
        self.assertEqual(result.shapes, [])
        self.assertFalse(result.replace)

    def test_connection_error_yields_empty_append_result(self):
        with patch(
            "anylabeling.services.auto_labeling.remote_server.requests.post",
            side_effect=requests.ConnectionError("refused"),
        ):
            result = self.server.predict_shapes(
                object(), self.image_path, text_prompt="red aircraft"
            )

        self._assert_empty_append(result)
        self.assertTrue(self.server.on_message.called)

    def test_timeout_yields_empty_append_result(self):
        with patch(
            "anylabeling.services.auto_labeling.remote_server.requests.post",
            side_effect=requests.Timeout("slow"),
        ):
            result = self.server.predict_shapes(
                object(), self.image_path, text_prompt="red aircraft"
            )

        self._assert_empty_append(result)
        self.assertTrue(self.server.on_message.called)

    def test_http_error_yields_empty_append_result(self):
        response = Mock()
        response.raise_for_status.side_effect = requests.HTTPError("400")

        result = self._predict(
            patch(
                "anylabeling.services.auto_labeling.remote_server.requests.post",
                return_value=response,
            )
        )

        self._assert_empty_append(result)
        self.assertTrue(self.server.on_message.called)

    def test_non_json_body_yields_empty_append_result(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.side_effect = ValueError("not json")

        result = self._predict(
            patch(
                "anylabeling.services.auto_labeling.remote_server.requests.post",
                return_value=response,
            )
        )

        self._assert_empty_append(result)

    def test_missing_shapes_key_yields_empty_append_result(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"data": {"description": ""}}

        result = self._predict(
            patch(
                "anylabeling.services.auto_labeling.remote_server.requests.post",
                return_value=response,
            )
        )

        self._assert_empty_append(result)
        self.assertTrue(self.server.on_message.called)

    def test_shape_without_points_yields_empty_append_result(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "data": {"shapes": [{"label": "object", "shape_type": "rectangle"}]}
        }

        result = self._predict(
            patch(
                "anylabeling.services.auto_labeling.remote_server.requests.post",
                return_value=response,
            )
        )

        self._assert_empty_append(result)
        self.assertTrue(self.server.on_message.called)

    def test_non_finite_coordinate_yields_empty_append_result(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "data": {
                "shapes": [
                    _shape(
                        points=[
                            [float("nan"), 2.0],
                            [3.0, 2.0],
                            [3.0, 4.0],
                            [1.0, 4.0],
                        ]
                    )
                ]
            }
        }

        result = self._predict(
            patch(
                "anylabeling.services.auto_labeling.remote_server.requests.post",
                return_value=response,
            )
        )

        self._assert_empty_append(result)
        self.assertTrue(self.server.on_message.called)

    def test_non_rectangle_shape_yields_empty_append_result(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "data": {"shapes": [_shape(shape_type="point", points=[[5.0, 6.0]])]}
        }

        result = self._predict(
            patch(
                "anylabeling.services.auto_labeling.remote_server.requests.post",
                return_value=response,
            )
        )

        self._assert_empty_append(result)
        self.assertTrue(self.server.on_message.called)

    def test_error_message_never_contains_image_data(self):
        with patch(
            "anylabeling.services.auto_labeling.remote_server.requests.post",
            side_effect=requests.ConnectionError("refused"),
        ):
            self.server.predict_shapes(
                object(), self.image_path, text_prompt="red aircraft"
            )

        for call in self.server.on_message.call_args_list:
            self.assertNotIn("base64", str(call))

    def test_valid_response_omitting_replace_still_appends(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"data": {"shapes": [_shape()]}}

        result = self._predict(
            patch(
                "anylabeling.services.auto_labeling.remote_server.requests.post",
                return_value=response,
            )
        )

        self.assertEqual(len(result.shapes), 1)
        self.assertFalse(result.replace)


if __name__ == "__main__":
    unittest.main()


class TestLocateAnythingMalformedPoints(unittest.TestCase):
    def setUp(self):
        self.server = _make_server()
        self.image_path = __file__

    def _predict_with_points(self, points):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "data": {
                "shapes": [
                    {"label": "object", "shape_type": "rectangle", "points": points}
                ]
            }
        }
        with patch(
            "anylabeling.services.auto_labeling.remote_server.requests.post",
            return_value=response,
        ):
            return self.server.predict_shapes(
                object(), self.image_path, text_prompt="red aircraft"
            )

    def test_null_coordinate_is_rejected(self):
        result = self._predict_with_points(
            [[None, 2.0], [3.0, 2.0], [3.0, 4.0], [1.0, 4.0]]
        )
        self.assertEqual(result.shapes, [])
        self.assertFalse(result.replace)

    def test_string_coordinate_is_rejected(self):
        result = self._predict_with_points(
            [["x", 2.0], [3.0, 2.0], [3.0, 4.0], [1.0, 4.0]]
        )
        self.assertEqual(result.shapes, [])
        self.assertFalse(result.replace)

    def test_nested_dict_coordinate_is_rejected(self):
        result = self._predict_with_points(
            [[{"v": 1}, 2.0], [3.0, 2.0], [3.0, 4.0], [1.0, 4.0]]
        )
        self.assertEqual(result.shapes, [])
        self.assertFalse(result.replace)

    def test_points_not_a_list_is_rejected(self):
        result = self._predict_with_points("not-a-list")
        self.assertEqual(result.shapes, [])
        self.assertFalse(result.replace)
