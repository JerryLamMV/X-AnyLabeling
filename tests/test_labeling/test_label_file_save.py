import base64
import json
import os
import tempfile
import unittest
from unittest import mock

from anylabeling.views.labeling import label_file


class TestLabelFileSave(unittest.TestCase):
    def test_saved_file_does_not_embed_image_data(self):
        with tempfile.TemporaryDirectory() as directory:
            filename = os.path.join(directory, "annotation.json")
            label = label_file.LabelFile()
            with mock.patch.object(
                label_file.utils,
                "img_data_to_arr",
                side_effect=AssertionError("unexpected pixel conversion"),
            ):
                label.save(
                    filename=filename,
                    shapes=[],
                    image_path="image.png",
                    image_height=1,
                    image_width=1,
                )

            with open(filename, "r", encoding="utf-8") as label_stream:
                data = json.load(label_stream)
            self.assertNotIn("imageData", data)
            self.assertEqual(data["imageHeight"], 1)
            self.assertEqual(data["imageWidth"], 1)

    def test_failed_save_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            filename = os.path.join(directory, "annotation.json")
            original_data = '{"original": true}\n'
            with open(filename, "w", encoding="utf-8") as f:
                f.write(original_data)

            def fail_after_partial_write(data, f, **kwargs):
                f.write('{"partial":')
                raise OSError("simulated write failure")

            label = label_file.LabelFile()
            with mock.patch.object(
                label_file.json,
                "dump",
                side_effect=fail_after_partial_write,
            ):
                with self.assertRaises(label_file.LabelFileError):
                    label.save(
                        filename=filename,
                        shapes=[],
                        image_path="image.jpg",
                        image_height=1,
                        image_width=1,
                    )

            with open(filename, "r", encoding="utf-8") as f:
                self.assertEqual(f.read(), original_data)
            self.assertEqual(os.listdir(directory), ["annotation.json"])
            self.assertIsNone(label.filename)


    def test_smuggled_image_data_is_written_as_null(self):
        """``other_data`` must not be able to re-embed a base64 image.

        ``other_data`` is copied into the JSON verbatim, and its assert only
        guards keys the template already has. ``imageData`` is not one of
        them, so a caller could smuggle a base64 payload back in.
        """
        with tempfile.TemporaryDirectory() as directory:
            filename = os.path.join(directory, "annotation.json")
            label = label_file.LabelFile()
            label.save(
                filename=filename,
                shapes=[],
                image_path="image.png",
                image_height=1,
                image_width=1,
                other_data={"imageData": "BASE64BLOB"},
            )

            with open(filename, "r", encoding="utf-8") as label_stream:
                data = json.load(label_stream)
            self.assertIn("imageData", data)
            self.assertIsNone(data["imageData"])

    def test_target_presence_is_normalized_on_save(self):
        cases = [
            ({"target_presence": "confirmed"}, "confirmed"),
            ({"target_presence": "absent"}, "absent"),
            ({"target_presence": "unconfirmed"}, "unconfirmed"),
            ({"target_presence": None}, "unconfirmed"),
            ({"target_presence": True}, "unconfirmed"),
            ({"target_presence": "invalid"}, "unconfirmed"),
            ({}, "unconfirmed"),
        ]
        for other_data, expected in cases:
            with self.subTest(other_data=other_data):
                with tempfile.TemporaryDirectory() as directory:
                    filename = os.path.join(directory, "annotation.json")
                    label = label_file.LabelFile()
                    label.save(
                        filename=filename,
                        shapes=[],
                        image_path="image.png",
                        image_height=1,
                        image_width=1,
                        other_data=other_data,
                    )

                    with open(filename, "r", encoding="utf-8") as stream:
                        data = json.load(stream)
                    self.assertEqual(data["target_presence"], expected)

    def test_target_presence_does_not_disturb_checked_or_shapes(self):
        with tempfile.TemporaryDirectory() as directory:
            filename = os.path.join(directory, "annotation.json")
            label = label_file.LabelFile()
            label.save(
                filename=filename,
                shapes=[],
                image_path="image.png",
                image_height=1,
                image_width=1,
                other_data={
                    "target_presence": "confirmed",
                    "checked": "failed",
                },
            )

            with open(filename, "r", encoding="utf-8") as stream:
                data = json.load(stream)
            self.assertEqual(data["target_presence"], "confirmed")
            self.assertEqual(data["checked"], "failed")
            self.assertEqual(data["shapes"], [])

    def test_legacy_embedded_image_is_rewritten_as_null(self):
        """Re-saving a legacy file drops the base64 payload, keeping null."""
        with tempfile.TemporaryDirectory() as directory:
            filename = os.path.join(directory, "annotation.json")
            png = base64.b64decode(
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlE"
                "QVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
            )
            image_path = os.path.join(directory, "image.png")
            with open(image_path, "wb") as image_file:
                image_file.write(png)
            legacy = {
                "version": "4.0.0",
                "flags": {},
                "shapes": [],
                "imagePath": "image.png",
                "imageData": base64.b64encode(png).decode(),
                "imageHeight": 1,
                "imageWidth": 1,
            }
            with open(filename, "w", encoding="utf-8") as label_stream:
                json.dump(legacy, label_stream)

            label = label_file.LabelFile(filename)
            label.save(
                filename=filename,
                shapes=[],
                image_path="image.png",
                image_height=1,
                image_width=1,
                other_data=label.other_data,
                flags={},
            )

            with open(filename, "r", encoding="utf-8") as label_stream:
                data = json.load(label_stream)
            self.assertIsNone(data.get("imageData"))
            self.assertEqual(data["shapes"], [])


if __name__ == "__main__":
    unittest.main()
