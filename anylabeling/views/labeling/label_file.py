import base64
import json
import os
import os.path as osp
import tempfile

from PIL import ImageFile
from PyQt6.QtCore import QCoreApplication

ImageFile.LOAD_TRUNCATED_IMAGES = True

from . import utils
from .label_converter import LabelConverter
from .logger import logger
from .schema import (
    IMAGE_TAGS_FIELD,
    TARGET_PRESENCE_FIELD,
    XLABEL_BASIC_FIELDS,
    create_xlabel_template,
    normalize_image_data,
    normalize_target_presence,
)
from .shape import Shape


class LabelFileError(Exception):
    pass


class LabelFile:
    suffix = ".json"

    def __init__(self, filename=None, image_dir=None, image_path=None):
        self.shapes = []
        self.image_path = None
        self.image_data = None
        self.image_dir = image_dir
        self._image_path_override = image_path
        self.resolved_image_path = None
        if filename is not None:
            self.load(filename)
        self.filename = filename

    @staticmethod
    def is_label_file(filename):
        return osp.splitext(filename)[1].lower() == LabelFile.suffix

    @staticmethod
    def load_image_file(filename, default=None):
        try:
            with open(filename, "rb") as f:
                return f.read()
        except Exception:
            logger.error(f"Failed opening image file: {filename}")
            return default

    def load(self, filename):
        try:
            with utils.io_open(filename, "r") as f:
                data = json.load(f)

            if data.get("version") is None:
                logger.warning(
                    f"Loading JSON file ({filename}) of unknown version"
                )

            if data["shapes"]:
                for i in range(len(data["shapes"])):
                    shape_points = data["shapes"][i]["points"]
                    if (
                        data["shapes"][i]["shape_type"] == "rectangle"
                        and len(shape_points) == 2
                    ):
                        logger.warning(
                            "UserWarning: Diagonal vertex mode is deprecated in X-AnyLabeling release v2.2.0 or later.\n"
                            "Please update your code to accommodate the new four-point mode."
                        )
                        data["shapes"][i]["points"] = (
                            utils.rectangle_from_diagonal(shape_points)
                        )

            image_path = self._image_path_override
            if image_path is None:
                if self.image_dir:
                    image_path = osp.join(
                        self.image_dir, osp.basename(data["imagePath"])
                    )
                else:
                    image_path = osp.join(
                        osp.dirname(filename), data["imagePath"]
                    )
                    if not osp.isfile(image_path):
                        local_image_path = osp.join(
                            osp.dirname(filename),
                            osp.basename(data["imagePath"]),
                        )
                        if osp.isfile(local_image_path):
                            image_path = local_image_path
            # Older label files may still embed base64 image data; keep
            # readable for backwards compatibility.
            embedded_image_data = data.get("imageData")
            if embedded_image_data is not None:
                image_data = base64.b64decode(embedded_image_data)
            else:
                # relative path from label file to relative path from cwd
                image_data = self.load_image_file(image_path)
                if image_data is None:
                    raise LabelFileError(
                        QCoreApplication.translate(
                            "LabelFile", "Failed opening image file: %s"
                        )
                        % image_path
                    )

            flags = data.get("flags", {})

            utils.get_pil_img_dim(image_data)

            shapes = [Shape().load_from_dict(s) for s in data["shapes"]]

        except Exception as e:  # noqa
            raise LabelFileError(e) from e

        other_data = {}
        for key, value in data.items():
            if key not in XLABEL_BASIC_FIELDS:
                other_data[key] = value

        if IMAGE_TAGS_FIELD in data:
            other_data[IMAGE_TAGS_FIELD] = utils.normalize_image_tags(
                data[IMAGE_TAGS_FIELD], filename
            )

        # Add new fields if not available
        other_data["description"] = other_data.get("description", "")
        checked = data.get("checked", False)
        other_data["checked"] = (
            "failed" if checked == "failed" else checked is True
        )
        # A human decision, so an absent or malformed value must not read as
        # a confirmation.
        other_data[TARGET_PRESENCE_FIELD] = normalize_target_presence(
            data.get(TARGET_PRESENCE_FIELD)
        )

        # Only replace data after everything is loaded.
        self.flags = flags
        self.shapes = shapes
        self.image_path = data["imagePath"]
        self.resolved_image_path = image_path
        self.image_data = image_data
        self.filename = filename
        self.other_data = other_data

    def save(
        self,
        filename=None,
        shapes=None,
        image_path=None,
        image_height=None,
        image_width=None,
        other_data=None,
        flags=None,
    ):
        if other_data is None:
            other_data = {}
        if flags is None:
            flags = {}
        checked = other_data.get("checked", False)
        checked = "failed" if checked == "failed" else checked is True
        for i, shape in enumerate(shapes):
            if shape["shape_type"] == "rectangle":
                sorted_box = LabelConverter.calculate_bounding_box(
                    shape["points"]
                )
                xmin, ymin, xmax, ymax = sorted_box
                shape["points"] = [
                    [xmin, ymin],
                    [xmax, ymin],
                    [xmax, ymax],
                    [xmin, ymax],
                ]
                shapes[i] = shape

        data = create_xlabel_template(
            flags=flags,
            checked=checked,
            shapes=shapes,
            image_path=image_path,
            image_height=image_height,
            image_width=image_width,
            target_presence=other_data.get(TARGET_PRESENCE_FIELD),
        )

        for key, value in other_data.items():
            if key in ("checked", TARGET_PRESENCE_FIELD):
                continue
            assert key not in data
            data[key] = value
        # ``other_data`` is copied verbatim and the assert above only guards
        # keys the template already had, so a legacy base64 payload can reach
        # the output here. Embedded images are no longer supported: such a
        # key is written back as null, never as data.
        normalize_image_data(data)
        temporary_file = None
        try:
            directory = osp.dirname(osp.abspath(filename))
            fd, temporary_file = tempfile.mkstemp(
                prefix=".xal_",
                suffix=".tmp",
                dir=directory,
            )
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temporary_file, filename)
            self.filename = filename
        except Exception as e:  # noqa
            raise LabelFileError(e) from e
        finally:
            if temporary_file and osp.exists(temporary_file):
                try:
                    os.remove(temporary_file)
                except OSError:
                    pass
