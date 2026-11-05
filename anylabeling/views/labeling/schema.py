from typing import Any, Dict, List, Optional, Union

from anylabeling.app_info import __version__

XLABEL_BASIC_FIELDS = [
    "version",
    "flags",
    "checked",
    "shapes",
    "imagePath",
    "imageData",
    "imageHeight",
    "imageWidth",
]

IMAGE_TAGS_FIELD = "tags"

#: Key that used to hold a base64 copy of the source image.
IMAGE_DATA_FIELD = "imageData"


def normalize_image_data(data: Dict[str, Any]) -> Dict[str, Any]:
    """Force ``imageData`` to null if the dict carries it.

    Label files no longer embed the source image: the payload duplicated
    every picture on disk and bloated annotations. Legacy files are still
    read, so the key can reappear through ``other_data`` or a parsed
    document; whenever it does, it is written back as null rather than
    dropped or preserved.

    Mutates and returns ``data``.
    """
    if IMAGE_DATA_FIELD in data:
        data[IMAGE_DATA_FIELD] = None
    return data


def create_xlabel_template(
    version: str = __version__,
    flags: Optional[Dict[str, Any]] = None,
    checked: Union[bool, str] = False,
    shapes: Optional[List[Dict[str, Any]]] = None,
    image_path: str = "",
    image_height: int = -1,
    image_width: int = -1,
) -> Dict[str, Any]:
    return {
        "version": version,
        "flags": flags if flags is not None else {},
        "checked": checked,
        "shapes": shapes if shapes is not None else [],
        "imagePath": image_path,
        "imageHeight": image_height,
        "imageWidth": image_width,
    }
