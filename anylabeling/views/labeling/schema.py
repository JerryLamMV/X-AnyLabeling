from typing import Any, Dict, List, Optional, Union

from anylabeling.app_info import __version__

#: Top-level key recording the manually confirmed target state of an image.
TARGET_PRESENCE_FIELD = "target_presence"

#: Nobody has told us yet whether this image holds a target. Files that
#: predate the field, or carry a value we do not recognise, read as this.
TARGET_PRESENCE_UNCONFIRMED = "unconfirmed"

#: A human confirmed the image has at least one target, regardless of
#: whether any shape was drawn for it.
TARGET_PRESENCE_CONFIRMED = "confirmed"

#: A human confirmed the image has no target, or that its targets cannot
#: be annotated because of occlusion. Shapes may still be added later.
TARGET_PRESENCE_ABSENT = "absent"

TARGET_PRESENCE_VALUES = (
    TARGET_PRESENCE_UNCONFIRMED,
    TARGET_PRESENCE_CONFIRMED,
    TARGET_PRESENCE_ABSENT,
)

XLABEL_BASIC_FIELDS = [
    "version",
    "flags",
    "checked",
    TARGET_PRESENCE_FIELD,
    "shapes",
    "imagePath",
    "imageData",
    "imageHeight",
    "imageWidth",
]

IMAGE_TAGS_FIELD = "tags"

#: Key that used to hold a base64 copy of the source image.
IMAGE_DATA_FIELD = "imageData"


def normalize_target_presence(value: Any) -> str:
    """Return one of :data:`TARGET_PRESENCE_VALUES` for ``value``.

    Anything else — a missing key, ``None``, a bool, an unknown string —
    reads as unconfirmed: the state is a human decision, so a file cannot
    claim confirmation by accident.
    """
    if value in TARGET_PRESENCE_VALUES:
        return value
    return TARGET_PRESENCE_UNCONFIRMED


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
    target_presence: str = TARGET_PRESENCE_UNCONFIRMED,
) -> Dict[str, Any]:
    # ``target_presence`` is the last parameter so existing callers keep
    # their positional arguments, but it is emitted next to ``checked``:
    # the two human-decided facts stay together at the top of the file.
    return {
        "version": version,
        "flags": flags if flags is not None else {},
        "checked": checked,
        TARGET_PRESENCE_FIELD: normalize_target_presence(target_presence),
        "shapes": shapes if shapes is not None else [],
        "imagePath": image_path,
        "imageHeight": image_height,
        "imageWidth": image_width,
    }
