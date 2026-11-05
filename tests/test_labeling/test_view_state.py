import copy
import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt6 import QtCore, QtGui, QtWidgets

from anylabeling import config as app_config
from anylabeling.resources import resources  # noqa: F401
from anylabeling.views.labeling.settings.schema import load_template_config
from anylabeling.views.mainwindow import MainWindow


def generate_images(directory, counts, size):
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for count in counts:
        image_path = directory / f"polygons_{count:03d}_0.png"
        image = QtGui.QImage(size, size, QtGui.QImage.Format.Format_RGB32)
        image.fill(QtCore.Qt.GlobalColor.white)
        assert image.save(str(image_path))
        annotation = {
            "version": "4.2.1",
            "flags": {},
            "shapes": [
                {
                    "label": f"object_{index}",
                    "points": [[1, 1], [size - 2, 1], [1, size - 2]],
                    "group_id": index % 2,
                    "shape_type": "polygon",
                    "flags": {},
                }
                for index in range(count)
            ],
            "imagePath": image_path.name,
            "imageData": None,
            "imageHeight": size,
            "imageWidth": size,
        }
        image_path.with_suffix(".json").write_text(
            json.dumps(annotation), encoding="utf-8"
        )
        paths[count] = [str(image_path)]
    return paths


@pytest.fixture
def window(tmp_path, monkeypatch):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setattr(app_config, "_work_directory", str(tmp_path))
    config_file = tmp_path / "config.yaml"
    config_file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(app_config, "current_config_file", str(config_file))
    settings_class = QtCore.QSettings
    monkeypatch.setattr(
        QtCore,
        "QSettings",
        lambda *args: settings_class(
            str(tmp_path / "settings.ini"), settings_class.Format.IniFormat
        ),
    )
    window = MainWindow(app, config=copy.deepcopy(load_template_config()))
    window.resize(1600, 1000)
    window.show()
    app.processEvents()
    yield window
    window.labeling_widget.view.dirty = False
    window.close()
    app.removeEventFilter(window.labeling_widget.view)
    window.deleteLater()
    app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_fixture_boots_with_blank_canvas(window):
    view = window.labeling_widget.view
    assert view.filename is None
    assert view.file_list_widget.count() == 0
