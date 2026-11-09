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

# Captured before any test monkeypatches ``QtCore.QSettings``.
RealQSettings = QtCore.QSettings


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


@pytest.fixture
def make_window(tmp_path, monkeypatch):
    """Factory: seed settings.ini, then build a MainWindow.

    ``seed`` maps QSettings keys to values written before construction;
    ``filename`` is forwarded to MainWindow as the CLI override.
    """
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
    built_windows = []

    def factory(seed=None, filename=None):
        if seed:
            settings = settings_class(
                str(tmp_path / "settings.ini"),
                settings_class.Format.IniFormat,
            )
            for key, value in seed.items():
                settings.setValue(key, value)
            settings.sync()
        built = MainWindow(
            app,
            config=copy.deepcopy(load_template_config()),
            filename=filename,
        )
        built.resize(1600, 1000)
        built.show()
        app.processEvents()
        built_windows.append(built)
        return built

    yield factory
    for built in built_windows:
        built.labeling_widget.view.dirty = False
        built.close()
        app.removeEventFilter(built.labeling_widget.view)
        built.deleteLater()
    app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_fixture_boots_with_blank_canvas(window):
    view = window.labeling_widget.view
    assert view.filename is None
    assert view.file_list_widget.count() == 0


def test_filter_survives_image_switch(window, tmp_path):
    widget = window.labeling_widget.view
    paths = generate_images(tmp_path / "images", [2, 1], 32)
    widget.import_image_folder(str(tmp_path / "images"), load=False)
    widget.load_file(paths[2][0])
    widget.set_label_filter_value("object_1")
    assert widget.label_filter_combobox.text_box.currentText() == "object_1"

    widget.load_file(paths[1][0])
    assert widget.label_filter_combobox.text_box.currentText() == "object_1"


def test_filter_hides_other_labels_after_switch(window, tmp_path):
    widget = window.labeling_widget.view
    paths = generate_images(tmp_path / "images", [2, 1], 32)
    widget.import_image_folder(str(tmp_path / "images"), load=False)
    widget.load_file(paths[2][0])
    widget.set_label_filter_value("object_1")
    assert [s.label for s in widget.canvas.shapes if s.visible] == [
        "object_1"
    ]

    widget.load_file(paths[1][0])
    assert [s.label for s in widget.canvas.shapes if s.visible] == []


def test_filter_reset_by_user_not_overridden(window, tmp_path):
    widget = window.labeling_widget.view
    paths = generate_images(tmp_path / "images", [2, 1], 32)
    widget.import_image_folder(str(tmp_path / "images"), load=False)
    widget.load_file(paths[2][0])
    widget.set_label_filter_value("object_1")
    widget.set_label_filter_value("")

    widget.load_file(paths[1][0])
    assert widget.label_filter_combobox.text_box.currentText() == ""
    assert all(s.visible for s in widget.canvas.shapes)


def test_filter_written_on_close(window, tmp_path):
    widget = window.labeling_widget.view
    paths = generate_images(tmp_path / "images", [2], 32)
    widget.import_image_folder(str(tmp_path / "images"), load=False)
    widget.load_file(paths[2][0])
    widget.set_label_filter_value("object_1")
    widget.dirty = False
    window.close()

    settings = RealQSettings(
        str(tmp_path / "settings.ini"), RealQSettings.Format.IniFormat
    )
    assert settings.value("label_filter", "") == "object_1"


def test_filter_not_written_when_empty(window, tmp_path):
    widget = window.labeling_widget.view
    paths = generate_images(tmp_path / "images", [2], 32)
    widget.import_image_folder(str(tmp_path / "images"), load=False)
    widget.load_file(paths[2][0])
    widget.set_label_filter_value("object_1")
    widget.set_label_filter_value("")
    widget.dirty = False
    window.close()

    settings = RealQSettings(
        str(tmp_path / "settings.ini"), RealQSettings.Format.IniFormat
    )
    assert settings.value("label_filter", "") == ""


def test_restored_filter_applied_after_restart(make_window, tmp_path):
    paths = generate_images(tmp_path / "images", [2], 32)
    built = make_window(seed={"label_filter": "object_1"})
    widget = built.labeling_widget.view
    widget.import_image_folder(str(tmp_path / "images"), load=False)
    widget.load_file(paths[2][0])

    assert widget.label_filter_combobox.text_box.currentText() == "object_1"
    assert [s.label for s in widget.canvas.shapes if s.visible] == [
        "object_1"
    ]


def test_restored_filter_kept_when_missing_from_all_images(
    make_window, tmp_path
):
    paths = generate_images(tmp_path / "images", [2, 1], 32)
    built = make_window(seed={"label_filter": "ghost"})
    widget = built.labeling_widget.view
    widget.import_image_folder(str(tmp_path / "images"), load=False)

    widget.load_file(paths[2][0])
    assert widget.label_filter_combobox.text_box.currentText() == "ghost"

    widget.load_file(paths[1][0])
    assert widget.label_filter_combobox.text_box.currentText() == "ghost"
    assert [s.label for s in widget.canvas.shapes if s.visible] == []


def test_restored_filter_ignores_non_string(make_window, tmp_path):
    paths = generate_images(tmp_path / "images", [1], 32)
    built = make_window(seed={"label_filter": 3.5})
    widget = built.labeling_widget.view
    widget.import_image_folder(str(tmp_path / "images"), load=False)
    widget.load_file(paths[1][0])

    assert widget.label_filter_combobox.text_box.currentText() in ("3.5", "")


def test_startup_restores_dir_and_file(make_window, tmp_path):
    paths = generate_images(tmp_path / "images", [1, 2], 32)
    built = make_window(
        seed={
            "last_open_dir": str(tmp_path / "images"),
            "filename": paths[2][0],
        }
    )
    widget = built.labeling_widget.view
    # The deferred load runs on the event loop.
    QtWidgets.QApplication.instance().processEvents()
    QtWidgets.QApplication.instance().processEvents()

    assert widget.file_list_widget.count() == 2
    assert widget.filename == paths[2][0]
    assert len(widget.canvas.shapes) == 2


def test_startup_restores_first_image_when_no_filename(make_window, tmp_path):
    generate_images(tmp_path / "images", [1, 2], 32)
    built = make_window(seed={"last_open_dir": str(tmp_path / "images")})
    widget = built.labeling_widget.view

    assert widget.file_list_widget.count() == 2
    assert widget.filename == str(tmp_path / "images" / "polygons_001_0.png")


def test_saved_filename_not_in_dir_falls_to_first(make_window, tmp_path):
    generate_images(tmp_path / "images", [1, 2], 32)
    built = make_window(
        seed={
            "last_open_dir": str(tmp_path / "images"),
            "filename": str(tmp_path / "gone.png"),
        }
    )
    widget = built.labeling_widget.view

    assert widget.file_list_widget.count() == 2
    assert widget.filename != str(tmp_path / "gone.png")
    assert widget.filename == str(tmp_path / "images" / "polygons_001_0.png")


def test_missing_last_dir_starts_blank(make_window, tmp_path):
    built = make_window(
        seed={
            "last_open_dir": str(tmp_path / "nope"),
            "filename": "",
        }
    )
    widget = built.labeling_widget.view

    assert widget.file_list_widget.count() == 0
    assert widget.filename is None


def test_cli_filename_takes_priority(make_window, tmp_path):
    paths = generate_images(tmp_path / "images", [3], 32)
    generate_images(tmp_path / "other", [1], 32)
    built = make_window(
        seed={
            "last_open_dir": str(tmp_path / "other"),
            "filename": str(tmp_path / "other" / "polygons_001_0.png"),
        },
        filename=paths[3][0],
    )
    widget = built.labeling_widget.view

    assert widget.filename == paths[3][0]
    assert widget.file_list_widget.count() == 0


def test_ai_panel_shown_by_default(window):
    widget = window.labeling_widget.view
    assert widget.auto_labeling_widget.isVisible() is True
    # Nothing is open yet, so there is nothing to run; Auto Run stays off
    # until an image loads (batch.py indexes fn_to_index[self.filename]).
    assert widget.actions.run_all_images.isEnabled() is False


def test_run_all_enabled_once_an_image_is_open(window, tmp_path):
    widget = window.labeling_widget.view
    paths = generate_images(tmp_path / "images", [2], 32)
    widget.import_image_folder(str(tmp_path / "images"), load=False)
    widget.load_file(paths[2][0])
    # A fresh image is unconfirmed, so Auto Run stays off until the
    # operator answers "has a target".
    assert widget.actions.run_all_images.isEnabled() is False
    widget.set_target_presence("confirmed")

    assert widget.auto_labeling_widget.isVisible() is True
    assert widget.actions.run_all_images.isEnabled() is True


def test_ai_panel_toggle_keeps_run_all_in_sync(window, tmp_path):
    widget = window.labeling_widget.view
    paths = generate_images(tmp_path / "images", [2], 32)
    widget.import_image_folder(str(tmp_path / "images"), load=False)
    widget.load_file(paths[2][0])
    widget.set_target_presence("confirmed")
    widget.toggle_auto_labeling_widget()
    assert widget.auto_labeling_widget.isVisible() is False
    assert widget.actions.run_all_images.isEnabled() is False

    widget.toggle_auto_labeling_widget()
    assert widget.auto_labeling_widget.isVisible() is True
    assert widget.actions.run_all_images.isEnabled() is True


def test_clearing_filter_erases_saved_value(make_window, tmp_path):
    """A filter the user cleared must not come back on the next launch."""
    paths = generate_images(tmp_path / "images", [2], 32)
    settings = RealQSettings(
        str(tmp_path / "settings.ini"), RealQSettings.Format.IniFormat
    )
    settings.setValue("label_filter", "object_1")
    settings.sync()
    settings = None
    built = make_window()
    widget = built.labeling_widget.view
    paths = generate_images(tmp_path / "images", [2], 32)
    widget.import_image_folder(str(tmp_path / "images"), load=False)
    widget.load_file(paths[2][0])
    widget.set_label_filter_value("")
    widget.dirty = False
    built.close()

    settings = RealQSettings(
        str(tmp_path / "settings.ini"), RealQSettings.Format.IniFormat
    )
    assert settings.value("label_filter", "") == ""


def test_non_string_last_open_dir_does_not_crash_startup(
    make_window, tmp_path
):
    """A corrupted registry value must not stop the app from launching."""
    built = make_window(seed={"last_open_dir": ["C:\nope"]})
    widget = built.labeling_widget.view

    assert widget.file_list_widget.count() == 0
    assert widget.filename is None


def test_run_all_disabled_after_closing_file(window, tmp_path):
    """Auto Run needs an open image; closing one must disable it."""
    widget = window.labeling_widget.view
    paths = generate_images(tmp_path / "images", [2], 32)
    widget.import_image_folder(str(tmp_path / "images"), load=False)
    widget.load_file(paths[2][0])
    widget.set_target_presence("confirmed")
    assert widget.actions.run_all_images.isEnabled()

    widget.close_file()

    assert widget.filename is None
    assert widget.actions.run_all_images.isEnabled() is False


def test_startup_does_not_scan_exif(make_window, tmp_path, monkeypatch):
    """Restoring the last directory must not trigger a background EXIF scan."""
    from anylabeling.views.labeling.utils import async_exif

    generate_images(tmp_path / "images", [1, 2], 32)
    calls = []
    monkeypatch.setattr(
        async_exif.AsyncExifScanner,
        "start_scan",
        lambda self, files: calls.append(list(files)),
    )

    built = make_window(seed={"last_open_dir": str(tmp_path / "images")})
    widget = built.labeling_widget.view

    assert widget.file_list_widget.count() == 2
    assert calls == []


def test_user_import_still_scans_exif(window, tmp_path, monkeypatch):
    """The EXIF scan is not lost for normal, user-initiated imports."""
    from anylabeling.views.labeling.utils import async_exif

    generate_images(tmp_path / "images", [1, 2], 32)
    calls = []
    monkeypatch.setattr(
        async_exif.AsyncExifScanner,
        "start_scan",
        lambda self, files: calls.append(list(files)),
    )

    widget = window.labeling_widget.view
    widget.import_image_folder(str(tmp_path / "images"))

    assert len(calls) == 1 and len(calls[0]) == 2
