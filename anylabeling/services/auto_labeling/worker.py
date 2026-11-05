from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot


class GenericWorker(QObject):
    finished = pyqtSignal()

    def __init__(self, func, *args, **kwargs):
        super().__init__()
        self.func = func
        self.args = args
        self.kwargs = kwargs

    @pyqtSlot()
    def run(self):
        args, kwargs = self.args, self.kwargs
        try:
            self.func(*args, **kwargs)
        finally:
            # Drop the arguments before signalling completion. Predictions
            # pass the full frame, so a worker that keeps its args alive
            # holds that image until the worker itself is destroyed.
            self.args = ()
            self.kwargs = {}
            self.finished.emit()
