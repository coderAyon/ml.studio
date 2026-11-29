"""Start the installed Orange Canvas with an optional File → Data Table workflow."""
import sys
from pathlib import Path

from AnyQt.QtCore import QUrl
from Orange.canvas.__main__ import OMain


class StudioCanvas(OMain):
    def __init__(self, snapshot=None):
        super().__init__()
        self.snapshot = snapshot

    def setup_main_window(self):
        window = super().setup_main_window()
        if self.snapshot is not None:
            if Path(self.snapshot).suffix.casefold() != ".tab":
                raise ValueError("Choose an Orange tabular dataset.")
            from Orange.widgets.data.owfile import OWFile, OWFileDropHandler
            scheme = window.current_document().scheme()
            settings = OWFileDropHandler().parametersFromUrl(QUrl.fromLocalFile(self.snapshot))
            settings["__version__"] = OWFile.settings_version
            source = scheme.new_node(self.registry.widget("Orange.widgets.data.owfile.OWFile"),
                                     position=(140, 150), properties=settings)
            table = scheme.new_node(self.registry.widget("Orange.widgets.data.owtable.OWTable"),
                                    position=(390, 150))
            scheme.new_link(source, "Data", table, "Data")
        return window


if __name__ == "__main__":
    snapshot = sys.argv[1] if len(sys.argv) > 1 else None
    sys.argv = ["Orange", "--no-welcome", "--no-splash", "--force-discovery"]
    StudioCanvas(snapshot).run(sys.argv)
