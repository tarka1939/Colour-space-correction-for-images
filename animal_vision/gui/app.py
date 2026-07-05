"""Entry point for the desktop application: `python -m animal_vision.gui.app` or the
`animal-vision-simulator` console script installed by pyproject.toml.
"""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from animal_vision.gui.main_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Animal Vision Simulator")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
