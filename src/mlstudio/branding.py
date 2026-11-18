"""Shared native application branding for Qt windows and Windows taskbar grouping."""
import ctypes
import sys
from pathlib import Path

from PySide6.QtGui import QIcon


APP_USER_MODEL_ID = "Ayon.MLStudio.Desktop"
APP_ICON_PATH = Path(__file__).resolve().parent / "assets" / "app.ico"


def app_icon() -> QIcon:
    """Return the packaged ML Studio icon (or an empty icon during development)."""
    return QIcon(str(APP_ICON_PATH)) if APP_ICON_PATH.is_file() else QIcon()


def set_windows_app_user_model_id() -> None:
    """Give Windows taskbar grouping a stable product identity before Qt starts."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
    except (AttributeError, OSError):
        # The window icon still works if an older or restricted Windows shell
        # does not expose the taskbar identity API.
        return
