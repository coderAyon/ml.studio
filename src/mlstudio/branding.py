"""Shared native application branding for Qt windows and Windows taskbar grouping."""
import ctypes
import sys
from pathlib import Path
from uuid import UUID

from PySide6.QtGui import QIcon


APP_USER_MODEL_ID = "Ayon.MLStudio.Desktop"
APP_ICON_PATH = Path(__file__).resolve().parent / "assets" / "app.ico"
_WINDOW_PROPERTY_BUFFERS = {}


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


def set_windows_window_identity(hwnd: int) -> bool:
    """Give a hosted Python window ML Studio's taskbar name, icon and relaunch path."""
    if sys.platform != "win32" or not hwnd:
        return False

    try:
        from ctypes import wintypes

        class GUID(ctypes.Structure):
            _fields_ = [("bytes", ctypes.c_ubyte * 16)]

        class PROPERTYKEY(ctypes.Structure):
            _fields_ = [("fmtid", GUID), ("pid", wintypes.DWORD)]

        class PROPVARIANT_VALUE(ctypes.Union):
            _fields_ = [("pwszVal", wintypes.LPWSTR), ("padding", ctypes.c_ubyte * 16)]

        class PROPVARIANT(ctypes.Structure):
            _fields_ = [
                ("vt", wintypes.USHORT), ("wReserved1", wintypes.USHORT),
                ("wReserved2", wintypes.USHORT), ("wReserved3", wintypes.USHORT),
                ("value", PROPVARIANT_VALUE),
            ]

        def guid(value):
            return GUID.from_buffer_copy(UUID(value).bytes_le)

        def key(property_id):
            return PROPERTYKEY(guid("9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3"), property_id)

        root = Path(__file__).resolve().parents[2]
        launcher = Path(sys.executable) if getattr(sys, "frozen", False) else root / "MLStudio.exe"
        if launcher.is_file():
            command = f'"{launcher}"'
            icon_resource = f"{launcher},0"
        else:
            command = f'"{sys.executable}" "{root / "main.py"}"'
            icon_resource = f"{APP_ICON_PATH},0"

        properties = [
            (key(5), APP_USER_MODEL_ID),
            (key(2), command),
            (key(4), "Machine Learning Studio"),
            (key(3), icon_resource),
        ]
        iid = guid("886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99")
        store = ctypes.c_void_p()
        shell = ctypes.WinDLL("shell32", use_last_error=True)
        get_store = shell.SHGetPropertyStoreForWindow
        get_store.argtypes = [wintypes.HWND, ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)]
        get_store.restype = ctypes.c_long
        if get_store(wintypes.HWND(hwnd), ctypes.byref(iid), ctypes.byref(store)) < 0:
            return False

        buffers = []
        try:
            vtable = ctypes.cast(store, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
            set_value = ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(PROPERTYKEY), ctypes.POINTER(PROPVARIANT)
            )(vtable[6])
            succeeded = True
            for prop_key, text in properties:
                buffer = ctypes.create_unicode_buffer(text)
                buffers.append(buffer)
                variant = PROPVARIANT()
                variant.vt = 31  # VT_LPWSTR
                variant.value.pwszVal = ctypes.cast(buffer, wintypes.LPWSTR)
                if set_value(store, ctypes.byref(prop_key), ctypes.byref(variant)) < 0:
                    succeeded = False
                    break
            if succeeded:
                _WINDOW_PROPERTY_BUFFERS[int(hwnd)] = buffers
            return succeeded
        finally:
            release = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtable[2])
            release(store)
    except (AttributeError, OSError, TypeError, ValueError):
        return False
