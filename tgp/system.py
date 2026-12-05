"""Small OS helpers."""
import os


def keep_awake():
    """Stop Windows from sleeping while this process runs (released automatically on exit)."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # CONTINUOUS|SYSTEM_REQUIRED
