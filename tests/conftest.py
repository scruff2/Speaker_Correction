"""The tests never read or write the settings the program itself remembers."""
import tempfile
from pathlib import Path

from speakercal import ui_common

_folder = tempfile.TemporaryDirectory(prefix="speakercal_tests_", ignore_cleanup_errors=True)
ui_common.SETTINGS = Path(_folder.name) / "settings.json"
