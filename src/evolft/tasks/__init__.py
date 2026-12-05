"""Built-in verifiable TaskSpec plugins."""

from evolft.tasks.json_extract import JsonExtractTask
from evolft.tasks.python_code import PythonCodeTask

__all__ = ["JsonExtractTask", "PythonCodeTask"]
