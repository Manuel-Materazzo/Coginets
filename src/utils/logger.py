"""Structured logging utility for organized, visually pleasing console output."""

import logging
import sys
from contextlib import contextmanager
from typing import Any, Iterator

from pandas import DataFrame


def _supports_color() -> bool:
    """True if stdout is a terminal that renders ANSI escape codes, enabling them on Windows if needed."""
    if not (hasattr(sys.stdout, 'isatty') and sys.stdout.isatty()):
        return False
    if sys.platform != 'win32':
        return True

    import ctypes
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.GetStdHandle(-11)  # stdout
    mode = ctypes.c_ulong()
    virtual_terminal_processing = 0x0004
    return bool(kernel32.GetConsoleMode(handle, ctypes.byref(mode))
                and kernel32.SetConsoleMode(handle, mode.value | virtual_terminal_processing))


class Logger:
    """Provides structured, hierarchical console output with visual formatting."""

    _BOLD = '\033[1m'
    _DIM = '\033[2m'
    _CYAN = '\033[96m'
    _GREEN = '\033[92m'
    _YELLOW = '\033[93m'
    _RED = '\033[91m'
    _BLUE = '\033[94m'
    _RESET = '\033[0m'

    _WIDTH = 70

    def __init__(self):
        self._indent = 0
        self._colors = _supports_color()
        self._level = logging.INFO

    def set_level(self, level: int):
        """
        Silences messages below the level: logging.INFO (default, prints everything),
        logging.WARNING (warnings and errors), logging.ERROR, or above to print nothing.
        """
        self._level = level

    @contextmanager
    def quiet(self, level: int = logging.WARNING) -> Iterator[None]:
        """Context manager that prints only warnings and errors (or the given level and above) inside it."""
        previous = self._level
        self.set_level(level)
        try:
            yield
        finally:
            self.set_level(previous)

    def _print(self, text: str = '', level: int = logging.INFO):
        if level >= self._level:
            print(text)

    def _c(self, code: str, text: str) -> str:
        return f"{code}{text}{self._RESET}" if self._colors else text

    def _pad(self) -> str:
        return "│  " * self._indent

    def header(self, text: str):
        """Big prominent header with double-line box."""
        w = self._WIDTH
        padded = f"  {text}"
        self._print()
        self._print(self._c(self._CYAN, f"  ╔{'═' * (w - 2)}╗"))
        self._print(self._c(self._CYAN, f"  ║{padded:<{w - 2}}║"))
        self._print(self._c(self._CYAN, f"  ╚{'═' * (w - 2)}╝"))
        self._print()

    def section(self, text: str):
        """Opens a labeled section with a top border."""
        prefix = self._pad()
        remaining = self._WIDTH - len(prefix) - len(text) - 4
        line = '─' * max(remaining, 2)
        self._print(self._c(self._BLUE, f"{prefix}┌─ ") + self._c(self._BOLD, text) + self._c(self._BLUE, f" {line}"))

    def end_section(self):
        """Closes the current section with a bottom border."""
        prefix = self._pad()
        line = '─' * (self._WIDTH - len(prefix) - 1)
        self._print(self._c(self._BLUE, f"{prefix}└{line}"))

    @contextmanager
    def group(self, title: str):
        """Context manager that opens and closes a section automatically."""
        self.section(title)
        self._indent += 1
        try:
            yield
        finally:
            self._indent -= 1
            self.end_section()

    def info(self, message: str):
        """Standard info line."""
        prefix = self._c(self._BLUE, f"{self._pad()}│")
        self._print(f"{prefix}  {message}")

    def detail(self, message: str):
        """Dimmed detail/verbose line."""
        prefix = self._c(self._BLUE, f"{self._pad()}│")
        self._print(f"{prefix}  {self._c(self._DIM, message)}")

    def result(self, label: str, value: Any):
        """Key-value result line with bold value."""
        prefix = self._c(self._BLUE, f"{self._pad()}│")
        self._print(f"{prefix}  {label}: {self._c(self._BOLD, str(value))}")

    def success(self, message: str):
        """Success line with green checkmark."""
        prefix = self._c(self._BLUE, f"{self._pad()}│")
        self._print(f"{prefix}  {self._c(self._GREEN, '✓')} {message}")

    def warning(self, message: str):
        """Warning line with yellow indicator."""
        prefix = self._c(self._BLUE, f"{self._pad()}│")
        self._print(f"{prefix}  {self._c(self._YELLOW, '⚠')} {message}", logging.WARNING)

    def error(self, message: str):
        """Error line with red indicator."""
        prefix = self._c(self._BLUE, f"{self._pad()}│")
        self._print(f"{prefix}  {self._c(self._RED, '✗')} {message}", logging.ERROR)

    def table(self, df: DataFrame):
        """Prints a DataFrame as an indented table."""
        for line in df.to_string().split('\n'):
            self.info(line)

    def blank(self):
        """Prints a continuation line."""
        self._print(self._c(self._BLUE, f"{self._pad()}│"))


log = Logger()
