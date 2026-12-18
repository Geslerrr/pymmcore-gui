"""Make pymmcore-plus file logging tolerant of a locked log file on Windows."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler


class _LockTolerantRotatingFileHandler(RotatingFileHandler):
    """RotatingFileHandler that skips rollover if another process holds the file.

    On Windows a file cannot be renamed while another process (e.g. a second
    GUI instance, a PyCharm console or a notebook kernel that imported
    pymmcore_plus) has it open. The stock handler then prints a
    "--- Logging error ---" traceback for *every* record. Here we keep appending
    to the current file and stop trying to rotate for the rest of this process;
    the next process that has the file to itself will rotate it.
    """

    def doRollover(self) -> None:
        try:
            super().doRollover()
        except PermissionError:
            self.maxBytes = 0  # disables shouldRollover() for this process
            if self.stream is None:
                self.stream = self._open()


def make_pymm_log_rotation_lock_tolerant() -> None:
    """Swap pymmcore-plus's RotatingFileHandler for a lock-tolerant one."""
    import pymmcore_plus  # noqa: F401  (configures the "pymmcore-plus" logger)

    pymm_logger = logging.getLogger("pymmcore-plus")
    for old in list(pymm_logger.handlers):
        if type(old) is not RotatingFileHandler:
            continue
        new = _LockTolerantRotatingFileHandler(
            old.baseFilename,
            maxBytes=old.maxBytes,
            backupCount=old.backupCount,
            encoding=old.encoding,
            delay=True,
        )
        new.setLevel(old.level)
        new.setFormatter(old.formatter)
        for f in old.filters:
            new.addFilter(f)
        pymm_logger.removeHandler(old)
        old.close()
        pymm_logger.addHandler(new)


make_pymm_log_rotation_lock_tolerant()
