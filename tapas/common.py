"""Common helpers and constants shared across the package."""

import hashlib
import sys
import time


# Layer-group keywords accepted by --vac-layers. Anion layers are tagged
# surf_{top,bottom}, subsurf_{top,bottom}, inner_{N}; these keys select them.
VALID_LAYER_KEYS = {"surf", "subsurf", "inner"}


class TapasError(Exception):
    """Unrecoverable input or consistency error.

    Raised by the library instead of exiting, so that notebooks and other
    callers can catch it; the command line (`tapas.cli.main`) prints it as
    `[ERROR] ...` and exits with status 1.
    """


def die(msg):
    """Abort the current operation with a TapasError carrying `msg`."""
    raise TapasError(msg)


def warn(msg):
    """Print a non-fatal warning (indented to stand out in the run log)."""
    print(f"  [WARNING] {msg}")


class Progress:
    """Progress line that is safe in log files.

    On a terminal every update rewrites the same line (carriage return). When stdout is
    redirected (SLURM/PBS logs, pipes) a carriage return would glue the whole run into one
    enormous line, so there each update is written as its own line, at most once every
    `interval` seconds (`force=True` always writes), and nothing is printed to clear the line.
    """

    def __init__(self, interval=30.0, stream=None):
        self.stream = stream or sys.stdout
        self.tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self.interval = interval
        self._last = None
        self._dirty = False

    def __call__(self, msg, force=False):
        if self.tty:
            print("\r" + msg, end="", flush=True, file=self.stream)
            self._dirty = True
            return
        now = time.time()
        if force or self._last is None or now - self._last >= self.interval:
            print(msg.strip(), flush=True, file=self.stream)
            self._last = now

    def clear(self, width=100):
        """Erase the progress line (terminal only)."""
        if self.tty and self._dirty:
            print("\r" + " " * width + "\r", end="", file=self.stream)
            self._dirty = False

    def end(self):
        """Finish the progress line before normal output continues (terminal only)."""
        if self.tty and self._dirty:
            print(file=self.stream)
            self._dirty = False


def get_dopants(args):
    """Dopant species given with --dopant (or recorded in a config_info.txt), as a tuple."""
    return tuple(getattr(args, "dopant", None) or ())


def stable_hash(obj):
    """Deterministic 16-hex-char sha1 of repr(obj).

    Used as the canonical-configuration key. Unlike Python's built-in hash(),
    sha1 is stable across interpreter sessions, so canonical hashes and
    --seed reproducibility hold between separate runs.
    """
    return hashlib.sha1(repr(obj).encode()).hexdigest()[:16]
