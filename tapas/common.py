"""Common helpers and constants shared across the package."""

import hashlib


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
