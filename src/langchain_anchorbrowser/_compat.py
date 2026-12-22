"""Version checks for the optional packages."""

import re
from importlib.metadata import PackageNotFoundError, version


def require(package: str, minimum: tuple[int, int], message: str) -> None:
    """Raise ImportError with ``message`` unless ``package`` is installed at ``minimum`` (major, minor) or later."""
    try:
        installed = re.match(r"(\d+)\.(\d+)", version(package))
    except PackageNotFoundError as e:
        raise ImportError(message) from e
    if installed and (int(installed[1]), int(installed[2])) < minimum:
        raise ImportError(f"{message} Found {package} {version(package)}.")
