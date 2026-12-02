"""Python 3.10 compatibility shim for this package (datetime.UTC)."""

import datetime as _datetime

if not hasattr(_datetime, "UTC"):
    _datetime.UTC = _datetime.timezone.utc
