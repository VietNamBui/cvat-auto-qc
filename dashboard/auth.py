"""Identify the viewer from their CVAT session.

The dashboard is served under the CVAT origin (localhost:8080/qc), so the browser sends
CVAT's session cookie with every request. We ask CVAT who that session belongs to.
Only CVAT superusers may change rules; everyone else gets a read-only view.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass

CVAT_INTERNAL = os.getenv("CVAT_URL", "http://cvat-server:8080").rstrip("/")
# CVAT only accepts the browser's session for the host it was created on, so the
# server-side check must present the public host, not the internal container name.
CVAT_PUBLIC_HOST = os.getenv("CVAT_PUBLIC_HOST", "localhost:8080")
SESSION_COOKIE = "sessionid"


@dataclass(frozen=True)
class Viewer:
    username: str | None
    is_superuser: bool = False

    @property
    def logged_in(self) -> bool:
        return self.username is not None

    @property
    def can_edit_rules(self) -> bool:
        return self.is_superuser


ANONYMOUS = Viewer(None)


def cvat_get_as_user(path: str, session_id: str | None, csrf: str | None = None,
                     base_url: str = CVAT_INTERNAL, timeout: float = 5,
                     public_host: str | None = CVAT_PUBLIC_HOST) -> dict | None:
    """GET a CVAT API path with the *browser's* session: what this user may see, or None."""
    if not session_id:
        return None
    cookie = f"{SESSION_COOKIE}={session_id}" + (f"; csrftoken={csrf}" if csrf else "")
    # no "Accept: application/json": CVAT answers 406 to it (it serves its own media type)
    headers = {"Cookie": cookie}
    if public_host:
        headers["Host"] = public_host
    req = urllib.request.Request(f"{base_url}{path}", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None


def viewer_from_session(session_id: str | None, csrf: str | None = None,
                        base_url: str = CVAT_INTERNAL, timeout: float = 5,
                        public_host: str | None = CVAT_PUBLIC_HOST) -> Viewer:
    data = cvat_get_as_user("/api/users/self", session_id, csrf, base_url, timeout, public_host)
    if not data:
        return ANONYMOUS
    return Viewer(username=data.get("username"), is_superuser=bool(data.get("is_superuser")))
