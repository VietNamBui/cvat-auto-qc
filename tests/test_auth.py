"""Viewer identification from the CVAT session (CVAT faked with a tiny HTTP server)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from dashboard.auth import viewer_from_session

USERS = {"s-admin": {"username": "buivi", "is_superuser": True},
         "s-user": {"username": "annotator1", "is_superuser": False}}


class FakeCvat(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        if self.headers.get("Host") != "localhost:8080":  # like CVAT: session bound to the public host
            self.send_response(401)
            self.end_headers()
            return
        cookie = self.headers.get("Cookie", "")
        sid = dict(p.strip().split("=", 1) for p in cookie.split(";") if "=" in p).get("sessionid")
        user = USERS.get(sid)
        if self.path != "/api/users/self" or user is None:
            self.send_response(401)
            self.end_headers()
            return
        body = json.dumps(user).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def cvat():
    srv = HTTPServer(("127.0.0.1", 0), FakeCvat)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_admin_can_edit(cvat):
    v = viewer_from_session("s-admin", base_url=cvat)
    assert v.username == "buivi" and v.can_edit_rules


def test_normal_user_read_only(cvat):
    v = viewer_from_session("s-user", base_url=cvat)
    assert v.logged_in and not v.can_edit_rules


def test_anonymous_and_bad_session(cvat):
    assert not viewer_from_session(None, base_url=cvat).logged_in
    assert not viewer_from_session("expired", base_url=cvat).logged_in
    assert not viewer_from_session("s-admin", base_url="http://127.0.0.1:1").logged_in  # CVAT down
