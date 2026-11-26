"""List a public OneDrive share link and get download URLs for its files.

The team's Flat'n'Fold T-shirt drop is a OneDrive folder shared as "anyone with the
link". The OneDrive web viewer reads such a link with an anonymous token; this does
the same, so the pipeline needs no Microsoft login. Download URLs expire after about
an hour, which is why ``RemoteZip`` takes a ``refresh`` callback built from here.
"""
from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request

API = "https://my.microsoftpersonalcontent.com/_api/v2.0"
TOKEN_URL = "https://api-badgerp.svc.ms/v1.0/token"
WEB_APP_ID = "5cbed6ac-a083-4e14-b191-b4ba07653de2"   # the OneDrive web viewer's public app id


def _get(url: str, headers: dict, retries: int = 4) -> dict:
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
                return json.load(r)
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError


def _headers() -> dict:
    req = urllib.request.Request(TOKEN_URL, data=json.dumps({"appId": WEB_APP_ID}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        token = json.load(r)["token"]
    return {"Authorization": f"Badger {token}", "Prefer": "autoredeem"}


def list_share(link: str) -> dict[str, dict]:
    """Every file under the shared folder, keyed by its path inside the share.

    Each value has ``size`` and ``url`` (a short-lived direct download URL).
    """
    share = "u!" + base64.urlsafe_b64encode(link.encode()).decode().rstrip("=")
    h = _headers()
    out: dict[str, dict] = {}

    def walk(item: dict, prefix: str) -> None:
        for c in item.get("children", []):
            path = f"{prefix}{c['name']}"
            if "folder" in c:
                sub = _get(f"{API}/drives/{c['parentReference']['driveId']}/items/{c['id']}?$expand=children", h)
                walk(sub, path + "/")
            else:
                out[path] = {"size": c["size"], "url": c["@content.downloadUrl"]}

    walk(_get(f"{API}/shares/{share}/driveitem?$expand=children", h), "")
    return out
