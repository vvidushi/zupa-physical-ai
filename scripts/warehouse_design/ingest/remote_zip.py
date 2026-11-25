"""Read single members of a remote zip (or a split zip) with HTTP range requests.

The raw T-shirt archives are 20-110 GB each, but a batch needs only a few files per
episode (trackers, hand poses, 11 frames). Reading the central directory and then
each wanted member by byte range means nothing else is downloaded or stored.

A split zip (``x.z01 .. x.zNN, x.zip``) is one archive whose bytes run across the
parts in order; ``urls[d]`` is the URL of disk ``d``.
"""
from __future__ import annotations

import os
import random
import struct
import time
import urllib.error
import urllib.request
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass

RETRIES = 8
MAX_WAIT = 120                   # seconds, cap on one backoff
TRANSIENT_HTTP = {429, 500, 502, 503, 504}


@dataclass(frozen=True)
class Member:
    name: str
    disk: int
    offset: int          # of the local header, within ``disk``
    csize: int
    usize: int
    method: int          # 0 stored, 8 deflate


def is_transient(exc: BaseException) -> bool:
    """Rate limits, server errors, timeouts and dropped connections: worth retrying later.
    Any other HTTP error (403 from an expired link, 404) is not."""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in TRANSIENT_HTTP
    return isinstance(exc, (urllib.error.URLError, TimeoutError, ConnectionError))


def _auth(url: str) -> dict:
    """A free Hugging Face token (HF_TOKEN) raises the anonymous rate limit."""
    token = os.environ.get("HF_TOKEN")
    return {"Authorization": f"Bearer {token}"} if token and url.startswith("https://huggingface.co/") else {}


def http_get(url: str, rng: tuple[int, int] | None = None):
    """Body and headers of a GET (a byte range when ``rng`` is given). Transient errors
    are retried with backoff, honouring Retry-After; the last one is raised."""
    for attempt in range(RETRIES):
        extra = {"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {}
        req = urllib.request.Request(url, headers={**_auth(url), **extra})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.read(), r.headers
        except Exception as e:
            if not is_transient(e) or attempt == RETRIES - 1:
                raise
            after = getattr(e, "headers", None) and e.headers.get("Retry-After")
            wait = float(after) if after and after.isdigit() else 2 ** attempt
            time.sleep(min(wait, MAX_WAIT) + random.uniform(0, 1))
    raise AssertionError


def http_range(url: str, start: int, end: int) -> bytes:
    """Bytes start..end inclusive."""
    data, _ = http_get(url, (start, end))
    if len(data) != end - start + 1:
        raise OSError(f"short read from {url} [{start}-{end}]: {len(data)} bytes")
    return data


def http_size(url: str) -> int:
    """Total size from a 1-byte range read (OneDrive download URLs stall on HEAD)."""
    _, headers = http_get(url, (0, 0))
    return int(headers["Content-Range"].rsplit("/", 1)[1])


def _inflate(m: Member, data: bytes) -> bytes:
    if m.method == 0:
        return data
    if m.method == 8:
        return zlib.decompress(data, -15)
    raise ValueError(f"unsupported compression method {m.method} for {m.name}")


def _parse_entries(buf: bytes, pos: int = 0) -> Iterator[tuple[Member, int]]:
    """Central-directory records from ``buf``; yields (member, end position)."""
    while pos + 46 <= len(buf) and buf[pos:pos + 4] == b"PK\x01\x02":
        (_, _, _, _, method, _, _, _, csize, usize, fl, xl, cl, disk, _, _, off) = struct.unpack(
            "<4sHHHHHHIIIHHHHHII", buf[pos:pos + 46])
        end = pos + 46 + fl + xl + cl
        if end > len(buf):
            return
        name = buf[pos + 46:pos + 46 + fl].decode("utf-8", "replace")
        extra, q = buf[pos + 46 + fl:pos + 46 + fl + xl], 0
        while q + 4 <= len(extra):                        # zip64 sizes/offset/disk
            hid, hl = struct.unpack("<HH", extra[q:q + 4])
            if hid == 1:
                v, k = extra[q + 4:q + 4 + hl], 0
                if usize == 0xFFFFFFFF:
                    usize, k = struct.unpack("<Q", v[k:k + 8])[0], k + 8
                if csize == 0xFFFFFFFF:
                    csize, k = struct.unpack("<Q", v[k:k + 8])[0], k + 8
                if off == 0xFFFFFFFF:
                    off, k = struct.unpack("<Q", v[k:k + 8])[0], k + 8
                if disk == 0xFFFF:
                    disk = struct.unpack("<I", v[k:k + 4])[0]
            q += 4 + hl
        yield Member(name, disk, off, csize, usize, method), end
        pos = end


class RemoteZip:
    """``urls`` is one URL per disk; a plain zip has one. ``refresh`` re-resolves
    expiring URLs (OneDrive download links) and is called once on an HTTP error."""

    def __init__(self, urls: list[str], refresh: Callable[[], list[str]] | None = None):
        self.urls, self._refresh = urls, refresh
        self._sizes: dict[int, int] = {}
        last = len(urls) - 1
        n = self.size(last)
        tail = self._range(last, max(0, n - 65558), n - 1)
        i = tail.rfind(b"PK\x05\x06")
        if i < 0:
            raise ValueError(f"no end-of-central-directory record in {urls[last]}")
        _, _, cd_disk, _, n_total, cd_size, cd_off, _ = struct.unpack("<4sHHHHIIH", tail[i:i + 22])
        if cd_off == 0xFFFFFFFF or n_total == 0xFFFF or cd_size == 0xFFFFFFFF:
            j = tail.rfind(b"PK\x06\x07")
            _, z_disk, z_off, _ = struct.unpack("<4sIQI", tail[j:j + 20])
            rec = self._range(z_disk, z_off, z_off + 55)
            (_, _, _, _, _, cd_disk, _, n_total, cd_size, cd_off) = struct.unpack("<4sQHHIIQQQQ", rec)
        self.cd_disk, self.cd_off, self.cd_size, self.n_entries = cd_disk, cd_off, cd_size, n_total

    def size(self, disk: int) -> int:
        if disk not in self._sizes:
            self._sizes[disk] = self._call(lambda: http_size(self.urls[disk]))
        return self._sizes[disk]

    def _call(self, fn):
        try:
            return fn()
        except urllib.error.HTTPError:
            if self._refresh is None:
                raise
            self.urls = self._refresh()
            return fn()

    def _range(self, disk: int, start: int, end: int) -> bytes:
        return self._call(lambda: http_range(self.urls[disk], start, end))

    def read_span(self, disk: int, offset: int, length: int) -> bytes:
        """``length`` bytes from (disk, offset), continuing into the next parts if needed."""
        out = bytearray()
        while length > 0 and disk < len(self.urls):
            avail = self.size(disk) - offset
            if avail <= 0:
                disk, offset = disk + 1, 0
                continue
            take = min(length, avail)
            out += self._range(disk, offset, offset + take - 1)
            length -= take
            disk, offset = disk + 1, 0
        return bytes(out)

    def _cd_locate(self, pos: int) -> tuple[int, int]:
        disk, off = self.cd_disk, self.cd_off + pos
        while off >= self.size(disk):
            off -= self.size(disk)
            disk += 1
        return disk, off

    def members(self, start: int = 0, stop: int | None = None, block: int = 32 << 20) -> Iterator[Member]:
        """Walk the central directory from byte ``start`` (resyncing on the next record)
        in ``block``-sized reads, stopping at ``stop`` or its end."""
        stop = self.cd_size if stop is None else min(stop, self.cd_size)
        pos, first = start, start > 0
        while pos < stop:
            disk, off = self._cd_locate(pos)
            buf = self.read_span(disk, off, min(block, self.cd_size - pos))
            p = 0
            if first:
                p, first = buf.find(b"PK\x01\x02"), False
                if p < 0:
                    return
            end = p
            for m, end in _parse_entries(buf, p):
                yield m
            if end == p:            # one record larger than the block: never happens in practice
                raise ValueError("central directory record larger than read block")
            pos += end

    def read(self, m: Member) -> bytes:
        return self.read_many([m])[0]

    def read_many(self, members: list[Member], gap: int = 64 << 10) -> list[bytes]:
        """Several members in as few requests as possible: members on the same disk
        less than ``gap`` bytes apart are fetched as one span."""
        order = sorted(range(len(members)), key=lambda i: (members[i].disk, members[i].offset))
        out: list[bytes] = [b""] * len(members)
        spans: list[list[int]] = []
        for i in order:
            m = members[i]
            if spans and members[spans[-1][-1]].disk == m.disk and \
                    m.offset - self._end(members[spans[-1][-1]]) < gap:
                spans[-1].append(i)
            else:
                spans.append([i])
        for span in spans:
            first, last = members[span[0]], members[span[-1]]
            buf = self.read_span(first.disk, first.offset, self._end(last) - first.offset)
            for i in span:
                m = members[i]
                p = m.offset - first.offset
                fl, xl = struct.unpack("<HH", buf[p + 26:p + 30])
                start = p + 30 + fl + xl
                data = buf[start:start + m.csize]
                if len(data) < m.csize:                     # local extra field longer than the slack
                    data = self.read_span(*self._advance(m.disk, m.offset, 30 + fl + xl), m.csize)
                out[i] = _inflate(m, data)
        return out

    @staticmethod
    def _end(m: Member) -> int:
        """Upper bound of a member's last byte: header, name and extra fit in the slack."""
        return m.offset + 30 + 1024 + m.csize

    def _advance(self, disk: int, offset: int, n: int) -> tuple[int, int]:
        offset += n
        while offset >= self.size(disk):
            offset -= self.size(disk)
            disk += 1
        return disk, offset
