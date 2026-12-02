"""Incrementally extract one string field from a JSON object while it streams.

The answer call returns strict JSON (so it can be validated), but users should still see
the answer appear token by token. This decoder watches the raw stream and emits the
decoded characters of `"answer": "..."` as they arrive, handling escapes split across
chunks.
"""

import json
import re

_ESCAPES = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}


class JsonFieldStreamer:
    """Feed raw JSON text; get back newly decoded characters of the target string field."""

    def __init__(self, field: str = "answer") -> None:
        self._key = re.compile(r'"' + re.escape(field) + r'"\s*:\s*"')
        self._buf = ""
        self._pos = 0  # next unread index inside the field value
        self._state = "seek"  # seek -> in -> done

    def feed(self, chunk: str) -> str:
        self._buf += chunk
        if self._state == "seek":
            m = self._key.search(self._buf)
            if not m:
                return ""
            self._state, self._pos = "in", m.end()
        if self._state != "in":
            return ""
        out: list[str] = []
        i, buf = self._pos, self._buf
        while i < len(buf):
            c = buf[i]
            if c == '"':
                self._state = "done"
                i += 1
                break
            if c != "\\":
                out.append(c)
                i += 1
                continue
            if i + 1 >= len(buf):
                break  # escape split across chunks: wait for more
            nxt = buf[i + 1]
            if nxt == "u":
                if i + 6 > len(buf):
                    break
                out.append(json.loads(f'"{buf[i : i + 6]}"'))
                i += 6
            else:
                out.append(_ESCAPES.get(nxt, nxt))
                i += 2
        self._pos = i
        return "".join(out)
