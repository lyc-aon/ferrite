"""Files and pictures on the system clipboard, which terminals do not pass on."""

import base64
import hashlib
import json
import subprocess
import sys

from ferrite import store

_MAC = """
ObjC.import('AppKit');
function run() {
  const board = $.NSPasteboard.generalPasteboard;
  const files = (ObjC.unwrap(board.pasteboardItems) || [])
    .map(item => item.stringForType('public.file-url'))
    .filter(url => !url.isNil())
    .map(url => $.NSURL.URLWithString(url).filePathURL.path.js);
  // A copied file's icon is not a picture to paste.
  if (files.length) return JSON.stringify({files});
  for (const type of ['public.png', 'public.tiff']) {
    const data = board.dataForType(type);
    if (!data.isNil()) return JSON.stringify({picture: data.base64EncodedStringWithOptions(0).js});
  }
  return '{}';
}
"""
_LINUX = (("wl-paste", "--no-newline", "--type"), ("xclip", "-selection", "clipboard", "-o", "-t"))


def files() -> list[str]:
    """The copied files, or a copied picture saved as one. Empty if there is
    neither. Takes a moment, so run it off the UI thread."""
    if sys.platform == "darwin":
        found = json.loads(_run("osascript", "-l", "JavaScript", "-e", _MAC) or b"{}")
        if picture := found.get("picture"):
            return [_save(base64.b64decode(picture))]
        return found.get("files", [])
    for command in _LINUX:
        if uris := _run(*command, "text/uri-list").decode(errors="ignore").split():
            return [uri for uri in uris if uri.startswith("file://")]
        if picture := _run(*command, "image/png"):
            return [_save(picture)]
    return []


def _run(*command: str) -> bytes:
    """Nothing if it fails, as it does when the clipboard lacks the type."""
    try:
        done = subprocess.run(
            command, stdin=subprocess.DEVNULL, capture_output=True, timeout=5, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return b""
    return done.stdout


def _save(picture: bytes) -> str:
    """Tools need a path. The same picture always gets the same one."""
    kind = "png" if picture.startswith(b"\x89PNG") else "tiff"
    path = store.path("pastes") / f"{hashlib.sha256(picture).hexdigest()[:16]}.{kind}"
    if not path.exists():
        store.save(path, picture)
    return str(path)
