"""
Seal a document so it cannot be read -- or quietly edited -- on disk.

Asked for: a client's building bifurcation should not be something any user can
open in Notepad and read or change, while the team can still see and edit it
(``scripts/bifurcation_tool.py``). So a document is compressed, then encrypted
with Fernet from the ``cryptography`` package: AES-128-CBC with an HMAC-SHA256
over the whole token. The HMAC matters as much as the secrecy. A file someone
has edited fails to open; it is never decoded into a subtly different building
list that then fills the Building column.

**What this is not.** The app has to read these files on a client's machine
with no network, so the key ships inside the exe. That stops anyone opening the
file; it does not stop someone who unpacks the exe and reads the key out of the
bytecode. Anything stronger means keeping the key off the client machine -- a
server -- or tying it to one Windows account with DPAPI, which would also stop
the team reading a file copied from that machine.

Format: one ASCII header line naming the scheme and the key id, then the token.
The key id is what makes rotation possible: add a key to ``_KEYS`` and point
``_CURRENT_KEY_ID`` at it. Files sealed with the old key still open, and are
re-sealed with the new one on their next save. Never remove a key while files
sealed with it may still exist -- they would become unreadable.
"""
from __future__ import annotations

import zlib

from cryptography.fernet import Fernet, InvalidToken

_MAGIC = b"BLCAD-SEALED-1"

# EDDE deviation: key comes from config/.env, never source (spec D5).
# discipline_engine.edde_config reads [BUILDING_SETTINGS] bifurcation_seal_key
# (or BUILDING_BIFURCATION_SEAL_KEY) and calls register_key("k1", ...).
_KEYS: dict = {}
_CURRENT_KEY_ID = "k1"



def register_key(key_id: str, key: bytes) -> None:
    """EDDE deviation: install a sealing key at run time (see _KEYS)."""
    _KEYS[str(key_id)] = bytes(key)


def seal(data: bytes) -> bytes:
    """Compress and encrypt ``data`` with the current key."""
    token = Fernet(_KEYS[_CURRENT_KEY_ID]).encrypt(zlib.compress(bytes(data), 9))
    return b"%s:%s\n%s" % (_MAGIC, _CURRENT_KEY_ID.encode("ascii"), token)


def unseal(blob: bytes) -> bytes:
    """
    The original bytes of a sealed document.

    Raises ``ValueError`` for anything that is not an intact sealed document:
    another format, an unknown key, or a token that fails its HMAC because the
    file was edited or damaged.
    """
    header, newline, token = bytes(blob or b"").partition(b"\n")
    magic, _, key_id = header.strip().partition(b":")
    if not newline or magic != _MAGIC:
        raise ValueError("not a sealed document")
    key = _KEYS.get(key_id.decode("ascii", "replace"))
    if key is None:
        raise ValueError("sealed with an unknown key %r" % key_id.decode("ascii", "replace"))
    try:
        return zlib.decompress(Fernet(key).decrypt(token.strip()))
    except (InvalidToken, zlib.error) as exc:
        raise ValueError("sealed document is damaged or was edited") from exc
