"""Materialize the public-domain story locally. No pre-labelled examples."""
import hashlib
from pathlib import Path
import sys
from urllib.request import urlopen

URL = ("https://raw.githubusercontent.com/GITenberg/Alice-s-Adventures-in-Wonderland_11/"
       "7f18748e114b994d5d9454d5793581bc0b9cf9d7/11.txt")
DIGEST = "8485cb07f95ab599eb96cc6f8f7ae264c9e5bf45022c1a0bcb9deebd1dc45fb2"
DATA = Path(__file__).with_name("alice.txt")


def prepare(raw):
    text = raw.decode("ascii")
    body = " ".join(text[text.index("CHAPTER I."):text.rindex("THE END")].split())
    return body.encode("ascii")


def verify(data):
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Unexpected corpus. Check source revision and preprocessing.")
    return data.decode("ascii")


if __name__ == "__main__":
    if not DATA.exists():
        src = Path(sys.argv[1]).read_bytes() if len(sys.argv)>1 else urlopen(URL, timeout=40).read()
        payload = prepare(src)
        verify(payload)
        with DATA.open("xb") as f:
            f.write(payload)
    print(len(verify(DATA.read_bytes())), "characters verified")
