"""B4.4 U6 test helper: makes tokens for the auth tests (stdlib only). Test keys only - deterministic, generated in memory,
never stored. RSA signing is the textbook PKCS#1 v1.5 (RFC 8017 §8.2.1) built independently of ``api.jwt_verify``'s
verification (which is itself cross-checked against tokens signed by OpenSSL: tests/fixtures/jwt/openssl_rsa.json)."""

from __future__ import annotations

import hashlib
import hmac
import json
import random

from lmf_quant.api.jwt_verify import b64url_encode

DIGEST_INFO = {"sha256": "3031300d060960864801650304020105000420", "sha384": "3041300d060960864801650304020205000430",
               "sha512": "3051300d060960864801650304020305000440"}
HASH = {"RS256": "sha256", "RS384": "sha384", "RS512": "sha512", "HS256": "sha256", "HS384": "sha384", "HS512": "sha512"}
SMALL_PRIMES = [p for p in range(3, 2000, 2) if all(p % q for q in range(3, int(p ** 0.5) + 1, 2))]


def _probable_prime(n: int, rng: random.Random) -> bool:
    if any(n % p == 0 for p in SMALL_PRIMES):
        return n in SMALL_PRIMES
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for _ in range(24):
        x = pow(rng.randrange(2, n - 2), d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def _prime(bits: int, rng: random.Random) -> int:
    while True:
        c = rng.getrandbits(bits) | (1 << (bits - 1)) | (1 << (bits - 2)) | 1
        if _probable_prime(c, rng):
            return c


def rsa_keypair(seed: int, bits: int = 2048) -> tuple[int, int, int]:
    """(n, e, d) of a deterministic TEST key."""
    rng = random.Random(seed)
    e = 65537
    while True:
        p, q = _prime(bits // 2, rng), _prime(bits // 2, rng)
        phi = (p - 1) * (q - 1)
        if p != q and phi % e and (p * q).bit_length() == bits:
            return p * q, e, pow(e, -1, phi)


def jwk(n: int, e: int, kid: str | None = None, **extra) -> dict:
    out = {"kty": "RSA", "n": b64url_encode(n.to_bytes((n.bit_length() + 7) // 8, "big")),
           "e": b64url_encode(e.to_bytes((e.bit_length() + 7) // 8, "big")), **extra}
    if kid is not None:
        out["kid"] = kid
    return out


def _seg(obj) -> str:
    return b64url_encode(json.dumps(obj, separators=(",", ":")).encode() if not isinstance(obj, (bytes, str))
                         else (obj.encode() if isinstance(obj, str) else obj))


def sign_rs(claims: dict, n: int, d: int, alg: str = "RS256", header: dict | None = None) -> str:
    h = {"alg": alg, "typ": "JWT", **(header or {})}
    si = f"{_seg(h)}.{_seg(claims)}"
    k = (n.bit_length() + 7) // 8
    t = bytes.fromhex(DIGEST_INFO[HASH[alg]]) + hashlib.new(HASH[alg], si.encode()).digest()
    em = b"\x00\x01" + b"\xff" * (k - len(t) - 3) + b"\x00" + t
    sig = pow(int.from_bytes(em, "big"), d, n).to_bytes(k, "big")
    return f"{si}.{b64url_encode(sig)}"


def sign_hs(claims: dict, secret: bytes, alg: str = "HS256", header: dict | None = None) -> str:
    h = {"alg": alg, "typ": "JWT", **(header or {})}
    si = f"{_seg(h)}.{_seg(claims)}"
    return f"{si}.{b64url_encode(hmac.new(secret, si.encode(), HASH[alg]).digest())}"


def raw_token(header_text: str, payload_text: str, signature: bytes = b"sig") -> str:
    """A token from raw JSON texts (duplicate keys, NaN, ...), signature arbitrary."""
    return f"{_seg(header_text)}.{_seg(payload_text)}.{b64url_encode(signature)}"


def sign_hs_raw(header_text: str, payload_text: str, secret: bytes, alg: str = "HS256") -> str:
    """A VALIDLY signed token over raw JSON texts (to reach the claims parser with duplicate keys / NaN)."""
    si = f"{_seg(header_text)}.{_seg(payload_text)}"
    return f"{si}.{b64url_encode(hmac.new(secret, si.encode(), HASH[alg]).digest())}"
