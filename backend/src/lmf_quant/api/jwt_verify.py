"""B4.4 U6: verification of the site's bearer tokens (JWS compact serialisation, RFC 7515 / 7519), standard library only.

No JWT library is installed in the backend image (no new dependency in this phase), so this module verifies the two
families the site's login providers issue: HMAC (HS256/384/512, shared secret) and RSA PKCS#1 v1.5 (RS256/384/512, public
key from PEM or a JWKS). It only VERIFIES - it never signs and never holds a private key.

* RSA verification builds the whole expected encoded message (RFC 8017 §8.2.2: ``0x00 01 FF..FF 00 || DigestInfo || H``)
  and compares it in constant time with ``s^e mod n`` - no parsing of the decrypted block (no Bleichenbacher-style
  leniency); keys below 2048 bits are refused.
* The algorithm comes from the configured allow-list only: ``alg`` of the header must be in it; ``none`` can never be
  configured; HS and RS cannot be mixed (key confusion). Keys come only from configuration (``jku`` / ``x5u`` / ``jwk``
  headers ignored); a ``crit`` header is refused.
* Claims: ``exp`` required; ``nbf`` / ``iat`` checked when present; leeway bounded; a token valid for longer than
  ``max_lifetime`` is refused; ``iss`` exact; ``aud`` equal or contained; the account claim a printable string.
* JSON with duplicate keys or non-finite numbers is refused (no ambiguity between parsers).

Error messages never contain the token or a key. Replacing this module by PyJWT later needs no other change (same inputs,
same claims checks).
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import math
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

HS_ALGS = {"HS256": "sha256", "HS384": "sha384", "HS512": "sha512"}
RS_ALGS = {"RS256": "sha256", "RS384": "sha384", "RS512": "sha512"}
ALLOWED_ALGS = frozenset(HS_ALGS) | frozenset(RS_ALGS)
MIN_RSA_BITS = 2048
MAX_TOKEN_BYTES = 8192
MAX_LEEWAY = 300
JWKS_MIN_REFRESH_SECONDS = 60
JWKS_MAX_STALE_SECONDS = 86_400        # last good JWKS kept at most this long while the URL fails
JWKS_FETCH_WAIT_SECONDS = 15           # a request with no key at all waits at most this long for the running JWKS fetch
# DER DigestInfo prefixes (RFC 8017 §9.2, note 1)
DIGEST_INFO = {
    "sha256": bytes.fromhex("3031300d060960864801650304020105000420"),
    "sha384": bytes.fromhex("3041300d060960864801650304020205000430"),
    "sha512": bytes.fromhex("3051300d060960864801650304020305000440"),
}
RSA_OID = bytes.fromhex("06092a864886f70d010101")          # 1.2.840.113549.1.1.1 rsaEncryption
_B64URL = re.compile(r"^[A-Za-z0-9_-]*$")


class JwtError(Exception):
    """A refused token. ``reason`` is a short code safe to log and to return (never token content)."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


class KeyConfigError(ValueError):
    """An unusable key or configuration (startup error)."""


# --- encoding helpers -----------------------------------------------------------------------------------------------

def b64url_decode(s: str) -> bytes:
    if not isinstance(s, str) or not _B64URL.match(s) or len(s) % 4 == 1:
        raise ValueError("not base64url")
    try:
        out = base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))
    except (binascii.Error, ValueError):
        raise ValueError("not base64url") from None
    if b64url_encode(out) != s:         # audit INFO: non-zero unused tail bits = another spelling of the same bytes: refused
        raise ValueError("not canonical base64url")
    return out


def b64url_encode(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode("ascii")


def _no_duplicates(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError("duplicate key")
        out[k] = v
    return out


def _bad_constant(_):
    raise ValueError("non-finite number")


def strict_json(raw: bytes) -> object:
    return json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicates, parse_constant=_bad_constant)


# --- RSA keys ----------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class RsaKey:
    n: int
    e: int
    kid: str | None = None
    alg: str | None = None          # JWK "alg": when present, the token's alg must equal it

    def __post_init__(self):
        if self.n.bit_length() < MIN_RSA_BITS:
            raise KeyConfigError(f"RSA key smaller than {MIN_RSA_BITS} bits")
        if self.e < 3 or self.e % 2 == 0 or self.e >= self.n:
            raise KeyConfigError("invalid RSA public exponent")


def _der_read(buf: bytes, pos: int, tag: int) -> tuple[bytes, int]:
    if pos >= len(buf) or buf[pos] != tag:
        raise KeyConfigError("unexpected DER structure")
    pos += 1
    if pos >= len(buf):
        raise KeyConfigError("truncated DER")
    first = buf[pos]
    pos += 1
    if first < 0x80:
        length = first
    else:
        nbytes = first & 0x7F
        if nbytes == 0 or nbytes > 4 or pos + nbytes > len(buf):
            raise KeyConfigError("bad DER length")
        length = int.from_bytes(buf[pos:pos + nbytes], "big")
        pos += nbytes
    if pos + length > len(buf):
        raise KeyConfigError("truncated DER")
    return buf[pos:pos + length], pos + length


def _rsa_public_key_der(der: bytes) -> tuple[int, int]:
    """RSAPublicKey ::= SEQUENCE { modulus INTEGER, publicExponent INTEGER } (PKCS#1)."""
    seq, end = _der_read(der, 0, 0x30)
    if end != len(der):
        raise KeyConfigError("trailing data after RSAPublicKey")
    n_raw, p = _der_read(seq, 0, 0x02)
    e_raw, p = _der_read(seq, p, 0x02)
    if p != len(seq):
        raise KeyConfigError("unexpected data in RSAPublicKey")
    return int.from_bytes(n_raw, "big"), int.from_bytes(e_raw, "big")


def rsa_key_from_pem(pem: str) -> RsaKey:
    """``-----BEGIN PUBLIC KEY-----`` (SubjectPublicKeyInfo, rsaEncryption) or ``-----BEGIN RSA PUBLIC KEY-----`` (PKCS#1)."""
    m = re.search(r"-----BEGIN (RSA )?PUBLIC KEY-----(.*?)-----END (RSA )?PUBLIC KEY-----", pem or "", re.S)
    if m is None or bool(m.group(1)) != bool(m.group(3)):
        raise KeyConfigError("not a PEM RSA public key (PRIVATE keys are never accepted)")
    try:
        der = base64.b64decode("".join(m.group(2).split()), validate=True)
    except (binascii.Error, ValueError):
        raise KeyConfigError("PEM body is not base64") from None
    if m.group(1):
        n, e = _rsa_public_key_der(der)
        return RsaKey(n, e)
    spki, end = _der_read(der, 0, 0x30)
    if end != len(der):
        raise KeyConfigError("trailing data after SubjectPublicKeyInfo")
    algo, p = _der_read(spki, 0, 0x30)
    if not algo.startswith(RSA_OID):
        raise KeyConfigError("not an RSA public key")
    bits, p = _der_read(spki, p, 0x03)
    if p != len(spki) or not bits or bits[0] != 0:
        raise KeyConfigError("bad BIT STRING")
    n, e = _rsa_public_key_der(bits[1:])
    return RsaKey(n, e)


def rsa_keys_from_jwks(doc: object) -> list[RsaKey]:
    """The usable RSA signing keys of a JWKS document (``kty`` RSA, ``use`` absent or ``sig``); others are skipped."""
    if not isinstance(doc, dict) or not isinstance(doc.get("keys"), list):
        raise KeyConfigError("JWKS document without a 'keys' list")
    out = []
    for k in doc["keys"]:
        if not isinstance(k, dict) or k.get("kty") != "RSA" or k.get("use", "sig") != "sig":
            continue
        alg = k.get("alg")
        if alg is not None and alg not in RS_ALGS:
            continue
        try:
            n = int.from_bytes(b64url_decode(k["n"]), "big")
            e = int.from_bytes(b64url_decode(k["e"]), "big")
            out.append(RsaKey(n, e, kid=k.get("kid") if isinstance(k.get("kid"), str) else None, alg=alg))
        except (KeyError, ValueError, KeyConfigError):
            continue          # a key we cannot use is skipped (not fatal: the JWKS may carry other key types)
    return out


def rsa_pkcs1v15_verify(key: RsaKey, message: bytes, signature: bytes, hash_name: str) -> bool:
    k = (key.n.bit_length() + 7) // 8
    if len(signature) != k:
        return False
    s = int.from_bytes(signature, "big")
    if s >= key.n:
        return False
    em = pow(s, key.e, key.n).to_bytes(k, "big")
    t = DIGEST_INFO[hash_name] + hashlib.new(hash_name, message).digest()
    if k < len(t) + 11:
        return False
    expected = b"\x00\x01" + b"\xff" * (k - len(t) - 3) + b"\x00" + t
    return hmac.compare_digest(em, expected)


# --- the verifier ------------------------------------------------------------------------------------------------------

@dataclass
class JwtVerifier:
    issuer: str
    audience: str
    algorithms: frozenset[str]
    account_claim: str = "sub"
    hs_secret: bytes | None = None
    rsa_keys: list[RsaKey] = field(default_factory=list)
    jwks_fetch: Callable[[], object] | None = None      # returns the JWKS document (None: no JWKS)
    jwks_cache_seconds: int = 300
    leeway: int = 30
    max_lifetime: int = 86_400
    clock: Callable[[], float] = time.time
    _jwks_keys: list[RsaKey] = field(default_factory=list, init=False, repr=False)
    _jwks_at: float = field(default=float("-inf"), init=False, repr=False)
    _jwks_ok_at: float = field(default=float("-inf"), init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _fetch_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self):
        algs = frozenset(self.algorithms)
        if not algs:
            raise KeyConfigError("no algorithm allowed")
        bad = algs - ALLOWED_ALGS
        if bad:
            raise KeyConfigError(f"algorithm(s) not supported: {sorted(bad)} (allowed: {sorted(ALLOWED_ALGS)}; 'none' never)")
        if algs & set(HS_ALGS) and algs & set(RS_ALGS):
            raise KeyConfigError("HS* and RS* cannot be allowed together (key confusion)")
        if algs & set(HS_ALGS):
            need = max(hashlib.new(HS_ALGS[a]).digest_size for a in algs)       # RFC 7518 §3.2: key >= hash size
            if not self.hs_secret or len(self.hs_secret) < need:
                raise KeyConfigError(f"HS* needs a secret of at least {need} bytes")
        elif not self.rsa_keys and self.jwks_fetch is None:
            raise KeyConfigError("RS* needs a public key (PEM) or a JWKS URL")
        if not self.issuer or not self.audience or not self.account_claim:
            raise KeyConfigError("issuer, audience and account claim are required")
        if not 0 <= self.leeway <= MAX_LEEWAY:
            raise KeyConfigError(f"leeway must be 0..{MAX_LEEWAY} s")
        if self.max_lifetime <= 0:
            raise KeyConfigError("max lifetime must be positive")
        if self.jwks_fetch is not None and not JWKS_MIN_REFRESH_SECONDS <= self.jwks_cache_seconds <= JWKS_MAX_STALE_SECONDS:
            raise KeyConfigError(f"JWKS cache must be {JWKS_MIN_REFRESH_SECONDS}..{JWKS_MAX_STALE_SECONDS} s (audit L6: 0 would "
                                 "fetch the JWKS on every verification)")
        self.algorithms = algs

    # keys
    def _jwks(self, refresh: bool) -> list[RsaKey]:
        """The JWKS keys: cached ``jwks_cache_seconds``; an unknown ``kid`` refreshes at most once per 60 s. A failed fetch
        keeps the keys of the last SUCCESSFUL fetch for at most ``JWKS_MAX_STALE_SECONDS`` (retried every 60 s); with no
        good fetch at all there is no key and every RS token is refused (fail closed).

        Audit L6: the network fetch runs OUTSIDE the state lock and only one thread fetches at a time. While it runs, other
        requests keep verifying with the current keys; only a request that has no key at all yet (cold start) waits for the
        fetch, at most ``JWKS_FETCH_WAIT_SECONDS``."""
        if self.jwks_fetch is None:
            return []
        now = self.clock()
        with self._lock:
            stale = now - self._jwks_at >= self.jwks_cache_seconds
            may_refresh = now - self._jwks_at >= JWKS_MIN_REFRESH_SECONDS
            keys = list(self._jwks_keys)
        if not (stale or (refresh and may_refresh)):
            return keys
        if not self._fetch_lock.acquire(blocking=not keys, timeout=JWKS_FETCH_WAIT_SECONDS if not keys else -1):
            return keys                    # another thread is fetching: use the keys we have (or none, fail closed)
        try:
            with self._lock:               # re-check: the fetch we waited for may have just refreshed the keys
                if self.clock() - self._jwks_at < min(self.jwks_cache_seconds, JWKS_MIN_REFRESH_SECONDS):
                    return list(self._jwks_keys)
            try:
                fresh, ok = rsa_keys_from_jwks(self.jwks_fetch()), True
            except Exception:              # network / document error: retry in 60 s, old keys only within the bound
                fresh, ok = None, False
            with self._lock:
                if ok:
                    self._jwks_keys, self._jwks_at, self._jwks_ok_at = fresh, now, now
                else:
                    self._jwks_at = now - self.jwks_cache_seconds + JWKS_MIN_REFRESH_SECONDS
                    if now - self._jwks_ok_at > JWKS_MAX_STALE_SECONDS:
                        self._jwks_keys = []
                return list(self._jwks_keys)
        finally:
            self._fetch_lock.release()

    def _rsa_candidates(self, kid: str | None, alg: str) -> list[RsaKey]:
        def pick(keys):
            if kid is not None:     # the key with that kid; else an unlabelled key (a PEM from the configuration has none)
                return [k for k in keys if k.kid == kid] or [k for k in keys if k.kid is None]
            return keys if len(keys) == 1 else []
        found = pick(self.rsa_keys) or pick(self._jwks(False))
        if not found and self.jwks_fetch is not None and kid is not None:
            found = pick(self._jwks(True))
        return [k for k in found if k.alg in (None, alg)]

    # token
    def verify(self, token: str) -> dict:
        if not isinstance(token, str) or not token or len(token) > MAX_TOKEN_BYTES or not token.isascii():
            raise JwtError("malformed", "Malformed token.")
        parts = token.split(".")
        if len(parts) != 3 or not all(parts):
            raise JwtError("malformed", "Malformed token.")
        try:
            header = strict_json(b64url_decode(parts[0]))
            signature = b64url_decode(parts[2])
        except (ValueError, UnicodeDecodeError):
            raise JwtError("malformed", "Malformed token.") from None
        if not isinstance(header, dict):
            raise JwtError("malformed", "Malformed token.")
        alg = header.get("alg")
        if not isinstance(alg, str) or alg not in self.algorithms:
            raise JwtError("algorithm", "Token algorithm not allowed.")
        if "crit" in header:
            raise JwtError("crit", "Token uses unsupported critical header parameters.")
        signing_input = f"{parts[0]}.{parts[1]}".encode("ascii")
        if alg in HS_ALGS:
            expected = hmac.new(self.hs_secret, signing_input, HS_ALGS[alg]).digest()
            ok = hmac.compare_digest(expected, signature)
        else:
            kid = header.get("kid")
            kid = kid if isinstance(kid, str) else None
            keys = self._rsa_candidates(kid, alg)
            if not keys:
                raise JwtError("unknown_key", "No configured key matches the token.")
            ok = any(rsa_pkcs1v15_verify(k, signing_input, signature, RS_ALGS[alg]) for k in keys)
        if not ok:
            raise JwtError("signature", "Invalid token signature.")
        try:
            claims = strict_json(b64url_decode(parts[1]))
        except (ValueError, UnicodeDecodeError):
            raise JwtError("malformed", "Malformed token.") from None
        if not isinstance(claims, dict):
            raise JwtError("malformed", "Malformed token.")
        self._check_claims(claims)
        return claims

    @staticmethod
    def _num(claims: dict, name: str) -> float | None:
        v = claims.get(name)
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise JwtError("claims", f"Claim '{name}' is not a number.")
        try:                    # audit L1: 10**400 overflows float(); 1e400 parses to inf - both a refused token, never a 500
            f = float(v)
        except (OverflowError, ValueError):
            raise JwtError("claims", f"Claim '{name}' is not a usable number.") from None
        if not math.isfinite(f):
            raise JwtError("claims", f"Claim '{name}' is not a usable number.")
        return f

    def _check_claims(self, claims: dict) -> None:
        now = self.clock()
        exp = self._num(claims, "exp")
        if exp is None:
            raise JwtError("claims", "Token without 'exp'.")
        if now > exp + self.leeway:
            raise JwtError("expired", "Token expired.")
        if exp - now > self.max_lifetime + self.leeway:
            raise JwtError("lifetime", "Token lifetime longer than allowed.")
        nbf = self._num(claims, "nbf")
        if nbf is not None and now + self.leeway < nbf:
            raise JwtError("not_yet_valid", "Token not yet valid.")
        iat = self._num(claims, "iat")
        if iat is not None and iat > now + self.leeway:
            raise JwtError("not_yet_valid", "Token issued in the future.")
        if claims.get("iss") != self.issuer:
            raise JwtError("issuer", "Token issuer not accepted.")
        aud = claims.get("aud")
        if not (aud == self.audience or (isinstance(aud, list) and self.audience in aud)):
            raise JwtError("audience", "Token audience not accepted.")
        acct = claims.get(self.account_claim)
        if not isinstance(acct, str) or not 1 <= len(acct) <= 200 or not acct.isprintable() or acct != acct.strip():
            raise JwtError("account", "Token without a valid account claim.")
