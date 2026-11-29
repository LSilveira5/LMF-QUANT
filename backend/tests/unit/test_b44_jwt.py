"""B4.4 U6: bearer-token verification (api/jwt_verify.py), no database.

External references (not produced by this code):
* RFC 7515 Appendix A.1 - the HS256 example JWS (key, header, payload, signature as published in the RFC);
* tests/fixtures/jwt/openssl_rsa.json - RS256/384/512 tokens SIGNED BY OPENSSL 3.5 with a throwaway key (private key not kept),
  plus the public key as SPKI and PKCS#1 PEM and a 1024-bit key; OpenSSL verified its own RS256 signature when it was made.
Everything else is an attack / edge case on tokens made by tests/jwt_tools.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lmf_quant.api.jwt_verify import (
    JwtError,
    JwtVerifier,
    KeyConfigError,
    RsaKey,
    b64url_decode,
    rsa_key_from_pem,
    rsa_keys_from_jwks,
)
from tests import jwt_tools as jt

NOW = 1_999_999_000
OSSL = json.loads((Path(__file__).resolve().parents[1] / "fixtures" / "jwt" / "openssl_rsa.json").read_text())
SECRET = b"s" * 32
ISS, AUD = "https://issuer.example", "lmf-api"
N, E, D = jt.rsa_keypair(4401)
N2, E2, D2 = jt.rsa_keypair(4402)


def claims(**kw):
    base = {"iss": ISS, "aud": AUD, "sub": "acct-a", "exp": NOW + 600, "iat": NOW - 10}
    base.update(kw)
    return {k: v for k, v in base.items() if v is not ...}


def hs(**kw):
    return JwtVerifier(issuer=ISS, audience=AUD, algorithms=frozenset({"HS256"}), hs_secret=SECRET, clock=lambda: NOW, **kw)


def rs(keys=None, **kw):
    return JwtVerifier(issuer=ISS, audience=AUD, algorithms=frozenset({"RS256", "RS384", "RS512"}),
                       rsa_keys=[RsaKey(N, E)] if keys is None else keys, clock=lambda: NOW, **kw)


def reason(verifier, token):
    with pytest.raises(JwtError) as exc:
        verifier.verify(token)
    return exc.value.reason


# --- external vectors -------------------------------------------------------------------------------------------------

def test_rfc7515_a1_hs256_example_verifies():
    key = b64url_decode("AyM1SysPpbyDfgZld3umj1qzKObwVMkoqQ-EstJQLr_T-1qS0gZH75aKtMN3Yj0iPS4hcgUuTwjAzZr1Z9CAow")
    token = ("eyJ0eXAiOiJKV1QiLA0KICJhbGciOiJIUzI1NiJ9"
             ".eyJpc3MiOiJqb2UiLA0KICJleHAiOjEzMDA4MTkzODAsDQogImh0dHA6Ly9leGFtcGxlLmNvbS9pc19yb290Ijp0cnVlfQ"
             ".dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk")
    v = JwtVerifier(issuer="joe", audience="none-in-the-example", algorithms=frozenset({"HS256"}), hs_secret=key,
                    clock=lambda: 1300819000)
    # the signature verifies and the claims are reached: the example has no "aud", so the audience check is what refuses
    assert reason(v, token) == "audience"
    assert reason(v, token[:-2] + ("AA" if not token.endswith("AA") else "BB")) == "signature"


@pytest.mark.parametrize("alg", ["RS256", "RS384", "RS512"])
@pytest.mark.parametrize("pem", ["public_key_spki_pem", "public_key_pkcs1_pem"])
def test_openssl_signed_tokens_verify(alg, pem):
    key = rsa_key_from_pem(OSSL[pem])
    v = JwtVerifier(issuer=ISS, audience=AUD, algorithms=frozenset({alg}), rsa_keys=[key], clock=lambda: 1999999000)
    assert v.verify(OSSL["tokens"][alg])["sub"] == "acct-openssl"
    h, p, s = OSSL["tokens"][alg].split(".")
    tampered = h + "." + jt._seg({**OSSL["claims"], "sub": "acct-evil"}) + "." + s
    assert reason(v, tampered) == "signature"


def test_openssl_1024_bit_key_is_refused():
    with pytest.raises(KeyConfigError, match="2048"):
        rsa_key_from_pem(OSSL["public_key_1024_pem"])


def test_private_key_pem_is_never_accepted():
    with pytest.raises(KeyConfigError):
        rsa_key_from_pem("-----BEGIN PRIVATE KEY-----\nMIIB\n-----END PRIVATE KEY-----")


def test_test_signer_agrees_with_openssl_key_parsing():
    n, e = rsa_key_from_pem(OSSL["public_key_spki_pem"]).n, rsa_key_from_pem(OSSL["public_key_pkcs1_pem"]).e
    assert n == rsa_key_from_pem(OSSL["public_key_pkcs1_pem"]).n and e == 65537
    assert rs().verify(jt.sign_rs(claims(), N, D))["sub"] == "acct-a"


# --- claims ------------------------------------------------------------------------------------------------------------

def test_valid_hs_token():
    assert hs().verify(jt.sign_hs(claims(), SECRET))["sub"] == "acct-a"


@pytest.mark.parametrize("kw,expected", [
    ({"exp": NOW - 31}, "expired"),
    ({"exp": ...}, "claims"),
    ({"exp": "2000000000"}, "claims"),
    ({"exp": True}, "claims"),
    ({"exp": NOW + 86_400 + 31}, "lifetime"),
    ({"nbf": NOW + 31}, "not_yet_valid"),
    ({"iat": NOW + 31}, "not_yet_valid"),
    ({"iss": "https://evil.example"}, "issuer"),
    ({"iss": ...}, "issuer"),
    ({"aud": "other"}, "audience"),
    ({"aud": ["other", "x"]}, "audience"),
    ({"aud": ...}, "audience"),
    ({"sub": ...}, "account"),
    ({"sub": 42}, "account"),
    ({"sub": ""}, "account"),
    ({"sub": "x" * 201}, "account"),
    ({"sub": " acct-a"}, "account"),
    ({"sub": "acct\u0000a"}, "account"),
])
def test_claims_are_enforced(kw, expected):
    assert reason(hs(), jt.sign_hs(claims(**kw), SECRET)) == expected


def test_leeway_is_bounded_and_applied():
    assert hs().verify(jt.sign_hs(claims(exp=NOW - 29), SECRET))            # inside the 30 s skew
    assert hs().verify(jt.sign_hs(claims(nbf=NOW + 29), SECRET))
    assert reason(hs(leeway=0), jt.sign_hs(claims(exp=NOW - 1), SECRET)) == "expired"
    with pytest.raises(KeyConfigError):
        hs(leeway=301)


def test_audience_list_and_custom_account_claim():
    assert hs().verify(jt.sign_hs(claims(aud=["x", AUD]), SECRET))
    v = hs(account_claim="uid")
    assert v.verify(jt.sign_hs(claims(uid="u-1"), SECRET))["uid"] == "u-1"
    assert reason(v, jt.sign_hs(claims(), SECRET)) == "account"


# --- algorithm and key attacks -----------------------------------------------------------------------------------------

def test_alg_none_is_refused():
    unsigned = jt._seg({"alg": "none", "typ": "JWT"}) + "." + jt._seg(claims()) + "."
    assert reason(hs(), unsigned) == "malformed"                          # empty signature part
    assert reason(hs(), unsigned + "eA") == "algorithm"
    for spelled in ("None", "NONE", "nOnE"):
        assert reason(hs(), jt._seg({"alg": spelled}) + "." + jt._seg(claims()) + ".eA") == "algorithm"


def test_none_and_unknown_algorithms_cannot_be_configured():
    for algs in ({"none"}, {"ES256"}, {"HS256", "RS256"}, set()):
        with pytest.raises(KeyConfigError):
            JwtVerifier(issuer=ISS, audience=AUD, algorithms=frozenset(algs), hs_secret=SECRET, rsa_keys=[RsaKey(N, E)])


def test_key_confusion_hs256_signed_with_the_public_key_is_refused():
    pem_like = N.to_bytes(256, "big")                                     # the public modulus used as an HMAC secret
    assert reason(rs(), jt.sign_hs(claims(), pem_like)) == "algorithm"


def test_wrong_key_and_tampering():
    assert reason(rs(), jt.sign_rs(claims(), N2, D2)) == "signature"
    assert reason(hs(), jt.sign_hs(claims(), b"t" * 32)) == "signature"
    tok = jt.sign_rs(claims(), N, D)
    h, p, s = tok.split(".")
    assert reason(rs(), f"{h}.{jt._seg(claims(sub='acct-b'))}.{s}") == "signature"
    assert reason(rs(), f"{h}.{p}.{s[:-4]}") in {"signature", "malformed"}  # truncated (length != k, or a non-canonical tail)


def test_alg_header_must_match_an_allowed_algorithm():
    tok = jt.sign_rs(claims(), N, D, alg="RS512")
    only256 = JwtVerifier(issuer=ISS, audience=AUD, algorithms=frozenset({"RS256"}), rsa_keys=[RsaKey(N, E)], clock=lambda: NOW)
    assert reason(only256, tok) == "algorithm"
    assert rs().verify(tok)


def test_header_crit_and_injected_keys():
    assert reason(hs(), jt.sign_hs(claims(), SECRET, header={"crit": ["exp"]})) == "crit"
    # a jwk / jku in the header is ignored: the token is still checked against the configured key only
    evil = jt.sign_rs(claims(), N2, D2, header={"jwk": jt.jwk(N2, E2), "jku": "https://evil.example/jwks"})
    assert reason(rs(), evil) == "signature"


@pytest.mark.parametrize("token", [
    "", "a.b", "a.b.c.d", "..", "a..c", "!!!.e30.eA", "eyJ.e30.eA",
    jt._seg([1, 2]) + ".e30.eA",                                           # header not an object
    "x" * 9000,
])
def test_malformed_tokens(token):
    assert reason(hs(), token) in {"malformed", "algorithm"}


def test_duplicate_keys_and_non_finite_numbers_are_refused():
    dup_header = '{"alg":"HS256","alg":"none"}'
    assert reason(hs(), jt.raw_token(dup_header, json.dumps(claims()))) == "malformed"
    good_header = '{"alg":"HS256","typ":"JWT"}'
    dup_payload = json.dumps(claims())[:-1] + ',"sub":"acct-b"}'
    assert reason(hs(), jt.sign_hs_raw(good_header, dup_payload, SECRET)) == "malformed"
    nan_payload = json.dumps(claims())[:-1] + ',"x":NaN}'
    assert reason(hs(), jt.sign_hs_raw(good_header, nan_payload, SECRET)) == "malformed"


def test_padding_and_non_url_alphabet_are_refused():
    tok = jt.sign_hs(claims(), SECRET)
    h, p, s = tok.split(".")
    assert reason(hs(), f"{h}=.{p}.{s}") == "malformed"
    assert reason(hs(), f"{h}.{p}.{s.replace('-', '+').replace('_', '/')}x+/") in {"malformed", "signature"}


def test_hs_secret_length_per_algorithm():
    with pytest.raises(KeyConfigError):
        JwtVerifier(issuer=ISS, audience=AUD, algorithms=frozenset({"HS256"}), hs_secret=b"x" * 31)
    with pytest.raises(KeyConfigError):
        JwtVerifier(issuer=ISS, audience=AUD, algorithms=frozenset({"HS512"}), hs_secret=b"x" * 32)
    JwtVerifier(issuer=ISS, audience=AUD, algorithms=frozenset({"HS512"}), hs_secret=b"x" * 64)


# --- JWKS --------------------------------------------------------------------------------------------------------------

class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


def test_jwks_kid_selection_refresh_rate_limit_and_failure_keeps_last_good_keys():
    docs = [{"keys": [jt.jwk(N, E, kid="k1")]}]
    calls = []

    def fetch():
        calls.append(1)
        doc = docs[-1]
        if isinstance(doc, Exception):
            raise doc
        return doc

    clk = Clock(NOW)
    v = JwtVerifier(issuer=ISS, audience=AUD, algorithms=frozenset({"RS256"}), jwks_fetch=fetch, clock=clk)
    t1 = jt.sign_rs(claims(), N, D, header={"kid": "k1"})
    assert v.verify(t1) and len(calls) == 1
    assert v.verify(t1) and len(calls) == 1                                   # cached
    t2 = jt.sign_rs(claims(), N2, D2, header={"kid": "k2"})
    assert reason(v, t2) == "unknown_key" and len(calls) == 1                # refresh rate limit (< 60 s since the fetch)
    docs.append({"keys": [jt.jwk(N, E, kid="k1"), jt.jwk(N2, E2, kid="k2")]})
    clk.t += 61
    assert v.verify(t2) and len(calls) == 2                                   # unknown kid -> one refresh
    docs.append(RuntimeError("JWKS down"))
    clk.t += 301
    assert v.verify(t1) and len(calls) == 3                                   # failed refresh keeps the last good keys
    clk.t += 86_401
    assert reason(v, t1) == "unknown_key"                                     # ... but not beyond the bound


def test_jwks_without_any_good_fetch_refuses_everything():
    def fetch():
        raise RuntimeError("down")
    v = JwtVerifier(issuer=ISS, audience=AUD, algorithms=frozenset({"RS256"}), jwks_fetch=fetch, clock=lambda: NOW)
    assert reason(v, jt.sign_rs(claims(), N, D, header={"kid": "k1"})) == "unknown_key"


def test_jwks_skips_unusable_keys_and_token_without_kid_needs_a_single_key():
    doc = {"keys": [{"kty": "EC", "crv": "P-256", "x": "a", "y": "b"}, jt.jwk(N, E, kid="enc", use="enc"),
                    jt.jwk(N, E, kid="k1", alg="RS256"), {"kty": "RSA", "n": "!!", "e": "AQAB"}]}
    keys = rsa_keys_from_jwks(doc)
    assert [k.kid for k in keys] == ["k1"]
    v = rs(keys=keys)
    assert v.verify(jt.sign_rs(claims(), N, D))                               # one key: no kid needed
    assert reason(v, jt.sign_rs(claims(), N, D, alg="RS384", header={"kid": "k1"})) == "unknown_key"   # JWK alg pins RS256
    two = rs(keys=[RsaKey(N, E, kid="a"), RsaKey(N2, E2, kid="b")])
    assert reason(two, jt.sign_rs(claims(), N, D)) == "unknown_key"           # several keys: a kid is required


# --- audit fixes (B4.4 audit report: L1, L6, INFO) -------------------------------------------------------------------

@pytest.mark.parametrize("payload_tail", [f'"exp":{10 ** 400}', '"exp":1e400', '"exp":-1e400', f'"nbf":{10 ** 400}',
                                          f'"iat":-{10 ** 400}', '"nbf":1e999'])
def test_l1_huge_or_non_finite_times_are_refused_tokens(payload_tail):
    base = {"iss": ISS, "aud": AUD, "sub": "acct-a"}
    if not payload_tail.startswith('"exp"'):
        base["exp"] = NOW + 60
    text = json.dumps(base)[:-1] + "," + payload_tail + "}"
    assert reason(hs(), jt.sign_hs_raw('{"alg":"HS256","typ":"JWT"}', text, SECRET)) == "claims"


def test_info_non_canonical_base64url_tails_are_refused():
    tok = jt.sign_hs(claims(), SECRET)
    h, p, s = tok.split(".")
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
    i = alphabet.index(s[-1])
    variants = [s[:-1] + alphabet[i ^ k] for k in (1, 2, 3)]            # same bytes, other unused tail bits

    for v in variants:
        assert reason(hs(), f"{h}.{p}.{v}") == "malformed"
    assert hs().verify(tok)


def test_l6_jwks_cache_floor_is_enforced():
    for bad in (0, -5, 59, 86_401):
        with pytest.raises(KeyConfigError, match="JWKS cache"):
            JwtVerifier(issuer=ISS, audience=AUD, algorithms=frozenset({"RS256"}), jwks_fetch=lambda: {"keys": []},
                        jwks_cache_seconds=bad)
    JwtVerifier(issuer=ISS, audience=AUD, algorithms=frozenset({"RS256"}), jwks_fetch=lambda: {"keys": []},
                jwks_cache_seconds=60)


def test_l6_a_slow_jwks_refresh_does_not_block_requests_that_have_keys():
    import threading
    import time as _time

    started, release = threading.Event(), threading.Event()
    calls = []

    def fetch():
        calls.append(1)
        if len(calls) > 1:                          # the refresh hangs (slow JWKS host)
            started.set()
            release.wait(10)
        return {"keys": [jt.jwk(N, E, kid="k1")]}

    clk = Clock(NOW)
    v = JwtVerifier(issuer=ISS, audience=AUD, algorithms=frozenset({"RS256"}), jwks_fetch=fetch, clock=clk)
    t1 = jt.sign_rs(claims(), N, D, header={"kid": "k1"})
    assert v.verify(t1) and len(calls) == 1
    clk.t += 301                                     # cache expired: the next verification refreshes
    bg = threading.Thread(target=lambda: v.verify(t1))
    bg.start()
    assert started.wait(5)
    t0 = _time.monotonic()
    assert v.verify(t1)                              # served with the current keys while the refresh is still running
    assert _time.monotonic() - t0 < 1.0 and len(calls) == 2
    release.set()
    bg.join(5)
