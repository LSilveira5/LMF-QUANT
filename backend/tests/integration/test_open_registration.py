"""v2.0: LMF_OPEN_ASSET_REGISTRATION lets a non-admin account register assets and download prices - and nothing else."""

import pytest

from lmf_quant.api import policy
from tests.integration.test_b44_auth import ADM, B, H, call, jwt_env, world  # noqa: F401

pytestmark = pytest.mark.integration
OPEN = [("POST", "/assets"), ("POST", "/data/ingest")]


def test_only_registration_opens(world, monkeypatch):  # noqa: F811
    c = world["client"]
    assert [k for k, p in policy.ROUTE_POLICIES.items() if str(p) == "admin_or_open"] == OPEN
    for method, path in OPEN:                                   # default: administrators only
        assert call(c, method, path, H(B), json={}).status_code == 403
    monkeypatch.setattr(policy, "registration_open", lambda: True)
    for method, path in OPEN:                                   # open: the account passes the policy (422: empty body)
        assert call(c, method, path, H(B), json={}).status_code == 422
        assert call(c, method, path, json={}).status_code == 401          # still needs an account
    for method, path in (("POST", "/series"), ("POST", "/fixed-income"), ("POST", "/data/import"),
                         ("POST", "/yield-curves/sync"), ("PATCH", "/assets/PETR4")):
        assert call(c, method, path, H(B), json={}).status_code == 403, (method, path)
    assert call(c, "POST", "/assets", H(ADM, admin=True), json={}).status_code == 422
