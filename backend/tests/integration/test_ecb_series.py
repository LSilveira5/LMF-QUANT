"""ECB series through the platform (offline, real ECBProvider code, HTTP replaced by a fake that answers in the
real ``csvdata`` layout of tests/fixtures/ecb/exr_d_usd_eur.csv).

* ingestion never asks for (nor stores) an observation dated today - the EXR fix of day t is published ~16:00 CET
  on t, so it is only ingested from t+1 on;
* the catalogue row keeps the ECB attribution in its metadata;
* a run that read an ECB series replays bit for bit from its dataset snapshot (``obs:<code>``) after the live
  value changed, and the live read sees the change.
"""

from datetime import date
from pathlib import Path

import httpx
import pandas as pd
import pytest
from sqlalchemy import text

from lmf_quant.data.providers.ecb import ATTRIBUTION, ECBProvider
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.data.snapshots import (
    RecordingMarketData,
    SnapshotData,
    SnapshotMarketData,
    frame_hash,
    write_snapshot,
)
from lmf_quant.database.models import DataSeries, SeriesObservation

pytestmark = pytest.mark.integration

FIXTURE = Path(__file__).parents[1] / "fixtures" / "ecb" / "exr_d_usd_eur.csv"
SID = "EXR/D.USD.EUR.SP00.A"
CODE = "ECB:EXR.D.USD.EUR.SP00.A"
# what the fake server "has published": the three real fixture rows plus the 2024-12-27 real value
PUBLISHED = {"2024-12-20": "1.039", "2024-12-23": "1.0393", "2024-12-24": "1.0395", "2024-12-27": "1.0435"}


class FakeECB:
    def __init__(self):
        lines = FIXTURE.read_text(encoding="utf-8").strip().splitlines()
        self.header, self.template = lines[0], lines[1]
        self.calls: list[dict] = []

    def get(self, url, params):
        self.calls.append(dict(params))
        start, end = params["startPeriod"], params["endPeriod"]
        rows = [self.template.replace("2024-12-20,1.039,", f"{d},{v},")
                for d, v in sorted(PUBLISHED.items()) if start <= d <= end]
        body = "\n".join([self.header, *rows]) + "\n" if rows else ""
        return httpx.Response(200, text=body, headers={"content-type": "text/csv"})


@pytest.fixture
def ecb(db_session):
    fake = FakeECB()
    prov = ECBProvider(rate_limit_per_minute=0)
    prov._client._get = fake.get  # noqa: SLF001
    info = prov.series_info(SID)
    db_session.add(DataSeries(code=info.code, provider_code=info.provider, source_id=info.source_id, name=info.name,
                              description=info.description, unit=info.unit, frequency=info.frequency.value,
                              currency=info.currency, country=info.country, category=info.category,
                              publication_lag_days=info.publication_lag_days, notes=info.notes,
                              metadata_=info.extra))
    db_session.flush()
    return db_session, ProviderRegistry([prov]), fake


def test_same_day_fix_is_never_ingested_and_attribution_is_kept(ecb):
    s, registry, fake = ecb
    svc = MarketDataService(s, registry, today=date(2024, 12, 24))
    out = svc.ensure_series(CODE, date(2024, 12, 20), date(2024, 12, 24))
    assert fake.calls[0]["endPeriod"] == "2024-12-23"          # never today: today's fix may not be published yet
    obs = svc.load_series(CODE, date(2024, 12, 20), date(2024, 12, 24), ensure=False)
    assert obs.index.strftime("%Y-%m-%d").tolist() == ["2024-12-20", "2024-12-23"]
    assert obs["value"].tolist() == [1.039, 1.0393] and out["future_dropped"] == 0
    row = svc.data_series(CODE)
    assert row.metadata_["attribution"] == ATTRIBUTION and row.unit == "units_per_eur"
    # next day: the 24th is now in the past and is fetched; holidays (25, 26) stay absent
    later = MarketDataService(s, registry, today=date(2024, 12, 28))
    later.ensure_series(CODE, date(2024, 12, 20), date(2024, 12, 27))
    got = later.load_series(CODE, date(2024, 12, 20), date(2024, 12, 27), ensure=False)
    assert got.index.strftime("%Y-%m-%d").tolist() == ["2024-12-20", "2024-12-23", "2024-12-24", "2024-12-27"]


def test_ecb_series_replays_from_its_snapshot(ecb, tmp_path):
    s, registry, _ = ecb
    MarketDataService(s, registry, today=date(2024, 12, 28)).ensure_series(CODE, date(2024, 12, 20),
                                                                           date(2024, 12, 27))
    rec = RecordingMarketData(s, registry, today=date(2024, 12, 28))
    original = rec.load_series(CODE, date(2024, 12, 20), date(2024, 12, 27), ensure=False)
    snap_id, manifest, _ = write_snapshot(rec.recording, tmp_path)
    items = {i["key"]: i for i in manifest["items"]}
    assert items[f"obs:{CODE}"]["provider"] == "ecb" and items[f"obs:{CODE}"]["source_id"] == SID
    assert items[f"series:{CODE}"]["value"]["metadata"]["attribution"] == ATTRIBUTION

    # the live value changes (an ECB revision)
    s.execute(text("UPDATE series_observations SET value = 1.5 WHERE date = '2024-12-23' AND series_id = "
                   "(SELECT id FROM data_series WHERE code = :c)"), {"c": CODE})
    s.flush()
    s.expire_all()

    replay = SnapshotMarketData(SnapshotData(tmp_path, snap_id)).load_series(CODE, date(2024, 12, 20),
                                                                             date(2024, 12, 27), ensure=False)
    # same content (the platform's frame hash); parquet may store the index at another datetime resolution
    assert frame_hash(replay) == frame_hash(original)
    pd.testing.assert_frame_equal(replay, original, check_index_type=False)
    live = MarketDataService(s, registry, today=date(2024, 12, 28)).load_series(CODE, date(2024, 12, 20),
                                                                               date(2024, 12, 27), ensure=False)
    assert live.loc["2024-12-23", "value"] == 1.5 and original.loc["2024-12-23", "value"] == 1.0393
    assert s.query(SeriesObservation).count() >= 4
