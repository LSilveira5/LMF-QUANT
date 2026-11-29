# Taiwan fixtures (B3.5.6)

Small excerpts of REAL responses of the official TWSE OpenAPI (https://openapi.twse.com.tw/v1, Open Government Data
License v1.0, attribution: Taiwan Stock Exchange), retrieved 2026-10-16 by the research of the gate:

* `STOCK_DAY_ALL.sample.json` - rows of `/exchangeReport/STOCK_DAY_ALL` (trading date 2026-10-14, ROC `1151014`) for a
  few codes, including rows the real file has without prices (`00625K`) or without OHLC (`00682U`); the full file has
  1,381 rows. Response headers of that file: `Last-Modified: Wed, 14 Oct 2026 21:20:44 GMT`, `ETag: "6acff22c-4df52"`.
* `t187ap03_L.sample.json` - rows of `/opendata/t187ap03_L` (listed-company basic data), trimmed to the fields the
  platform reads (the real rows have 33 fields); includes two depositary receipts (industry 91).
* `holidaySchedule.json` - the complete `/holidaySchedule/holidaySchedule` answer for 2026 (27 rows).

No network is used by the tests; nothing here is invented.
