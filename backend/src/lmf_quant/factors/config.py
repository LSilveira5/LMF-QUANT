"""Factor definitions and scoring configuration (characteristic-based factors).

A factor is a point-in-time characteristic per asset and date, oriented so that HIGHER = more
exposure to the premium the factor names (e.g. low_volatility = minus volatility). Built-ins
are computed from stored prices, volumes and dividends, or from imported point-in-time
attributes; nothing is estimated when the inputs are missing (the asset has no score).

| factor          | characteristic (universe/engine.Panels criterion)      | orientation | data          |
|-----------------|---------------------------------------------------------|-------------|---------------|
| momentum        | return t-window .. t-skip (252 / 21)                    | +           | prices        |
| reversal        | return over the last window (21)                        | -           | prices        |
| low_volatility  | annualized volatility (252)                             | -           | prices        |
| illiquidity     | Amihud |r| / financial volume (252)                     | +           | prices+volume |
| carry           | trailing dividend yield (252)                           | +           | dividends     |
| size            | log market cap                                          | -           | attributes    |
| value           | book-to-market                                          | +           | attributes    |
| quality         | ROE                                                     | +           | attributes    |
| attribute:<x>   | any numeric point-in-time attribute                     | configurable| attributes    |
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# name -> (criterion, default window, default skip, orientation, transform)
BUILTIN: dict[str, tuple[str, int | None, int, int, str]] = {
    "momentum": ("momentum", 252, 21, 1, "none"),
    "reversal": ("momentum", 21, 0, -1, "none"),
    "low_volatility": ("volatility", 252, 0, -1, "none"),
    "illiquidity": ("illiquidity", 252, 0, 1, "none"),
    "carry": ("dividend_yield", 252, 0, 1, "none"),
    "size": ("market_cap", None, 0, -1, "log"),
    "value": ("book_to_market", None, 0, 1, "none"),
    "quality": ("roe", None, 0, 1, "none"),
}
WINDOWED_BUILTINS = {k for k, v in BUILTIN.items() if v[1] is not None}


class FactorSpec(BaseModel):
    """One factor of a score. ``name`` is a built-in or ``attribute:<name>``."""

    model_config = ConfigDict(extra="forbid")
    name: str = Field(..., min_length=1, max_length=60)
    window: int | None = Field(None, ge=2, le=2520, description="overrides the built-in window (bars)")
    skip: int | None = Field(None, ge=0, le=252, description="momentum only: most recent bars left out")
    orientation: Literal[1, -1] | None = Field(None, description="+1 higher = more exposure; required for attributes")
    transform: Literal["none", "log"] | None = None
    weight: float = Field(1.0, gt=0, le=100)

    @model_validator(mode="after")
    def _resolve(self):
        self.name = self.name.strip().lower()
        if self.name.startswith("attribute:"):
            attr = self.name.split(":", 1)[1]
            if not attr:
                raise ValueError("attribute factor needs a name: attribute:<name>")
            if self.orientation is None:
                raise ValueError(f"{self.name}: state the orientation (+1 or -1) explicitly")
            if self.window is not None or self.skip is not None:
                raise ValueError(f"{self.name}: window / skip do not apply to attributes")
            self.transform = self.transform or "none"
            return self
        if self.name not in BUILTIN:
            raise ValueError(f"unknown factor '{self.name}'; built-ins: {sorted(BUILTIN)} or attribute:<name>")
        criterion, window, skip, orientation, transform = BUILTIN[self.name]
        if window is None and self.window is not None:
            raise ValueError(f"{self.name}: window does not apply")
        if criterion != "momentum" and self.skip:
            raise ValueError(f"{self.name}: skip applies to momentum-type factors only")
        # resolved values are written back, so the recorded configuration is complete
        self.window = self.window if self.window is not None else window
        self.skip = self.skip if self.skip is not None else skip
        self.orientation = self.orientation if self.orientation is not None else orientation
        self.transform = self.transform or transform
        if criterion == "momentum" and self.skip >= self.window:
            raise ValueError(f"{self.name}: skip must be smaller than window")
        return self

    @property
    def criterion(self) -> str:
        return self.name.split(":", 1)[1] if self.name.startswith("attribute:") else BUILTIN[self.name][0]

    @property
    def panel_key(self) -> tuple[str, int | None, int]:
        c = self.criterion
        return (c, self.window if not self.name.startswith("attribute:") and BUILTIN[self.name][1] else None,
                self.skip or 0)


class ScoreConfig(BaseModel):
    """How factor characteristics become one cross-sectional score per asset and date."""

    model_config = ConfigDict(extra="forbid")
    factors: list[FactorSpec] = Field(..., min_length=1, max_length=10)
    winsorize: float | None = Field(0.01, ge=0, lt=0.5, description="clip each tail at this quantile; None = off")
    standardize: Literal["zscore", "rank"] = Field("zscore", description="rank = z-score of the ranks")
    neutralize_groups: str | None = Field(None, max_length=40, description="categorical attribute, e.g. sector")
    neutralize_against: list[str] = Field(default_factory=list, max_length=5,
                                          description="built-in factors regressed out (e.g. size)")
    missing: Literal["require_all", "available"] = Field(
        "require_all", description="require_all: no score without every factor; available: weights renormalized")
    min_assets: int = Field(5, ge=3, le=1000, description="fewer scored assets on a date -> no score that date")

    @model_validator(mode="after")
    def _check(self):
        names = [f.name for f in self.factors]
        if len(set(names)) != len(names):
            raise ValueError("a factor appears twice in the score")
        self.neutralize_against = [x.strip().lower() for x in self.neutralize_against]
        for x in self.neutralize_against:
            if x not in BUILTIN:
                raise ValueError(f"neutralize_against: unknown built-in factor '{x}'")
            if x in names:
                raise ValueError(f"cannot neutralize the score against its own factor '{x}'")
        if self.neutralize_groups:
            self.neutralize_groups = self.neutralize_groups.strip().lower()
        return self

    def max_window(self) -> int:
        specs = self.factors + [FactorSpec(name=x) for x in self.neutralize_against]
        return max((f.window or 0) for f in specs)
