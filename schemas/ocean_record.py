from dataclasses import dataclass, field, asdict
from typing import Optional
from datetime import datetime, timezone
import json


@dataclass
class Location:
    lat: float
    lon: float
    depth_m: Optional[float] = None


@dataclass
class Measurements:
    temperature_c: Optional[float] = None
    salinity_psu: Optional[float] = None
    ssh_m: Optional[float] = None
    dissolved_oxygen_umol_kg: Optional[float] = None
    chlorophyll_ug_l: Optional[float] = None
    pressure_dbar: Optional[float] = None
    current_u_ms: Optional[float] = None
    current_v_ms: Optional[float] = None
    nitrate_umol_l: Optional[float] = None
    ph: Optional[float] = None


VALID_SOURCES = {"argo", "calcofi", "hycom", "spray", "cce"}


@dataclass
class OceanRecord:
    source: str                              # argo | calcofi | hycom | spray | cce
    timestamp: str                           # ISO8601 observation time
    location: Location
    measurements: Measurements
    ingested_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    quality_flags: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.source not in VALID_SOURCES:
            raise ValueError(f"source must be one of {VALID_SOURCES}, got '{self.source}'")

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict())
