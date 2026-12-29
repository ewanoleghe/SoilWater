"""
Pydantic schemas for the SoilHydraPredict API.

Kept in the package (not in api/main.py) so the schemas can be imported
by tests without pulling in FastAPI. api/main.py imports from here.
"""

from typing import Optional, List
from pydantic import BaseModel, Field, ConfigDict


class SoilFeatures(BaseModel):
    """Single-sample input features. All optional so callers can omit
    features the model wasn't trained on (feature-subset refit path)."""

    model_config = ConfigDict(extra="forbid")

    sand: Optional[float] = Field(None, ge=0, le=100, description="Sand (%)")
    silt: Optional[float] = Field(None, ge=0, le=100, description="Silt (%)")
    clay: Optional[float] = Field(None, ge=0, le=100, description="Clay (%)")
    bd: Optional[float] = Field(None, gt=0, le=3.0, description="Bulk density (g/cm3)")
    om: Optional[float] = Field(None, ge=0, le=50, description="Organic matter (%)")
    ph: Optional[float] = Field(None, ge=0, le=14, description="pH")
    ec: Optional[float] = Field(None, ge=0, le=100, description="EC (dS/m)")
    wc: Optional[float] = Field(None, ge=0, le=100, description="Water content (%)")


class PredictRequest(BaseModel):
    features: SoilFeatures
    confidence: float = Field(0.95, ge=0.5, le=0.999,
                              description="Nominal PI coverage level")
    version: Optional[str] = Field(None,
                                   description="Registered version ID, or null for current")


class PredictResponse(BaseModel):
    ksat_cm_h: float
    pi_lower_cm_h: float
    pi_upper_cm_h: float
    confidence: float
    ksat_class: str
    ksat_class_emoji: str
    active_features: List[str]
    version: str
    pi_method: str
    model_hash: Optional[str] = None


class BatchPredictRequest(BaseModel):
    samples: List[SoilFeatures]
    confidence: float = Field(0.95, ge=0.5, le=0.999)
    version: Optional[str] = None


class BatchPredictResponse(BaseModel):
    predictions: List[PredictResponse]
    n: int


class VersionInfo(BaseModel):
    version_id: str
    created_at: str
    label: str
    notes: str
    r2: Optional[float] = None
    rmse: Optional[float] = None
    cv_oof_r2: Optional[float] = None
    cv_n_splits: Optional[int] = None
    active: bool = False


class VersionsResponse(BaseModel):
    versions: List[VersionInfo]
    active: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    n_features_expected: int
    n_versions: int