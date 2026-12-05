"""Pydantic request/response contracts. Malformed payloads -> HTTP 422 before the model runs."""
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model

_STRICT = ConfigDict(extra="forbid", allow_inf_nan=False)

# V1..V28 are optional: a missing value is imputed with the TRAIN median by the pipeline.
_pca = {f"V{i}": (Optional[float], Field(default=None)) for i in range(1, 29)}

Transaction = create_model(
    "Transaction",
    __config__=_STRICT,
    transaction_id=(Optional[str], Field(default=None, max_length=64)),
    Time=(float, Field(ge=0, description="seconds since stream start")),
    Amount=(float, Field(ge=0, le=1_000_000, description="EUR")),
    **_pca,
)


class Prediction(BaseModel):
    transaction_id: Optional[str]
    fraud_probability: float
    is_fraud: bool
    threshold: float
    model_used: Literal["lightgbm", "logreg_fallback", "prior_fallback"]
    warnings: list[str] = []
