"""HTTP transport for ConfidenceShift. No request text is logged."""
from typing import Annotated, Literal

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from artifacts import manifest_for
from prediction import MAX_CHARS, predict
from registry import MODELS

app = FastAPI(title="ConfidenceShift", version="1.0.0",
              description="Movie review sentiment. All probabilities are fractions in [0, 1].")
ModelID = Literal["distilbert", "bert", "roberta"]
Probability = Annotated[float, Field(ge=0, le=1)]
UNAVAILABLE = (ValueError, TypeError, KeyError, OSError, RuntimeError, ImportError)


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    text: str = Field(min_length=1, max_length=MAX_CHARS, examples=["A delightful surprise."])
    model_id: ModelID
    threshold: float = Field(default=.95, ge=.5, le=1, description="Review strictly below this value.")

    @field_validator("text")
    @classmethod
    def nonempty(cls, text):
        if not text.strip():
            raise ValueError("Expected nonempty text")
        return text


class Score(BaseModel):
    label: Literal["negative", "positive"]
    positive_probability: Probability
    confidence: Probability
    review: bool


class Methods(BaseModel):
    raw: Score
    temperature: Score
    platt: Score


class Prediction(BaseModel):
    run_id: str
    revision: str
    model_id: ModelID
    truncated: bool
    results: Methods


class Error(BaseModel):
    error: str


class ModelInfo(BaseModel):
    model_id: ModelID
    revision: str
    manifest_ready: bool


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    manifests_ready: int


@app.exception_handler(RequestValidationError)
async def invalid_request(request, exc):
    # Never echo Pydantic's input field (it can contain an entire review).
    errors = exc.errors()
    reason = "Invalid request. Check text, model_id and threshold."
    if len(errors) == 1 and errors[0]["loc"] == ("body", "text"):
        reason = "Expected nonempty text"
        if errors[0]["type"] == "string_too_long":
            reason = f"Review exceeds {MAX_CHARS} characters"
    return JSONResponse(status_code=422, content={"error": reason})


@app.get("/models")
def models() -> list[ModelInfo]:
    """Allowlisted revisions. Manifest checks do not download weights."""
    items = []
    for name, spec in MODELS.items():
        try:
            manifest_for(name)
            ready = True
        except UNAVAILABLE:
            ready = False
        items.append(ModelInfo(model_id=name, revision=spec.revision, manifest_ready=ready))
    return items


@app.get("/health")
def health() -> Health:
    """Process liveness and artifact status. Weights are loaded on demand."""
    ready = sum(item.manifest_ready for item in models())
    return Health(status="ok" if ready == len(MODELS) else "degraded", manifests_ready=ready)


@app.post("/predict", responses={422: {"model": Error}, 503: {"model": Error}})
def predict_review(review: Review) -> Prediction:
    """Return three confidence estimates for the same review, truncated at 512 tokens."""
    try:
        result = predict(**review.model_dump(), manifest=manifest_for(review.model_id))
    except UNAVAILABLE:
        return JSONResponse(status_code=503, content={"error": "Model weights or calibration unavailable"})
    return Prediction.model_validate(result)
