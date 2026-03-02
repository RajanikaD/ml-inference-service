from pydantic import BaseModel, Field

class RuntimeParams(BaseModel):
    threshold: float = Field(default=0.5, ge=0.0, le=1.0, description="Decision threshold for positive class")
    max_batch_size: int = Field(default=32, ge=1, le=512)
    allow_unknown_fields: bool = Field(default=False)

RUNTIME_PARAMS = RuntimeParams()