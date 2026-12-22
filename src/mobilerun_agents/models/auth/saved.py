"""The saved provider credential record."""

from pydantic import BaseModel, ConfigDict, Field, SecretStr


class Saved(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)
    api_key: SecretStr = Field(min_length=1, repr=False)
