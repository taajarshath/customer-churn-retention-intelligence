from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

YN = Literal["Yes", "No"]
InternetOption = Literal["Yes", "No", "No internet service"]


class CustomerInput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )

    gender: Literal["Male", "Female"]
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: YN
    Dependents: YN
    tenure: int = Field(ge=0, le=72)
    PhoneService: YN
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: InternetOption
    OnlineBackup: InternetOption
    DeviceProtection: InternetOption
    TechSupport: InternetOption
    StreamingTV: InternetOption
    StreamingMovies: InternetOption
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YN
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float | None = Field(ge=0)


class BatchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customers: list[CustomerInput] = Field(
        min_length=1,
        max_length=100,
    )


class PredictionOutput(BaseModel):
    churn_probability: float
    churn_prediction: int
    classification: str
    model_version: str
    threshold: float


class BatchOutput(BaseModel):
    count: int
    predictions: list[PredictionOutput]
    model_version: str
    threshold: float
