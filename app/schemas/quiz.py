from pydantic import BaseModel, Field


class QuizQuestion(BaseModel):
    question: str
    choices: list[str] = Field(min_length=2, max_length=6)
    correct_index: int = Field(
        description="Zero-based index of the correct choice inside `choices`."
    )


class QuizGenerate(BaseModel):
    """Structured output of the quiz-generation node."""

    topic: str = Field(default="")
    questions: list[QuizQuestion]


class QuizAnswer(BaseModel):
    question: str
    choices: list[str]
    correct_index: int


class QuizSubmission(BaseModel):
    question: str
    selected_index: int = Field(ge=0)
    confidence: int = Field(ge=1, le=100, description="Confidence in percent (1-100).")


class QuizEvaluationItem(BaseModel):
    question: str
    chosen: str
    correct: str
    is_correct: bool
    confidence: int
    explanation: str
    confidence_calibration: str


class QuizEvaluation(BaseModel):
    topic: str
    score: int
    total: int
    items: list[QuizEvaluationItem]
    summary: str


class QuizSubmitRequest(BaseModel):
    thread_id: str = Field(default="default", min_length=1, max_length=100)
    answers: list[QuizSubmission] = Field(min_length=1)
