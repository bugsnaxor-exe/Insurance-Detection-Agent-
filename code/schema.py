from pydantic import BaseModel, Field
from typing import Literal, List

class Stage1Extraction(BaseModel):
    claim_object: str
    issue_type: str
    object_part: str
    claim_summary: str

class Stage2ImageAnalysis(BaseModel):
    image_id: str
    visible_object: str
    visible_part: str
    visible_issue: str
    severity: Literal["none", "low", "medium", "high", "unknown"]
    valid_image: bool
    image_risk_flags: List[str]
    confidence: float
    reason: str

class Stage3FinalDecision(BaseModel):
    evidence_standard_met: bool
    evidence_standard_met_reason: str
    risk_flags: List[str]
    claim_status: Literal["supported", "contradicted", "not_enough_information"]
    claim_status_justification: str
    supporting_image_ids: List[str]
