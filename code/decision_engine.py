import json
from claim_extractor import generate_with_retry, parse_json_response
from schema import Stage3FinalDecision
from system_prompt import STAGE3_PROMPT

class DecisionEngine:
    def __init__(self, client):
        self.client = client
        self.system_prompt = STAGE3_PROMPT

    def synthesize(self, claim_data: dict, image_data: list, evidence_req: str, user_history: str) -> dict:
        prompt = f"""
{self.system_prompt}

Claim Extraction Result:
{json.dumps(claim_data, indent=2)}

Image Analysis Results:
{json.dumps(image_data, indent=2)}

Evidence Requirements:
{evidence_req}

User History:
{user_history}
"""
        messages = [
            {"role": "user", "content": prompt}
        ]
        
        res = generate_with_retry(
            self.client,
            model='google/gemini-2.5-flash',
            messages=messages,
            response_format={"type": "json_object"}
        )
        return parse_json_response(res.choices[0].message.content)
