import json
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from schema import Stage1Extraction
from system_prompt import STAGE1_PROMPT
import re

@retry(
    stop=stop_after_attempt(8),
    wait=wait_exponential(multiplier=2, min=10, max=120),
    retry=retry_if_exception_type(Exception)
)
def generate_with_retry(client, model, messages, response_format=None):
    kwargs = {
        "model": model,
        "messages": messages,
        "temperature": 0.1,
        "max_tokens": 500,
    }
    if response_format:
        kwargs["response_format"] = response_format
        
    return client.chat.completions.create(**kwargs)

def parse_json_response(text: str) -> dict:
    try:
        # Sometimes models wrap JSON in markdown blocks
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0]
        elif "```" in text:
            text = text.split("```")[1].split("```")[0]
        parsed = json.loads(text.strip())
        if isinstance(parsed, list):
            return parsed[0] if parsed else {}
        return parsed
    except Exception:
        # Fallback to direct parse
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return parsed[0] if parsed else {}
        return parsed

class ClaimExtractor:
    def __init__(self, client):
        self.client = client
        self.system_prompt = STAGE1_PROMPT

    def extract(self, user_claim: str) -> dict:
        prompt = f"{self.system_prompt}\n\nConversation:\n{user_claim}"
        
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
