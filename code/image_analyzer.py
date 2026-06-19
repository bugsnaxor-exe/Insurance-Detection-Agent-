import os
import json
import base64
from claim_extractor import generate_with_retry, parse_json_response
from schema import Stage2ImageAnalysis
from system_prompt import STAGE2_PROMPT

def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

class ImageAnalyzer:
    def __init__(self, client):
        self.client = client
        self.system_prompt = STAGE2_PROMPT

    def analyze_images(self, image_paths_str: str, dataset_dir: str) -> list:
        if not image_paths_str or str(image_paths_str).strip() == "nan":
            return []

        paths = [p.strip() for p in str(image_paths_str).split(';')]
        results = []
        for p in paths:
            full_path = os.path.join(dataset_dir, p)
            if not os.path.exists(full_path):
                continue
                
            basename = os.path.basename(p)
            image_id = os.path.splitext(basename)[0]
            
            # Encode image
            base64_image = encode_image(full_path)
            
            prompt = f"{self.system_prompt}\n\nImage ID: {image_id}"
            
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}"
                            }
                        }
                    ]
                }
            ]
            
            res = generate_with_retry(
                self.client,
                model='google/gemini-2.5-flash',
                messages=messages,
                response_format={"type": "json_object"}
            )
            res_data = parse_json_response(res.choices[0].message.content)
            res_data['image_id'] = image_id
            results.append(res_data)
            
        return results
