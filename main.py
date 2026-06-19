import os
import sys
import argparse
import pandas as pd
from PIL import Image
from pydantic import ValidationError

from google import genai
from google.genai import types

from schema import ClaimReviewOutput
from system_prompt import SYSTEM_PROMPT

def get_image_parts(image_paths_str, dataset_dir):
    """Loads images from paths separated by semicolon."""
    parts = []
    image_ids = []
    
    if pd.isna(image_paths_str) or not image_paths_str.strip():
        return parts, image_ids

    paths = [p.strip() for p in image_paths_str.split(';')]
    for p in paths:
        full_path = os.path.join(dataset_dir, p)
        if os.path.exists(full_path):
            img = Image.open(full_path)
            parts.append(img)
            # Extracted image ID is the filename without extension
            basename = os.path.basename(p)
            image_id = os.path.splitext(basename)[0]
            image_ids.append(image_id)
        else:
            print(f"Warning: Image not found {full_path}")
            
    return parts, image_ids

def main():
    parser = argparse.ArgumentParser(description="Multimodal Insurance Evidence Review System")
    parser.add_argument("--input", required=True, help="Input CSV file (e.g. claims.csv or sample_claims.csv)")
    parser.add_argument("--output", required=True, help="Output CSV file path")
    parser.add_argument("--dataset_dir", default="dataset", help="Path to the dataset folder containing images and CSVs")
    args = parser.parse_args()

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY environment variable not set.", file=sys.stderr)
        sys.exit(1)

    client = genai.Client(api_key=api_key)
    
    # Load data
    claims_df = pd.read_csv(args.input)
    
    history_path = os.path.join(args.dataset_dir, "user_history.csv")
    history_df = pd.read_csv(history_path) if os.path.exists(history_path) else pd.DataFrame()
    
    req_path = os.path.join(args.dataset_dir, "evidence_requirements.csv")
    req_df = pd.read_csv(req_path) if os.path.exists(req_path) else pd.DataFrame()

    results = []

    for index, row in claims_df.iterrows():
        user_id = row['user_id']
        image_paths = row['image_paths']
        user_claim = row['user_claim']
        claim_object = row['claim_object']

        print(f"Processing claim {index+1}/{len(claims_df)} for user {user_id}...")

        # Get history for user
        user_history_str = "No history found."
        if not history_df.empty:
            history_rows = history_df[history_df['user_id'] == user_id]
            if not history_rows.empty:
                user_history_str = history_rows.iloc[0].to_json()

        # Get evidence requirements for object
        evidence_req_str = "No requirements found."
        if not req_df.empty:
            req_rows = req_df[(req_df['claim_object'] == claim_object) | (req_df['claim_object'] == 'all')]
            if not req_rows.empty:
                evidence_req_str = req_rows.to_json(orient='records')

        # Load images
        images, image_ids = get_image_parts(image_paths, args.dataset_dir)
        
        # Build prompt
        prompt_text = f"""
User Claim Conversation:
{user_claim}

Claim Object:
{claim_object}

User History:
{user_history_str}

Evidence Requirements:
{evidence_req_str}

Submitted Image IDs:
{', '.join(image_ids) if image_ids else 'None'}

Please evaluate this claim following the system instructions.
"""
        contents = [SYSTEM_PROMPT, prompt_text] + images

        try:
            response = client.models.generate_content(
                model='gemini-2.5-flash',
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ClaimReviewOutput,
                    temperature=0.1
                ),
            )
            
            # The response.text should be a JSON string matching ClaimReviewOutput
            import json
            result_dict = json.loads(response.text)
            
            # Combine original input keys with the new result
            row_result = {
                "user_id": user_id,
                "image_paths": image_paths,
                "user_claim": user_claim,
                "claim_object": claim_object,
                "evidence_standard_met": str(result_dict.get('evidence_standard_met', False)).lower(),
                "evidence_standard_met_reason": result_dict.get('evidence_standard_met_reason', ''),
                "risk_flags": result_dict.get('risk_flags', 'none'),
                "issue_type": result_dict.get('issue_type', 'unknown'),
                "object_part": result_dict.get('object_part', 'unknown'),
                "claim_status": result_dict.get('claim_status', 'not_enough_information'),
                "claim_status_justification": result_dict.get('claim_status_justification', ''),
                "supporting_image_ids": result_dict.get('supporting_image_ids', 'none'),
                "valid_image": str(result_dict.get('valid_image', False)).lower(),
                "severity": result_dict.get('severity', 'unknown')
            }
            results.append(row_result)

        except Exception as e:
            print(f"Error processing claim {user_id}: {e}")
            # Append a fallback row
            row_result = {
                "user_id": user_id,
                "image_paths": image_paths,
                "user_claim": user_claim,
                "claim_object": claim_object,
                "evidence_standard_met": "false",
                "evidence_standard_met_reason": f"Error: {str(e)}",
                "risk_flags": "manual_review_required",
                "issue_type": "unknown",
                "object_part": "unknown",
                "claim_status": "not_enough_information",
                "claim_status_justification": "API processing failed",
                "supporting_image_ids": "none",
                "valid_image": "false",
                "severity": "unknown"
            }
            results.append(row_result)

    # Save output
    output_df = pd.DataFrame(results)
    
    # Ensure correct column order
    expected_columns = [
        "user_id", "image_paths", "user_claim", "claim_object", 
        "evidence_standard_met", "evidence_standard_met_reason", "risk_flags",
        "issue_type", "object_part", "claim_status", "claim_status_justification",
        "supporting_image_ids", "valid_image", "severity"
    ]
    output_df = output_df[expected_columns]
    
    output_df.to_csv(args.output, index=False)
    print(f"Output saved to {args.output}")

if __name__ == "__main__":
    main()
