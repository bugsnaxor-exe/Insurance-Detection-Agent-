import os
import sys
import argparse
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

from claim_extractor import ClaimExtractor
from image_analyzer import ImageAnalyzer
from decision_engine import DecisionEngine

class RiskEngine:
    def __init__(self, history_df: pd.DataFrame, req_df: pd.DataFrame):
        self.history_df = history_df
        self.req_df = req_df

    def get_user_history(self, user_id: str) -> str:
        if self.history_df.empty:
            return "No history found."
        
        rows = self.history_df[self.history_df['user_id'] == user_id]
        if not rows.empty:
            return rows.iloc[0].to_json()
        return "No history found."

    def get_evidence_requirements(self, claim_object: str) -> str:
        if self.req_df.empty:
            return "No requirements found."
            
        rows = self.req_df[(self.req_df['claim_object'] == claim_object) | (self.req_df['claim_object'] == 'all')]
        if not rows.empty:
            return rows.to_json(orient='records')
        return "No requirements found."

class OutputWriter:
    def __init__(self, output_path: str):
        self.output_path = output_path
        self.results = []
        self.expected_columns = [
            "user_id", "image_paths", "user_claim", "claim_object", 
            "evidence_standard_met", "evidence_standard_met_reason", 
            "risk_flags", "issue_type", "object_part", 
            "claim_status", "claim_status_justification", 
            "supporting_image_ids", "valid_image", "severity"
        ]

    def add_result(self, row_result: dict):
        self.results.append(row_result)
        df = pd.DataFrame(self.results)
        df = df[self.expected_columns]
        os.makedirs(os.path.dirname(os.path.abspath(self.output_path)), exist_ok=True)
        df.to_csv(self.output_path, index=False)
        print(f"Incrementally saved to {self.output_path}", flush=True)

    def write(self):
        df = pd.DataFrame(self.results)
        df = df[self.expected_columns]
        # Make sure directory exists
        os.makedirs(os.path.dirname(os.path.abspath(self.output_path)), exist_ok=True)
        df.to_csv(self.output_path, index=False)
        print(f"Output saved to {self.output_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    default_dataset_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset")
    parser.add_argument("--dataset_dir", default=default_dataset_dir)
    args = parser.parse_args()

    # Load .env appropriately
    load_dotenv(dotenv_path=os.path.join(os.path.dirname(os.path.dirname(__file__)), '.env'))
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        # fallback
        load_dotenv()
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            print("Error: OPENROUTER_API_KEY environment variable not set.", file=sys.stderr)
            sys.exit(1)

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )
    
    # Initialize engines
    claim_extractor = ClaimExtractor(client)
    image_analyzer = ImageAnalyzer(client)
    decision_engine = DecisionEngine(client)
    
    # Load data
    claims_df = pd.read_csv(args.input)
    
    history_path = os.path.join(args.dataset_dir, "user_history.csv")
    history_df = pd.read_csv(history_path) if os.path.exists(history_path) else pd.DataFrame()
    
    req_path = os.path.join(args.dataset_dir, "evidence_requirements.csv")
    req_df = pd.read_csv(req_path) if os.path.exists(req_path) else pd.DataFrame()
    
    risk_engine = RiskEngine(history_df, req_df)
    output_writer = OutputWriter(args.output)

    for index, row in claims_df.iterrows():
        user_id = row['user_id']
        image_paths = row['image_paths']
        user_claim = row['user_claim']
        claim_object = row['claim_object']

        print(f"Processing claim {index+1}/{len(claims_df)} for user {user_id}...")

        user_history_str = risk_engine.get_user_history(user_id)
        evidence_req_str = risk_engine.get_evidence_requirements(claim_object)

        try:
            # Stage 1
            stage1_data = claim_extractor.extract(user_claim)

            # Stage 2
            stage2_results = image_analyzer.analyze_images(image_paths, args.dataset_dir)

            # Stage 3
            stage3_data = decision_engine.synthesize(stage1_data, stage2_results, evidence_req_str, user_history_str)

            # Aggregate severities
            severity = "unknown"
            if stage2_results:
                sev_order = {"high": 4, "medium": 3, "low": 2, "none": 1, "unknown": 0}
                valid_sevs = [r.get('severity', 'unknown') for r in stage2_results]
                severity = max(valid_sevs, key=lambda s: sev_order.get(s, 0))

            issue_type = stage1_data.get('issue_type', 'unknown')
            object_part = stage1_data.get('object_part', 'unknown')

            row_result = {
                "user_id": user_id,
                "image_paths": image_paths,
                "user_claim": user_claim,
                "claim_object": claim_object,
                "evidence_standard_met": str(stage3_data.get('evidence_standard_met', False)).lower(),
                "evidence_standard_met_reason": stage3_data.get('evidence_standard_met_reason', ''),
                "risk_flags": ";".join(stage3_data.get('risk_flags', [])) if stage3_data.get('risk_flags') else "none",
                "issue_type": issue_type,
                "object_part": object_part,
                "claim_status": stage3_data.get('claim_status', 'not_enough_information'),
                "claim_status_justification": stage3_data.get('claim_status_justification', ''),
                "supporting_image_ids": ";".join(stage3_data.get('supporting_image_ids', [])) if stage3_data.get('supporting_image_ids') else "none",
                "valid_image": str(any(r.get('valid_image', False) for r in stage2_results)).lower() if stage2_results else "false",
                "severity": severity
            }
            output_writer.add_result(row_result)

        except Exception as e:
            print(f"Error processing claim {user_id}: {e}")
            output_writer.add_result({
                "user_id": user_id, "image_paths": image_paths, "user_claim": user_claim, "claim_object": claim_object,
                "evidence_standard_met": "false", "evidence_standard_met_reason": f"Error: {str(e)}",
                "risk_flags": "manual_review_required", "issue_type": "unknown", "object_part": "unknown",
                "claim_status": "not_enough_information", "claim_status_justification": "API processing failed",
                "supporting_image_ids": "none", "valid_image": "false", "severity": "unknown"
            })

    output_writer.write()

if __name__ == "__main__":
    main()
