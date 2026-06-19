import pandas as pd
import argparse
import os

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--truth", default="../../dataset/sample_claims.csv")
    parser.add_argument("--preds", default="../../dataset/output_openrouter.csv")
    args = parser.parse_args()

    if not os.path.exists(args.truth):
        print(f"Truth file {args.truth} not found.")
        return
    if not os.path.exists(args.preds):
        print(f"Predictions file {args.preds} not found.")
        return

    truth_df = pd.read_csv(args.truth)
    preds_df = pd.read_csv(args.preds)

    # Align dataframes by user_id
    merged = pd.merge(truth_df, preds_df, on="user_id", suffixes=('_true', '_pred'))
    
    total = len(merged)
    if total == 0:
        print("No matching records found to evaluate.")
        return

    # Calculate metrics
    metrics = {}
    for col in ['evidence_standard_met', 'claim_status', 'issue_type', 'object_part', 'valid_image', 'severity']:
        # Convert to string and lowercase to avoid type mismatches
        true_col = merged[f"{col}_true"].astype(str).str.lower()
        pred_col = merged[f"{col}_pred"].astype(str).str.lower()
        
        matches = (true_col == pred_col).sum()
        accuracy = matches / total
        metrics[col] = accuracy

    print("=== Evaluation Metrics ===")
    print(f"Total evaluated samples: {total}")
    for col, acc in metrics.items():
        print(f"{col} Accuracy: {acc:.2%}")

if __name__ == "__main__":
    main()
