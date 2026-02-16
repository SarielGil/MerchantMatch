"""
Evaluation metrics for Entity Resolution.
Calculates Precision, Recall, F1, and Accuracy using ground truth data.
"""

import pandas as pd
from typing import Dict, List, Tuple
from collections import defaultdict


class EntityResolutionEvaluator:
    """
    Evaluates entity resolution predictions against ground truth.
    
    Ground truth format (golden_merchants.csv):
        - 'True Id': The canonical entity ID
        - Multiple records with the same 'True Id' are duplicates
    
    Predictions format:
        - List of tuples: [(messy_record_id, predicted_master_id), ...]
    """
    
    def __init__(self, ground_truth_df: pd.DataFrame, id_column: str = 'True Id'):
        """
        Args:
            ground_truth_df: DataFrame with ground truth entity IDs
            id_column: Column name containing the true entity IDs
        """
        self.ground_truth_df = ground_truth_df
        self.id_column = id_column
        
        # Build a mapping: record_index -> true_entity_id
        self.true_labels = {}
        for idx, row in ground_truth_df.iterrows():
            self.true_labels[idx] = row[id_column]
    
    def evaluate_pairwise(self, predictions: List[Tuple[int, int]]) -> Dict[str, float]:
        """
        Evaluate predictions using pairwise comparison.
        
        Args:
            predictions: List of (messy_idx, predicted_master_idx) tuples
        
        Returns:
            Dictionary with precision, recall, f1, and accuracy
        """
        true_positives = 0
        false_positives = 0
        false_negatives = 0
        true_negatives = 0
        
        # Build predicted pairs
        predicted_pairs = set()
        for messy_idx, master_idx in predictions:
            if messy_idx in self.true_labels and master_idx in self.true_labels:
                predicted_pairs.add((messy_idx, master_idx))
        
        # Build ground truth pairs
        true_pairs = set()
        entity_groups = defaultdict(list)
        for idx, entity_id in self.true_labels.items():
            entity_groups[entity_id].append(idx)
        
        # All pairs within the same entity are true matches
        for entity_id, indices in entity_groups.items():
            for i in range(len(indices)):
                for j in range(i + 1, len(indices)):
                    true_pairs.add((indices[i], indices[j]))
                    true_pairs.add((indices[j], indices[i]))  # Symmetric
        
        # Calculate metrics
        for pair in predicted_pairs:
            if pair in true_pairs:
                true_positives += 1
            else:
                false_positives += 1
        
        for pair in true_pairs:
            if pair not in predicted_pairs:
                false_negatives += 1
        
        # Calculate metrics
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'true_positives': true_positives,
            'false_positives': false_positives,
            'false_negatives': false_negatives
        }
    
    def evaluate_direct(self, predictions: Dict[int, int]) -> Dict[str, float]:
        """
        Simpler evaluation: direct comparison of predicted entity IDs.
        
        Args:
            predictions: Dict mapping messy_idx -> predicted_master_idx
        
        Returns:
            Dictionary with accuracy and match rate
        """
        correct = 0
        total = 0
        
        for messy_idx, predicted_idx in predictions.items():
            if messy_idx not in self.true_labels:
                continue
            
            true_entity = self.true_labels[messy_idx]
            predicted_entity = self.true_labels.get(predicted_idx)
            
            total += 1
            if true_entity == predicted_entity:
                correct += 1
        
        accuracy = correct / total if total > 0 else 0
        
        return {
            'accuracy': accuracy,
            'correct': correct,
            'total': total,
            'match_rate': len(predictions) / len(self.true_labels) if len(self.true_labels) > 0 else 0
        }


def print_evaluation_report(metrics: Dict[str, float], approach_name: str = "Model"):
    """
    Pretty-print evaluation metrics.
    """
    print(f"\n{'='*60}")
    print(f"📊 EVALUATION REPORT: {approach_name}")
    print(f"{'='*60}")
    
    if 'precision' in metrics:
        print(f"Precision:  {metrics['precision']*100:6.2f}%")
        print(f"Recall:     {metrics['recall']*100:6.2f}%")
        print(f"F1 Score:   {metrics['f1']*100:6.2f}%")
        print(f"\nTrue Positives:  {metrics.get('true_positives', 0):,}")
        print(f"False Positives: {metrics.get('false_positives', 0):,}")
        print(f"False Negatives: {metrics.get('false_negatives', 0):,}")
    
    if 'accuracy' in metrics:
        print(f"Accuracy:   {metrics['accuracy']*100:6.2f}%")
        print(f"Correct:    {metrics.get('correct', 0):,} / {metrics.get('total', 0):,}")
        print(f"Match Rate: {metrics.get('match_rate', 0)*100:6.2f}%")
    
    print(f"{'='*60}\n")


if __name__ == "__main__":
    # Example usage
    import numpy as np
    
    # Create synthetic ground truth
    ground_truth = pd.DataFrame({
        'True Id': [1, 1, 1, 2, 2, 3, 3, 3, 3],
        'name': ['A1', 'A2', 'A3', 'B1', 'B2', 'C1', 'C2', 'C3', 'C4']
    })
    
    evaluator = EntityResolutionEvaluator(ground_truth)
    
    # Test predictions (indices 0,1,2 should match to entity 1)
    predictions = {
        0: 1,  # Correct: both entity 1
        3: 4,  # Correct: both entity 2
        5: 6,  # Correct: both entity 3
        7: 8,  # Correct: both entity 3
    }
    
    metrics = evaluator.evaluate_direct(predictions)
    print_evaluation_report(metrics, "Test Model")
