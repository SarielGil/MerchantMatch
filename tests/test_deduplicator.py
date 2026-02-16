"""
Unit tests for the deduplicator module.
Run with: pytest tests/test_deduplicator.py
"""

import pytest
import pandas as pd
from src.deduplicator import MasterDeduplicator


class TestMasterDeduplicator:
    """Tests for the MasterDeduplicator class."""
    
    @pytest.fixture
    def sample_df_with_duplicates(self):
        """Create a sample database with known duplicates."""
        return pd.DataFrame({
            'id': [1, 2, 3, 4, 5],
            'name': [
                'Hull House Association',
                'Hull House Assn.',
                'Google LLC',
                'Google Inc',
                'Microsoft Corporation'
            ],
            'phone': ['123456', '123456', '234567', '234567', '345678'],
            'address': ['Chicago', 'Chicago, IL', 'CA', 'California', 'WA']
        })
    
    def test_find_duplicate_clusters(self, sample_df_with_duplicates):
        """Test that duplicate clusters are correctly identified."""
        deduper = MasterDeduplicator(sample_df_with_duplicates, similarity_threshold=0.8)
        clusters = deduper.find_duplicate_clusters()
        
        # Should find at least 2 clusters (Hull House and Google)
        assert len(clusters) >= 2
        
        # Each cluster should have at least 2 members
        for cluster in clusters:
            assert len(cluster) >= 2
    
    def test_merge_records(self, sample_df_with_duplicates):
        """Test that records are correctly merged."""
        deduper = MasterDeduplicator(sample_df_with_duplicates, similarity_threshold=0.8)
        
        # Manually create a cluster
        cluster = {0, 1}  # Hull House records
        merged = deduper.merge_records(cluster)
        
        # Should pick the longest name
        assert 'Association' in merged['name']
        
        # Should have original_ids
        assert 'original_ids' in merged
        assert len(merged['original_ids']) == 2
    
    def test_clean_database(self, sample_df_with_duplicates):
        """Test the full cleaning process."""
        deduper = MasterDeduplicator(sample_df_with_duplicates, similarity_threshold=0.8)
        cleaned = deduper.clean_database()
        
        # Should have fewer records than original
        assert len(cleaned) < len(sample_df_with_duplicates)
        
        # Should have at least 3 unique entities (Hull House, Google, Microsoft)
        assert len(cleaned) >= 3
    
    def test_no_duplicates(self):
        """Test with a database that has no duplicates."""
        unique_df = pd.DataFrame({
            'id': [1, 2, 3],
            'name': ['Google', 'Microsoft', 'Apple'],
            'phone': ['111', '222', '333'],
            'address': ['CA', 'WA', 'CA']
        })
        
        deduper = MasterDeduplicator(unique_df, similarity_threshold=0.9)
        cleaned = deduper.clean_database()
        
        # Should have same number of records
        assert len(cleaned) == len(unique_df)
    
    def test_threshold_sensitivity(self, sample_df_with_duplicates):
        """Test that threshold affects clustering."""
        # High threshold (strict)
        deduper_strict = MasterDeduplicator(sample_df_with_duplicates, similarity_threshold=0.95)
        cleaned_strict = deduper_strict.clean_database()
        
        # Low threshold (lenient)
        deduper_lenient = MasterDeduplicator(sample_df_with_duplicates, similarity_threshold=0.7)
        cleaned_lenient = deduper_lenient.clean_database()
        
        # Lenient should merge more aggressively
        assert len(cleaned_lenient) <= len(cleaned_strict)


class TestMasterDeduplicatorEdgeCases:
    """Test edge cases."""
    
    def test_empty_dataframe(self):
        """Test with empty DataFrame."""
        empty_df = pd.DataFrame(columns=['id', 'name', 'phone', 'address'])
        deduper = MasterDeduplicator(empty_df)
        cleaned = deduper.clean_database()
        assert cleaned.empty
    
    def test_single_record(self):
        """Test with single record."""
        single_df = pd.DataFrame({
            'id': [1],
            'name': ['Google'],
            'phone': ['123'],
            'address': ['CA']
        })
        deduper = MasterDeduplicator(single_df)
        cleaned = deduper.clean_database()
        assert len(cleaned) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
