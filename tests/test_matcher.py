"""
Unit tests for the matcher module.
Run with: pytest tests/test_matcher.py
"""

import pytest
import pandas as pd
from src.matcher import MerchantMatcher


class TestMerchantMatcher:
    """Tests for the MerchantMatcher class."""
    
    @pytest.fixture
    def sample_master_df(self):
        """Create a sample master database."""
        return pd.DataFrame({
            'id': [1, 2, 3, 4],
            'name': [
                'Google LLC',
                'Microsoft Corporation',
                'Apple Inc',
                'Amazon Web Services'
            ],
            'phone': ['123456', '234567', '345678', '456789'],
            'address': ['CA', 'WA', 'CA', 'WA']
        })
    
    @pytest.fixture
    def matcher(self, sample_master_df):
        """Create a matcher instance."""
        return MerchantMatcher(sample_master_df)
    
    def test_exact_match(self, matcher):
        """Test exact name matching."""
        candidates = matcher.find_candidates('google llc', top_n=1)
        assert not candidates.empty
        assert candidates.iloc[0]['name'] == 'Google LLC'
        assert candidates.iloc[0]['score'] > 0.9
    
    def test_typo_tolerance(self, matcher):
        """Test matching with typos."""
        candidates = matcher.find_candidates('gogle llc', top_n=1)  # Missing 'o'
        assert not candidates.empty
        assert candidates.iloc[0]['name'] == 'Google LLC'
        assert candidates.iloc[0]['score'] > 0.7  # Should still match
    
    def test_partial_match(self, matcher):
        """Test partial name matching."""
        candidates = matcher.find_candidates('google', top_n=1)
        assert not candidates.empty
        assert 'Google' in candidates.iloc[0]['name']
    
    def test_top_n_candidates(self, matcher):
        """Test retrieving multiple candidates."""
        candidates = matcher.find_candidates('company', top_n=3)
        assert len(candidates) <= 3
        # Scores should be in descending order
        if len(candidates) > 1:
            assert candidates.iloc[0]['score'] >= candidates.iloc[1]['score']
    
    def test_no_match(self, matcher):
        """Test when no good match exists."""
        candidates = matcher.find_candidates('xyz123nonexistent', top_n=5)
        # Should return empty or very low scores
        if not candidates.empty:
            assert candidates.iloc[0]['score'] < 0.3
    
    def test_empty_query(self, matcher):
        """Test empty query handling."""
        candidates = matcher.find_candidates('', top_n=5)
        assert candidates.empty
    
    def test_fuzzy_score(self, matcher):
        """Test fuzzy score calculation."""
        score1 = matcher.calculate_fuzzy_score('Google LLC', 'Google LLC')
        assert score1 == 100  # Exact match
        
        score2 = matcher.calculate_fuzzy_score('Google LLC', 'Gogle LLC')
        assert 80 < score2 < 100  # Close match
        
        score3 = matcher.calculate_fuzzy_score('Google', 'Microsoft')
        assert score3 < 50  # Poor match


class TestMerchantMatcherEdgeCases:
    """Test edge cases and error handling."""
    
    def test_empty_master_df(self):
        """Test with empty master database."""
        empty_df = pd.DataFrame(columns=['id', 'name', 'phone', 'address'])
        matcher = MerchantMatcher(empty_df)
        candidates = matcher.find_candidates('google', top_n=5)
        assert candidates.empty
    
    def test_single_record_master(self):
        """Test with single record in master."""
        single_df = pd.DataFrame({
            'id': [1],
            'name': ['Google LLC'],
            'phone': ['123456'],
            'address': ['CA']
        })
        matcher = MerchantMatcher(single_df)
        candidates = matcher.find_candidates('google', top_n=5)
        assert len(candidates) == 1
        assert candidates.iloc[0]['name'] == 'Google LLC'


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
