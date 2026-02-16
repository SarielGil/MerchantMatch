"""
Unit tests for the cleaner module.
Run with: pytest tests/test_cleaner.py
"""

import pytest
from src.cleaner import normalize_text, normalize_phone, transliterate_hebrew


class TestNormalizeText:
    """Tests for text normalization."""
    
    def test_basic_normalization(self):
        """Test basic text cleaning."""
        assert normalize_text("Google LLC") == "google llc"
        assert normalize_text("  GOOGLE  ") == "google"
        assert normalize_text("Google-LLC") == "google llc"
    
    def test_special_characters(self):
        """Test removal of special characters."""
        assert normalize_text("Google (USA)") == "google usa"
        assert normalize_text("Google, Inc.") == "google inc"
        assert normalize_text("Google's LLC") == "google s llc"
    
    def test_hebrew_transliteration(self):
        """Test Hebrew to English transliteration."""
        result = normalize_text("התעשייה האווירית")
        assert result != ""  # Should produce some output
        assert "h" in result or "t" in result  # Should contain transliterated chars
    
    def test_empty_and_none(self):
        """Test edge cases."""
        assert normalize_text("") == ""
        assert normalize_text(None) == ""
        assert normalize_text(123) == ""  # Non-string input
    
    def test_mixed_hebrew_english(self):
        """Test mixed language text."""
        result = normalize_text("Google ישראל")
        assert "google" in result


class TestNormalizePhone:
    """Tests for phone number normalization."""
    
    def test_basic_phone(self):
        """Test basic phone normalization."""
        assert normalize_phone("123-456-7890") == "1234567890"
        assert normalize_phone("(123) 456-7890") == "1234567890"
        assert normalize_phone("123.456.7890") == "1234567890"
    
    def test_country_code_stripping(self):
        """Test removal of country codes."""
        assert normalize_phone("972-3-935-1234") == "39351234"
        assert normalize_phone("1-555-123-4567") == "5551234567"
    
    def test_leading_zero(self):
        """Test removal of leading zero."""
        assert normalize_phone("03-935-1234") == "39351234"
        assert normalize_phone("0123456789") == "123456789"
    
    def test_empty_and_none(self):
        """Test edge cases."""
        assert normalize_phone("") == ""
        assert normalize_phone(None) == ""
        assert normalize_phone("abc") == ""  # No digits
    
    def test_short_phone(self):
        """Test short phone numbers."""
        assert normalize_phone("123") == "123"
        assert normalize_phone("0") == ""  # Leading zero with nothing after


class TestTransliterateHebrew:
    """Tests for Hebrew transliteration."""
    
    def test_basic_transliteration(self):
        """Test basic Hebrew characters."""
        assert transliterate_hebrew("א") == "a"
        assert transliterate_hebrew("ב") == "b"
        assert transliterate_hebrew("ג") == "g"
    
    def test_final_forms(self):
        """Test final letter forms."""
        assert transliterate_hebrew("ך") == "k"
        assert transliterate_hebrew("ם") == "m"
        assert transliterate_hebrew("ן") == "n"
    
    def test_non_hebrew(self):
        """Test that non-Hebrew text passes through."""
        assert transliterate_hebrew("abc") == "abc"
        assert transliterate_hebrew("123") == "123"
    
    def test_mixed_text(self):
        """Test mixed Hebrew and English."""
        result = transliterate_hebrew("אבג abc")
        assert "abc" in result
        assert len(result) > 3  # Should have transliterated Hebrew too


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
