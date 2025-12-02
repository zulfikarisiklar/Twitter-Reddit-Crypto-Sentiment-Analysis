"""Tests for the text processor module."""

import pytest
from crypto_sentiment.utils.text_processor import TextProcessor


class TestTextProcessor:
    """Test cases for TextProcessor."""

    @pytest.fixture
    def processor(self):
        """Create processor instance."""
        return TextProcessor()

    def test_clean_removes_urls(self, processor):
        """Test URL removal."""
        text = "Check out https://bitcoin.org for more info!"
        cleaned = processor.clean(text)
        assert "https://" not in cleaned
        assert "bitcoin.org" not in cleaned

    def test_clean_removes_mentions(self, processor):
        """Test mention removal."""
        text = "@elonmusk is talking about @dogecoin again"
        cleaned = processor.clean(text)
        assert "@elonmusk" not in cleaned
        assert "@dogecoin" not in cleaned

    def test_clean_preserves_hashtag_words(self):
        """Test that hashtag words are preserved but # is removed."""
        processor = TextProcessor(remove_hashtags=False)
        text = "#Bitcoin is trending with #crypto"
        cleaned = processor.clean(text)
        assert "bitcoin" in cleaned.lower()
        assert "#" not in cleaned

    def test_clean_removes_hashtags(self):
        """Test hashtag removal when configured."""
        processor = TextProcessor(remove_hashtags=True)
        text = "#Bitcoin is trending"
        cleaned = processor.clean(text)
        assert "bitcoin" not in cleaned.lower()

    def test_extract_hashtags(self, processor):
        """Test hashtag extraction."""
        text = "Loving #Bitcoin and #Ethereum! #crypto"
        hashtags = processor.extract_hashtags(text)
        assert "bitcoin" in hashtags
        assert "ethereum" in hashtags
        assert "crypto" in hashtags

    def test_extract_mentions(self, processor):
        """Test mention extraction."""
        text = "@user1 and @user2 are discussing crypto"
        mentions = processor.extract_mentions(text)
        assert "user1" in mentions
        assert "user2" in mentions

    def test_extract_cryptocurrencies(self, processor):
        """Test cryptocurrency extraction."""
        text = "I just bought some BTC and ETH! Solana is great too."
        cryptos = processor.extract_cryptocurrencies(text)
        assert "bitcoin" in cryptos
        assert "ethereum" in cryptos
        assert "solana" in cryptos

    def test_extract_cryptocurrencies_aliases(self, processor):
        """Test cryptocurrency alias detection."""
        text = "DOGE to the moon! Cardano (ADA) is also rising."
        cryptos = processor.extract_cryptocurrencies(text)
        assert "dogecoin" in cryptos
        assert "cardano" in cryptos

    def test_expand_slang(self, processor):
        """Test crypto slang expansion."""
        text = "HODL! We're going to the moon. WAGMI!"
        cleaned = processor.clean(text)
        assert "hold" in cleaned

    def test_tokenize(self, processor):
        """Test tokenization."""
        text = "Bitcoin is the future of money"
        tokens = processor.tokenize(text)
        assert len(tokens) > 0
        assert "bitcoin" in tokens

    def test_get_word_count(self, processor):
        """Test word count."""
        text = "One two three four five"
        count = processor.get_word_count(text)
        assert count == 5

    def test_lowercase_conversion(self):
        """Test lowercase conversion."""
        processor = TextProcessor(lowercase=True)
        text = "BITCOIN BTC Bitcoin"
        cleaned = processor.clean(text)
        assert cleaned == cleaned.lower()

    def test_preserve_case(self):
        """Test case preservation when disabled."""
        processor = TextProcessor(lowercase=False)
        text = "BITCOIN"
        cleaned = processor.clean(text)
        assert "BITCOIN" in cleaned

    def test_empty_text(self, processor):
        """Test empty text handling."""
        assert processor.clean("") == ""
        assert processor.extract_hashtags("") == []
        assert processor.extract_cryptocurrencies("") == []
