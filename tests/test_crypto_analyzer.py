"""Tests for the crypto sentiment analyzer module."""

import pytest
from datetime import datetime
from crypto_sentiment.analyzers.crypto_analyzer import (
    CryptoSentimentAnalyzer,
    CryptoSentiment,
    MarketSentiment,
)
from crypto_sentiment.collectors.base import CollectedPost


class TestCryptoSentimentAnalyzer:
    """Test cases for CryptoSentimentAnalyzer."""

    @pytest.fixture
    def analyzer(self):
        """Create analyzer instance."""
        return CryptoSentimentAnalyzer(model="vader", min_mentions=1)

    @pytest.fixture
    def sample_posts(self):
        """Create sample posts for testing."""
        return [
            CollectedPost(
                id="1",
                platform="twitter",
                content="Bitcoin is going to the moon! Very bullish!",
                author="user1",
                created_at=datetime.now(),
                cryptocurrencies=["bitcoin"],
            ),
            CollectedPost(
                id="2",
                platform="twitter",
                content="ETH is crashing hard, this is terrible!",
                author="user2",
                created_at=datetime.now(),
                cryptocurrencies=["ethereum"],
            ),
            CollectedPost(
                id="3",
                platform="reddit",
                content="Bitcoin looking strong today, great fundamentals",
                author="user3",
                created_at=datetime.now(),
                cryptocurrencies=["bitcoin"],
            ),
            CollectedPost(
                id="4",
                platform="reddit",
                content="Solana network is amazing and fast",
                author="user4",
                created_at=datetime.now(),
                cryptocurrencies=["solana"],
            ),
        ]

    def test_analyze_posts_returns_market_sentiment(self, analyzer, sample_posts):
        """Test that analyze_posts returns MarketSentiment."""
        result = analyzer.analyze_posts(sample_posts)
        assert isinstance(result, MarketSentiment)

    def test_market_sentiment_has_cryptocurrencies(self, analyzer, sample_posts):
        """Test that market sentiment includes cryptocurrency data."""
        result = analyzer.analyze_posts(sample_posts)
        assert len(result.cryptocurrencies) > 0
        assert "bitcoin" in result.cryptocurrencies

    def test_bitcoin_sentiment_is_positive(self, analyzer, sample_posts):
        """Test Bitcoin sentiment is positive from sample data."""
        result = analyzer.analyze_posts(sample_posts)
        btc = result.cryptocurrencies.get("bitcoin")
        assert btc is not None
        assert btc.mean_sentiment > 0

    def test_ethereum_sentiment_is_negative(self, analyzer, sample_posts):
        """Test Ethereum sentiment is negative from sample data."""
        result = analyzer.analyze_posts(sample_posts)
        eth = result.cryptocurrencies.get("ethereum")
        assert eth is not None
        assert eth.mean_sentiment < 0

    def test_platform_breakdown(self, analyzer, sample_posts):
        """Test platform breakdown is calculated."""
        result = analyzer.analyze_posts(sample_posts)
        btc = result.cryptocurrencies.get("bitcoin")
        assert btc is not None
        assert "twitter" in btc.platform_breakdown
        assert "reddit" in btc.platform_breakdown

    def test_total_mentions(self, analyzer, sample_posts):
        """Test total mentions count."""
        result = analyzer.analyze_posts(sample_posts)
        btc = result.cryptocurrencies.get("bitcoin")
        assert btc is not None
        assert btc.total_mentions == 2

    def test_fear_greed_index_range(self, analyzer, sample_posts):
        """Test Fear & Greed index is in valid range."""
        result = analyzer.analyze_posts(sample_posts)
        assert 0 <= result.fear_greed_index <= 100

    def test_market_mood(self, analyzer, sample_posts):
        """Test market mood is set."""
        result = analyzer.analyze_posts(sample_posts)
        assert result.market_mood in [
            "extremely_bullish",
            "bullish",
            "neutral",
            "bearish",
            "extremely_bearish",
        ]

    def test_trending_cryptos(self, analyzer, sample_posts):
        """Test trending cryptocurrencies list."""
        result = analyzer.analyze_posts(sample_posts)
        assert len(result.trending_cryptos) > 0

    def test_filter_by_cryptocurrency(self, analyzer, sample_posts):
        """Test filtering by specific cryptocurrencies."""
        result = analyzer.analyze_posts(sample_posts, cryptocurrencies=["bitcoin"])
        assert "bitcoin" in result.cryptocurrencies
        # Other cryptos should not be included when filtering
        # (only posts mentioning filtered cryptos are analyzed)

    def test_empty_posts(self, analyzer):
        """Test handling of empty posts list."""
        result = analyzer.analyze_posts([])
        assert result.total_posts_analyzed == 0
        assert len(result.cryptocurrencies) == 0

    def test_sentiment_timeline(self, analyzer, sample_posts):
        """Test sentiment timeline generation."""
        timeline = analyzer.get_sentiment_timeline(
            sample_posts, "bitcoin", interval="hour"
        )
        assert isinstance(timeline, dict)

    def test_platform_comparison(self, analyzer, sample_posts):
        """Test platform comparison."""
        comparison = analyzer.compare_platforms(sample_posts, "bitcoin")
        assert isinstance(comparison, dict)


class TestCryptoSentiment:
    """Test cases for CryptoSentiment dataclass."""

    def test_to_dict(self):
        """Test to_dict method."""
        cs = CryptoSentiment(
            cryptocurrency="bitcoin",
            total_mentions=100,
            mean_sentiment=0.5,
            positive_ratio=0.6,
            negative_ratio=0.2,
            neutral_ratio=0.2,
            trending_score=0.8,
        )
        result = cs.to_dict()
        assert result["cryptocurrency"] == "bitcoin"
        assert result["total_mentions"] == 100

    def test_overall_label(self):
        """Test overall sentiment label."""
        cs = CryptoSentiment(
            cryptocurrency="bitcoin",
            total_mentions=100,
            mean_sentiment=0.7,
        )
        assert cs._get_overall_label() == "very_bullish"

        cs.mean_sentiment = -0.7
        assert cs._get_overall_label() == "very_bearish"


class TestMarketSentiment:
    """Test cases for MarketSentiment dataclass."""

    def test_to_dict(self):
        """Test to_dict method."""
        ms = MarketSentiment(
            timestamp=datetime.now(),
            total_posts_analyzed=500,
            overall_sentiment=0.3,
            market_mood="bullish",
            fear_greed_index=65.0,
            trending_cryptos=["bitcoin", "ethereum"],
        )
        result = ms.to_dict()
        assert result["total_posts_analyzed"] == 500
        assert result["market_mood"] == "bullish"
        assert "timestamp" in result
