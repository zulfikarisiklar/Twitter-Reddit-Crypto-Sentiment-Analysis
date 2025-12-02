"""Tests for the sentiment analysis module."""

import pytest
from crypto_sentiment.analyzers.sentiment import (
    SentimentAnalyzer,
    SentimentScore,
    SentimentLabel,
)


class TestSentimentAnalyzer:
    """Test cases for SentimentAnalyzer."""

    @pytest.fixture
    def analyzer(self):
        """Create analyzer instance."""
        return SentimentAnalyzer(model="vader")

    def test_positive_sentiment(self, analyzer):
        """Test positive sentiment detection."""
        result = analyzer.analyze("Bitcoin is amazing! Going to the moon!")
        assert result.compound > 0
        assert result.is_positive

    def test_negative_sentiment(self, analyzer):
        """Test negative sentiment detection."""
        result = analyzer.analyze("Crypto crash! Everything is dumping badly!")
        assert result.compound < 0
        assert result.is_negative

    def test_neutral_sentiment(self, analyzer):
        """Test neutral sentiment detection."""
        result = analyzer.analyze("Bitcoin price is stable today.")
        assert result.label == SentimentLabel.NEUTRAL or abs(result.compound) < 0.3

    def test_crypto_lexicon_bullish(self, analyzer):
        """Test crypto-specific bullish terms."""
        result = analyzer.analyze("Very bullish on ETH! HODL diamond hands!")
        assert result.compound > 0.3

    def test_crypto_lexicon_bearish(self, analyzer):
        """Test crypto-specific bearish terms."""
        result = analyzer.analyze("Got rekt on that rugpull. Total scam.")
        assert result.compound < -0.3

    def test_empty_text(self, analyzer):
        """Test handling of empty text."""
        result = analyzer.analyze("")
        assert result.compound == 0.0
        assert result.label == SentimentLabel.NEUTRAL

    def test_batch_analysis(self, analyzer):
        """Test batch analysis."""
        texts = [
            "Bitcoin is great!",
            "Crypto is crashing!",
            "Just bought some ETH.",
        ]
        results = analyzer.analyze_batch(texts)
        assert len(results) == 3
        assert all(isinstance(r, SentimentScore) for r in results)

    def test_aggregate_sentiment(self, analyzer):
        """Test aggregate sentiment calculation."""
        texts = [
            "Bitcoin is great!",
            "ETH is amazing!",
            "Crypto is terrible.",
        ]
        results = analyzer.analyze_batch(texts)
        aggregate = analyzer.get_aggregate_sentiment(results)

        assert "count" in aggregate
        assert aggregate["count"] == 3
        assert "mean_compound" in aggregate
        assert "positive_ratio" in aggregate

    def test_textblob_model(self):
        """Test TextBlob model."""
        analyzer = SentimentAnalyzer(model="textblob")
        result = analyzer.analyze("I love cryptocurrency!")
        assert result.model == "textblob"
        assert result.compound > 0

    def test_ensemble_model(self):
        """Test ensemble model."""
        analyzer = SentimentAnalyzer(model="ensemble")
        result = analyzer.analyze("Bitcoin is fantastic!")
        assert result.model == "ensemble"

    def test_sentiment_score_to_dict(self, analyzer):
        """Test SentimentScore to_dict method."""
        result = analyzer.analyze("Test text")
        result_dict = result.to_dict()

        assert "compound" in result_dict
        assert "label" in result_dict
        assert "model" in result_dict


class TestSentimentScore:
    """Test cases for SentimentScore dataclass."""

    def test_is_positive(self):
        """Test is_positive property."""
        score = SentimentScore(
            text="test",
            compound=0.5,
            positive=0.7,
            negative=0.1,
            neutral=0.2,
            label=SentimentLabel.POSITIVE,
            confidence=0.8,
            model="vader",
        )
        assert score.is_positive
        assert not score.is_negative
        assert not score.is_neutral

    def test_is_negative(self):
        """Test is_negative property."""
        score = SentimentScore(
            text="test",
            compound=-0.5,
            positive=0.1,
            negative=0.7,
            neutral=0.2,
            label=SentimentLabel.NEGATIVE,
            confidence=0.8,
            model="vader",
        )
        assert not score.is_positive
        assert score.is_negative
        assert not score.is_neutral

    def test_is_neutral(self):
        """Test is_neutral property."""
        score = SentimentScore(
            text="test",
            compound=0.0,
            positive=0.2,
            negative=0.2,
            neutral=0.6,
            label=SentimentLabel.NEUTRAL,
            confidence=0.5,
            model="vader",
        )
        assert not score.is_positive
        assert not score.is_negative
        assert score.is_neutral
