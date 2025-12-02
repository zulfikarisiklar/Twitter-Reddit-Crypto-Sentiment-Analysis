"""Sentiment analysis engine for cryptocurrency content."""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from crypto_sentiment.utils.text_processor import TextProcessor
from crypto_sentiment.utils.logger import LoggerMixin


class SentimentLabel(Enum):
    """Sentiment classification labels."""

    VERY_NEGATIVE = "very_negative"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    POSITIVE = "positive"
    VERY_POSITIVE = "very_positive"


@dataclass
class SentimentScore:
    """Data class representing sentiment analysis results."""

    text: str
    compound: float
    positive: float
    negative: float
    neutral: float
    label: SentimentLabel
    confidence: float
    model: str

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "text": self.text[:100] + "..." if len(self.text) > 100 else self.text,
            "compound": round(self.compound, 4),
            "positive": round(self.positive, 4),
            "negative": round(self.negative, 4),
            "neutral": round(self.neutral, 4),
            "label": self.label.value,
            "confidence": round(self.confidence, 4),
            "model": self.model,
        }

    @property
    def is_positive(self) -> bool:
        """Check if sentiment is positive."""
        return self.label in (SentimentLabel.POSITIVE, SentimentLabel.VERY_POSITIVE)

    @property
    def is_negative(self) -> bool:
        """Check if sentiment is negative."""
        return self.label in (SentimentLabel.NEGATIVE, SentimentLabel.VERY_NEGATIVE)

    @property
    def is_neutral(self) -> bool:
        """Check if sentiment is neutral."""
        return self.label == SentimentLabel.NEUTRAL


class SentimentAnalyzer(LoggerMixin):
    """Multi-model sentiment analyzer for text content."""

    # Thresholds for sentiment classification
    THRESHOLDS = {
        "very_negative": -0.6,
        "negative": -0.2,
        "neutral": 0.2,
        "positive": 0.6,
    }

    def __init__(
        self,
        model: str = "vader",
        preprocess: bool = True,
    ):
        """Initialize sentiment analyzer.

        Args:
            model: Sentiment model to use ('vader', 'textblob', 'ensemble')
            preprocess: Whether to preprocess text before analysis
        """
        self.model = model.lower()
        self.preprocess = preprocess
        self.text_processor = TextProcessor()

        # Initialize VADER analyzer
        self.vader = SentimentIntensityAnalyzer()

        # Add crypto-specific lexicon to VADER
        self._add_crypto_lexicon()

        self.logger.info(f"Initialized sentiment analyzer with model: {self.model}")

    def _add_crypto_lexicon(self):
        """Add cryptocurrency-specific terms to VADER lexicon."""
        crypto_lexicon = {
            # Positive terms
            "bullish": 2.5,
            "moon": 2.0,
            "mooning": 2.5,
            "hodl": 1.5,
            "diamond hands": 2.0,
            "ath": 2.0,
            "breakout": 1.8,
            "pump": 1.5,
            "rally": 1.8,
            "accumulate": 1.2,
            "undervalued": 1.5,
            "adoption": 1.5,
            "partnership": 1.3,
            "wagmi": 2.0,
            "lfg": 1.8,
            "gem": 1.5,
            "bullrun": 2.5,
            # Negative terms
            "bearish": -2.5,
            "dump": -2.0,
            "dumping": -2.5,
            "rekt": -2.5,
            "crash": -2.5,
            "scam": -3.0,
            "rugpull": -3.5,
            "rug": -3.0,
            "fud": -1.5,
            "paper hands": -1.5,
            "ponzi": -3.0,
            "bubble": -1.5,
            "overvalued": -1.5,
            "sell": -0.8,
            "ngmi": -2.0,
            "dead": -2.0,
            "bleeding": -2.0,
            # Neutral/context-dependent
            "whale": 0.5,
            "dyor": 0.0,
            "nfa": 0.0,
        }

        self.vader.lexicon.update(crypto_lexicon)

    def _classify_compound(self, compound: float) -> Tuple[SentimentLabel, float]:
        """Classify compound score into sentiment label.

        Args:
            compound: Compound sentiment score (-1 to 1)

        Returns:
            Tuple of (SentimentLabel, confidence)
        """
        if compound <= self.THRESHOLDS["very_negative"]:
            return SentimentLabel.VERY_NEGATIVE, abs(compound)
        elif compound <= self.THRESHOLDS["negative"]:
            return SentimentLabel.NEGATIVE, abs(compound)
        elif compound <= self.THRESHOLDS["neutral"]:
            return SentimentLabel.NEUTRAL, 1 - abs(compound)
        elif compound <= self.THRESHOLDS["positive"]:
            return SentimentLabel.POSITIVE, compound
        else:
            return SentimentLabel.VERY_POSITIVE, compound

    def analyze_vader(self, text: str) -> SentimentScore:
        """Analyze sentiment using VADER.

        Args:
            text: Text to analyze

        Returns:
            SentimentScore with VADER results
        """
        if self.preprocess:
            text = self.text_processor.clean(text)

        scores = self.vader.polarity_scores(text)
        label, confidence = self._classify_compound(scores["compound"])

        return SentimentScore(
            text=text,
            compound=scores["compound"],
            positive=scores["pos"],
            negative=scores["neg"],
            neutral=scores["neu"],
            label=label,
            confidence=confidence,
            model="vader",
        )

    def analyze_textblob(self, text: str) -> SentimentScore:
        """Analyze sentiment using TextBlob.

        Args:
            text: Text to analyze

        Returns:
            SentimentScore with TextBlob results
        """
        if self.preprocess:
            text = self.text_processor.clean(text)

        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity

        label, confidence = self._classify_compound(polarity)

        # TextBlob only gives polarity, estimate other values
        if polarity > 0:
            positive = abs(polarity)
            negative = 0.0
        else:
            positive = 0.0
            negative = abs(polarity)
        neutral = 1 - abs(polarity)

        return SentimentScore(
            text=text,
            compound=polarity,
            positive=positive,
            negative=negative,
            neutral=neutral,
            label=label,
            confidence=confidence * (1 - subjectivity * 0.5),
            model="textblob",
        )

    def analyze_ensemble(self, text: str) -> SentimentScore:
        """Analyze sentiment using ensemble of models.

        Args:
            text: Text to analyze

        Returns:
            SentimentScore with averaged results
        """
        vader_result = self.analyze_vader(text)
        textblob_result = self.analyze_textblob(text)

        # Average the scores
        compound = (vader_result.compound + textblob_result.compound) / 2
        positive = (vader_result.positive + textblob_result.positive) / 2
        negative = (vader_result.negative + textblob_result.negative) / 2
        neutral = (vader_result.neutral + textblob_result.neutral) / 2
        confidence = (vader_result.confidence + textblob_result.confidence) / 2

        label, _ = self._classify_compound(compound)

        return SentimentScore(
            text=text,
            compound=compound,
            positive=positive,
            negative=negative,
            neutral=neutral,
            label=label,
            confidence=confidence,
            model="ensemble",
        )

    def analyze(self, text: str) -> SentimentScore:
        """Analyze sentiment using the configured model.

        Args:
            text: Text to analyze

        Returns:
            SentimentScore with analysis results
        """
        if not text or not text.strip():
            return SentimentScore(
                text="",
                compound=0.0,
                positive=0.0,
                negative=0.0,
                neutral=1.0,
                label=SentimentLabel.NEUTRAL,
                confidence=0.0,
                model=self.model,
            )

        if self.model == "vader":
            return self.analyze_vader(text)
        elif self.model == "textblob":
            return self.analyze_textblob(text)
        elif self.model == "ensemble":
            return self.analyze_ensemble(text)
        else:
            self.logger.warning(f"Unknown model {self.model}, using VADER")
            return self.analyze_vader(text)

    def analyze_batch(self, texts: List[str]) -> List[SentimentScore]:
        """Analyze sentiment for multiple texts.

        Args:
            texts: List of texts to analyze

        Returns:
            List of SentimentScore objects
        """
        return [self.analyze(text) for text in texts]

    def get_aggregate_sentiment(
        self, scores: List[SentimentScore]
    ) -> Dict[str, float]:
        """Calculate aggregate sentiment statistics.

        Args:
            scores: List of sentiment scores

        Returns:
            Dictionary with aggregate statistics
        """
        if not scores:
            return {
                "count": 0,
                "mean_compound": 0.0,
                "mean_positive": 0.0,
                "mean_negative": 0.0,
                "mean_neutral": 0.0,
                "positive_ratio": 0.0,
                "negative_ratio": 0.0,
                "neutral_ratio": 0.0,
            }

        count = len(scores)
        positive_count = sum(1 for s in scores if s.is_positive)
        negative_count = sum(1 for s in scores if s.is_negative)
        neutral_count = sum(1 for s in scores if s.is_neutral)

        return {
            "count": count,
            "mean_compound": sum(s.compound for s in scores) / count,
            "mean_positive": sum(s.positive for s in scores) / count,
            "mean_negative": sum(s.negative for s in scores) / count,
            "mean_neutral": sum(s.neutral for s in scores) / count,
            "positive_ratio": positive_count / count,
            "negative_ratio": negative_count / count,
            "neutral_ratio": neutral_count / count,
            "positive_count": positive_count,
            "negative_count": negative_count,
            "neutral_count": neutral_count,
        }
