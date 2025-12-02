"""Cryptocurrency-specific sentiment analyzer with market context."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional
from collections import defaultdict

from crypto_sentiment.analyzers.sentiment import SentimentAnalyzer, SentimentScore
from crypto_sentiment.collectors.base import CollectedPost
from crypto_sentiment.utils.text_processor import TextProcessor
from crypto_sentiment.utils.logger import LoggerMixin


@dataclass
class CryptoSentiment:
    """Sentiment analysis result for a specific cryptocurrency."""

    cryptocurrency: str
    total_mentions: int
    sentiment_scores: List[SentimentScore] = field(default_factory=list)
    mean_sentiment: float = 0.0
    positive_ratio: float = 0.0
    negative_ratio: float = 0.0
    neutral_ratio: float = 0.0
    trending_score: float = 0.0
    top_positive_posts: List[Dict] = field(default_factory=list)
    top_negative_posts: List[Dict] = field(default_factory=list)
    hourly_sentiment: Dict[str, float] = field(default_factory=dict)
    platform_breakdown: Dict[str, Dict] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "cryptocurrency": self.cryptocurrency,
            "total_mentions": self.total_mentions,
            "mean_sentiment": round(self.mean_sentiment, 4),
            "positive_ratio": round(self.positive_ratio, 4),
            "negative_ratio": round(self.negative_ratio, 4),
            "neutral_ratio": round(self.neutral_ratio, 4),
            "trending_score": round(self.trending_score, 4),
            "sentiment_label": self._get_overall_label(),
            "platform_breakdown": self.platform_breakdown,
        }

    def _get_overall_label(self) -> str:
        """Get overall sentiment label based on mean sentiment."""
        if self.mean_sentiment >= 0.6:
            return "very_bullish"
        elif self.mean_sentiment >= 0.2:
            return "bullish"
        elif self.mean_sentiment >= -0.2:
            return "neutral"
        elif self.mean_sentiment >= -0.6:
            return "bearish"
        else:
            return "very_bearish"


@dataclass
class MarketSentiment:
    """Overall market sentiment across all cryptocurrencies."""

    timestamp: datetime
    total_posts_analyzed: int
    cryptocurrencies: Dict[str, CryptoSentiment] = field(default_factory=dict)
    overall_sentiment: float = 0.0
    market_mood: str = "neutral"
    fear_greed_index: float = 50.0
    trending_cryptos: List[str] = field(default_factory=list)
    top_gainers_sentiment: List[str] = field(default_factory=list)
    top_losers_sentiment: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "timestamp": self.timestamp.isoformat(),
            "total_posts_analyzed": self.total_posts_analyzed,
            "overall_sentiment": round(self.overall_sentiment, 4),
            "market_mood": self.market_mood,
            "fear_greed_index": round(self.fear_greed_index, 2),
            "trending_cryptos": self.trending_cryptos[:10],
            "cryptocurrencies": {
                k: v.to_dict() for k, v in self.cryptocurrencies.items()
            },
        }


class CryptoSentimentAnalyzer(LoggerMixin):
    """Advanced cryptocurrency sentiment analyzer."""

    def __init__(
        self,
        model: str = "vader",
        min_mentions: int = 5,
    ):
        """Initialize crypto sentiment analyzer.

        Args:
            model: Base sentiment model to use
            min_mentions: Minimum mentions to include in analysis
        """
        self.sentiment_analyzer = SentimentAnalyzer(model=model)
        self.text_processor = TextProcessor()
        self.min_mentions = min_mentions

    def analyze_posts(
        self,
        posts: List[CollectedPost],
        cryptocurrencies: Optional[List[str]] = None,
    ) -> MarketSentiment:
        """Analyze sentiment across collected posts.

        Args:
            posts: List of collected social media posts
            cryptocurrencies: Optional filter for specific cryptocurrencies

        Returns:
            MarketSentiment with analysis results
        """
        if not posts:
            return MarketSentiment(
                timestamp=datetime.now(),
                total_posts_analyzed=0,
            )

        # Group posts by cryptocurrency
        crypto_posts: Dict[str, List[CollectedPost]] = defaultdict(list)

        for post in posts:
            # Extract cryptocurrencies from post
            mentioned = post.cryptocurrencies
            if not mentioned:
                mentioned = self.text_processor.extract_cryptocurrencies(post.content)

            # Filter if specific cryptos requested
            if cryptocurrencies:
                mentioned = [c for c in mentioned if c in cryptocurrencies]

            for crypto in mentioned:
                crypto_posts[crypto].append(post)

        # Analyze each cryptocurrency
        crypto_sentiments: Dict[str, CryptoSentiment] = {}

        for crypto, crypto_post_list in crypto_posts.items():
            if len(crypto_post_list) < self.min_mentions:
                continue

            sentiment = self._analyze_cryptocurrency(crypto, crypto_post_list)
            crypto_sentiments[crypto] = sentiment

        # Calculate overall market sentiment
        market_sentiment = self._calculate_market_sentiment(
            crypto_sentiments, len(posts)
        )

        self.logger.info(
            f"Analyzed {len(posts)} posts across {len(crypto_sentiments)} cryptocurrencies"
        )

        return market_sentiment

    def _analyze_cryptocurrency(
        self,
        crypto: str,
        posts: List[CollectedPost],
    ) -> CryptoSentiment:
        """Analyze sentiment for a single cryptocurrency.

        Args:
            crypto: Cryptocurrency name
            posts: Posts mentioning this cryptocurrency

        Returns:
            CryptoSentiment analysis result
        """
        sentiment_scores = []
        platform_scores: Dict[str, List[SentimentScore]] = defaultdict(list)
        hourly_scores: Dict[str, List[float]] = defaultdict(list)

        for post in posts:
            score = self.sentiment_analyzer.analyze(post.content)
            sentiment_scores.append(score)
            platform_scores[post.platform].append(score)

            # Group by hour
            hour_key = post.created_at.strftime("%Y-%m-%d %H:00")
            hourly_scores[hour_key].append(score.compound)

        # Calculate aggregate statistics
        aggregate = self.sentiment_analyzer.get_aggregate_sentiment(sentiment_scores)

        # Calculate trending score (based on volume and sentiment)
        volume_score = min(len(posts) / 100, 1.0)
        sentiment_magnitude = abs(aggregate["mean_compound"])
        trending_score = (volume_score * 0.4 + sentiment_magnitude * 0.6)

        # Get top positive and negative posts
        scored_posts = [
            (post, self.sentiment_analyzer.analyze(post.content))
            for post in posts
        ]
        scored_posts.sort(key=lambda x: x[1].compound, reverse=True)

        top_positive = [
            {"content": p.content[:200], "score": s.compound, "url": p.url}
            for p, s in scored_posts[:5]
            if s.compound > 0
        ]
        top_negative = [
            {"content": p.content[:200], "score": s.compound, "url": p.url}
            for p, s in scored_posts[-5:]
            if s.compound < 0
        ]

        # Calculate platform breakdown
        platform_breakdown = {}
        for platform, scores in platform_scores.items():
            platform_agg = self.sentiment_analyzer.get_aggregate_sentiment(scores)
            platform_breakdown[platform] = {
                "count": len(scores),
                "mean_sentiment": platform_agg["mean_compound"],
                "positive_ratio": platform_agg["positive_ratio"],
            }

        # Calculate hourly sentiment
        hourly_sentiment = {
            hour: sum(scores) / len(scores)
            for hour, scores in hourly_scores.items()
        }

        return CryptoSentiment(
            cryptocurrency=crypto,
            total_mentions=len(posts),
            sentiment_scores=sentiment_scores,
            mean_sentiment=aggregate["mean_compound"],
            positive_ratio=aggregate["positive_ratio"],
            negative_ratio=aggregate["negative_ratio"],
            neutral_ratio=aggregate["neutral_ratio"],
            trending_score=trending_score,
            top_positive_posts=top_positive,
            top_negative_posts=top_negative,
            hourly_sentiment=hourly_sentiment,
            platform_breakdown=platform_breakdown,
        )

    def _calculate_market_sentiment(
        self,
        crypto_sentiments: Dict[str, CryptoSentiment],
        total_posts: int,
    ) -> MarketSentiment:
        """Calculate overall market sentiment.

        Args:
            crypto_sentiments: Sentiment for each cryptocurrency
            total_posts: Total number of posts analyzed

        Returns:
            MarketSentiment with overall analysis
        """
        if not crypto_sentiments:
            return MarketSentiment(
                timestamp=datetime.now(),
                total_posts_analyzed=total_posts,
            )

        # Calculate weighted average sentiment
        total_mentions = sum(cs.total_mentions for cs in crypto_sentiments.values())
        weighted_sentiment = sum(
            cs.mean_sentiment * cs.total_mentions
            for cs in crypto_sentiments.values()
        ) / total_mentions if total_mentions > 0 else 0

        # Determine market mood
        if weighted_sentiment >= 0.4:
            market_mood = "extremely_bullish"
        elif weighted_sentiment >= 0.2:
            market_mood = "bullish"
        elif weighted_sentiment >= -0.2:
            market_mood = "neutral"
        elif weighted_sentiment >= -0.4:
            market_mood = "bearish"
        else:
            market_mood = "extremely_bearish"

        # Calculate fear/greed index (0-100 scale)
        fear_greed = (weighted_sentiment + 1) * 50

        # Get trending cryptocurrencies (by volume and sentiment)
        trending = sorted(
            crypto_sentiments.values(),
            key=lambda x: x.trending_score,
            reverse=True,
        )
        trending_cryptos = [cs.cryptocurrency for cs in trending]

        # Get sentiment gainers and losers
        by_sentiment = sorted(
            crypto_sentiments.values(),
            key=lambda x: x.mean_sentiment,
            reverse=True,
        )
        top_gainers = [cs.cryptocurrency for cs in by_sentiment[:5]]
        top_losers = [cs.cryptocurrency for cs in by_sentiment[-5:]]

        return MarketSentiment(
            timestamp=datetime.now(),
            total_posts_analyzed=total_posts,
            cryptocurrencies=crypto_sentiments,
            overall_sentiment=weighted_sentiment,
            market_mood=market_mood,
            fear_greed_index=fear_greed,
            trending_cryptos=trending_cryptos,
            top_gainers_sentiment=top_gainers,
            top_losers_sentiment=top_losers,
        )

    def compare_platforms(
        self,
        posts: List[CollectedPost],
        cryptocurrency: str,
    ) -> Dict[str, Dict]:
        """Compare sentiment across different platforms for a cryptocurrency.

        Args:
            posts: Collected posts
            cryptocurrency: Cryptocurrency to analyze

        Returns:
            Dictionary with platform comparison
        """
        platform_posts: Dict[str, List[CollectedPost]] = defaultdict(list)

        for post in posts:
            if cryptocurrency in post.cryptocurrencies:
                platform_posts[post.platform].append(post)

        comparison = {}
        for platform, platform_post_list in platform_posts.items():
            scores = [
                self.sentiment_analyzer.analyze(p.content)
                for p in platform_post_list
            ]
            aggregate = self.sentiment_analyzer.get_aggregate_sentiment(scores)
            comparison[platform] = {
                "post_count": len(platform_post_list),
                "mean_sentiment": aggregate["mean_compound"],
                "positive_ratio": aggregate["positive_ratio"],
                "negative_ratio": aggregate["negative_ratio"],
            }

        return comparison

    def get_sentiment_timeline(
        self,
        posts: List[CollectedPost],
        cryptocurrency: str,
        interval: str = "hour",
    ) -> Dict[str, float]:
        """Get sentiment over time for a cryptocurrency.

        Args:
            posts: Collected posts
            cryptocurrency: Cryptocurrency to analyze
            interval: Time interval ('hour', 'day')

        Returns:
            Dictionary with timestamp -> sentiment mapping
        """
        timeline: Dict[str, List[float]] = defaultdict(list)

        for post in posts:
            if cryptocurrency not in post.cryptocurrencies:
                continue

            if interval == "hour":
                key = post.created_at.strftime("%Y-%m-%d %H:00")
            else:
                key = post.created_at.strftime("%Y-%m-%d")

            score = self.sentiment_analyzer.analyze(post.content)
            timeline[key].append(score.compound)

        return {
            key: sum(scores) / len(scores)
            for key, scores in sorted(timeline.items())
        }
