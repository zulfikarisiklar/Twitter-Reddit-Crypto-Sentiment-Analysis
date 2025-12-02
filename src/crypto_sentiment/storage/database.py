"""Database operations for storing and retrieving sentiment data."""

from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any
from pathlib import Path

from sqlalchemy import create_engine, func, desc
from sqlalchemy.orm import sessionmaker, Session

from crypto_sentiment.storage.models import (
    Base,
    Post,
    SentimentResult,
    CryptoSnapshot,
    MarketSnapshot,
)
from crypto_sentiment.collectors.base import CollectedPost
from crypto_sentiment.analyzers.sentiment import SentimentScore
from crypto_sentiment.analyzers.crypto_analyzer import CryptoSentiment, MarketSentiment
from crypto_sentiment.utils.logger import LoggerMixin


class Database(LoggerMixin):
    """Database manager for crypto sentiment data."""

    def __init__(self, database_url: str = "sqlite:///data/crypto_sentiment.db"):
        """Initialize database connection.

        Args:
            database_url: SQLAlchemy database URL
        """
        # Ensure data directory exists for SQLite
        if database_url.startswith("sqlite:///"):
            db_path = database_url.replace("sqlite:///", "")
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        self.engine = create_engine(database_url, echo=False)
        self.SessionLocal = sessionmaker(bind=self.engine)
        self._create_tables()

    def _create_tables(self):
        """Create all database tables."""
        Base.metadata.create_all(self.engine)
        self.logger.info("Database tables created/verified")

    def get_session(self) -> Session:
        """Get a new database session."""
        return self.SessionLocal()

    def save_post(
        self,
        post: CollectedPost,
        sentiment: Optional[SentimentScore] = None,
    ) -> Optional[Post]:
        """Save a collected post to the database.

        Args:
            post: Collected post to save
            sentiment: Optional sentiment analysis result

        Returns:
            Saved Post object or None if duplicate
        """
        with self.get_session() as session:
            # Check for existing post
            existing = session.query(Post).filter_by(external_id=post.id).first()
            if existing:
                return existing

            db_post = Post(
                external_id=post.id,
                platform=post.platform,
                content=post.content,
                author=post.author,
                created_at=post.created_at,
                url=post.url,
                likes=post.likes,
                shares=post.shares,
                comments=post.comments,
                hashtags=post.hashtags,
                mentions=post.mentions,
                cryptocurrencies=post.cryptocurrencies,
                raw_data=post.raw_data,
            )
            session.add(db_post)

            if sentiment:
                sentiment_result = SentimentResult(
                    post=db_post,
                    model=sentiment.model,
                    compound=sentiment.compound,
                    positive=sentiment.positive,
                    negative=sentiment.negative,
                    neutral=sentiment.neutral,
                    label=sentiment.label.value,
                    confidence=sentiment.confidence,
                )
                session.add(sentiment_result)

            session.commit()
            session.refresh(db_post)
            return db_post

    def save_posts_batch(
        self,
        posts: List[CollectedPost],
        sentiments: Optional[List[SentimentScore]] = None,
    ) -> int:
        """Save multiple posts in a batch.

        Args:
            posts: List of collected posts
            sentiments: Optional list of sentiment scores (parallel to posts)

        Returns:
            Number of posts saved
        """
        saved_count = 0
        sentiments = sentiments or [None] * len(posts)

        with self.get_session() as session:
            for post, sentiment in zip(posts, sentiments):
                # Check for existing
                existing = session.query(Post).filter_by(external_id=post.id).first()
                if existing:
                    continue

                db_post = Post(
                    external_id=post.id,
                    platform=post.platform,
                    content=post.content,
                    author=post.author,
                    created_at=post.created_at,
                    url=post.url,
                    likes=post.likes,
                    shares=post.shares,
                    comments=post.comments,
                    hashtags=post.hashtags,
                    mentions=post.mentions,
                    cryptocurrencies=post.cryptocurrencies,
                    raw_data=post.raw_data,
                )
                session.add(db_post)

                if sentiment:
                    sentiment_result = SentimentResult(
                        post=db_post,
                        model=sentiment.model,
                        compound=sentiment.compound,
                        positive=sentiment.positive,
                        negative=sentiment.negative,
                        neutral=sentiment.neutral,
                        label=sentiment.label.value,
                        confidence=sentiment.confidence,
                    )
                    session.add(sentiment_result)

                saved_count += 1

            session.commit()

        self.logger.info(f"Saved {saved_count} new posts to database")
        return saved_count

    def save_crypto_snapshot(self, crypto_sentiment: CryptoSentiment) -> CryptoSnapshot:
        """Save a cryptocurrency sentiment snapshot.

        Args:
            crypto_sentiment: CryptoSentiment analysis result

        Returns:
            Saved CryptoSnapshot object
        """
        with self.get_session() as session:
            snapshot = CryptoSnapshot(
                cryptocurrency=crypto_sentiment.cryptocurrency,
                total_mentions=crypto_sentiment.total_mentions,
                mean_sentiment=crypto_sentiment.mean_sentiment,
                positive_ratio=crypto_sentiment.positive_ratio,
                negative_ratio=crypto_sentiment.negative_ratio,
                neutral_ratio=crypto_sentiment.neutral_ratio,
                trending_score=crypto_sentiment.trending_score,
                platform_breakdown=crypto_sentiment.platform_breakdown,
                hourly_sentiment=crypto_sentiment.hourly_sentiment,
            )
            session.add(snapshot)
            session.commit()
            session.refresh(snapshot)
            return snapshot

    def save_market_snapshot(self, market_sentiment: MarketSentiment) -> MarketSnapshot:
        """Save a market sentiment snapshot.

        Args:
            market_sentiment: MarketSentiment analysis result

        Returns:
            Saved MarketSnapshot object
        """
        with self.get_session() as session:
            snapshot = MarketSnapshot(
                snapshot_time=market_sentiment.timestamp,
                total_posts=market_sentiment.total_posts_analyzed,
                overall_sentiment=market_sentiment.overall_sentiment,
                market_mood=market_sentiment.market_mood,
                fear_greed_index=market_sentiment.fear_greed_index,
                trending_cryptos=market_sentiment.trending_cryptos,
                top_gainers=market_sentiment.top_gainers_sentiment,
                top_losers=market_sentiment.top_losers_sentiment,
            )
            session.add(snapshot)
            session.commit()
            session.refresh(snapshot)

            # Save individual crypto snapshots
            for crypto_sentiment in market_sentiment.cryptocurrencies.values():
                self.save_crypto_snapshot(crypto_sentiment)

            return snapshot

    def get_posts(
        self,
        platform: Optional[str] = None,
        cryptocurrency: Optional[str] = None,
        since: Optional[datetime] = None,
        until: Optional[datetime] = None,
        limit: int = 100,
    ) -> List[Post]:
        """Query posts from database.

        Args:
            platform: Filter by platform
            cryptocurrency: Filter by cryptocurrency
            since: Posts after this datetime
            until: Posts before this datetime
            limit: Maximum number of posts

        Returns:
            List of Post objects
        """
        with self.get_session() as session:
            query = session.query(Post)

            if platform:
                query = query.filter(Post.platform == platform)

            if cryptocurrency:
                query = query.filter(
                    Post.cryptocurrencies.contains([cryptocurrency])
                )

            if since:
                query = query.filter(Post.created_at >= since)

            if until:
                query = query.filter(Post.created_at <= until)

            posts = query.order_by(desc(Post.created_at)).limit(limit).all()
            return posts

    def get_sentiment_stats(
        self,
        cryptocurrency: Optional[str] = None,
        platform: Optional[str] = None,
        days: int = 7,
    ) -> Dict[str, Any]:
        """Get aggregate sentiment statistics.

        Args:
            cryptocurrency: Filter by cryptocurrency
            platform: Filter by platform
            days: Number of days to analyze

        Returns:
            Dictionary with sentiment statistics
        """
        since = datetime.utcnow() - timedelta(days=days)

        with self.get_session() as session:
            query = session.query(
                func.count(SentimentResult.id).label("count"),
                func.avg(SentimentResult.compound).label("avg_compound"),
                func.avg(SentimentResult.positive).label("avg_positive"),
                func.avg(SentimentResult.negative).label("avg_negative"),
            ).join(Post)

            if cryptocurrency:
                query = query.filter(Post.cryptocurrencies.contains([cryptocurrency]))

            if platform:
                query = query.filter(Post.platform == platform)

            query = query.filter(Post.created_at >= since)

            result = query.first()

            # Get label distribution
            labels_query = session.query(
                SentimentResult.label,
                func.count(SentimentResult.id),
            ).join(Post).filter(Post.created_at >= since)

            if cryptocurrency:
                labels_query = labels_query.filter(
                    Post.cryptocurrencies.contains([cryptocurrency])
                )

            if platform:
                labels_query = labels_query.filter(Post.platform == platform)

            label_dist = dict(labels_query.group_by(SentimentResult.label).all())

            return {
                "total_posts": result.count or 0,
                "avg_sentiment": round(result.avg_compound or 0, 4),
                "avg_positive": round(result.avg_positive or 0, 4),
                "avg_negative": round(result.avg_negative or 0, 4),
                "label_distribution": label_dist,
                "period_days": days,
            }

    def get_crypto_history(
        self,
        cryptocurrency: str,
        days: int = 30,
    ) -> List[CryptoSnapshot]:
        """Get historical sentiment snapshots for a cryptocurrency.

        Args:
            cryptocurrency: Cryptocurrency name
            days: Number of days of history

        Returns:
            List of CryptoSnapshot objects
        """
        since = datetime.utcnow() - timedelta(days=days)

        with self.get_session() as session:
            snapshots = (
                session.query(CryptoSnapshot)
                .filter(CryptoSnapshot.cryptocurrency == cryptocurrency)
                .filter(CryptoSnapshot.snapshot_time >= since)
                .order_by(CryptoSnapshot.snapshot_time)
                .all()
            )
            return snapshots

    def get_market_history(self, days: int = 30) -> List[MarketSnapshot]:
        """Get historical market sentiment snapshots.

        Args:
            days: Number of days of history

        Returns:
            List of MarketSnapshot objects
        """
        since = datetime.utcnow() - timedelta(days=days)

        with self.get_session() as session:
            snapshots = (
                session.query(MarketSnapshot)
                .filter(MarketSnapshot.snapshot_time >= since)
                .order_by(MarketSnapshot.snapshot_time)
                .all()
            )
            return snapshots

    def get_trending_cryptocurrencies(self, limit: int = 10) -> List[Dict]:
        """Get currently trending cryptocurrencies.

        Args:
            limit: Number of cryptocurrencies to return

        Returns:
            List of trending cryptocurrency data
        """
        with self.get_session() as session:
            # Get latest snapshots for each cryptocurrency
            subquery = (
                session.query(
                    CryptoSnapshot.cryptocurrency,
                    func.max(CryptoSnapshot.snapshot_time).label("max_time"),
                )
                .group_by(CryptoSnapshot.cryptocurrency)
                .subquery()
            )

            latest = (
                session.query(CryptoSnapshot)
                .join(
                    subquery,
                    (CryptoSnapshot.cryptocurrency == subquery.c.cryptocurrency)
                    & (CryptoSnapshot.snapshot_time == subquery.c.max_time),
                )
                .order_by(desc(CryptoSnapshot.trending_score))
                .limit(limit)
                .all()
            )

            return [s.to_dict() for s in latest]

    def cleanup_old_data(self, days: int = 90) -> int:
        """Remove data older than specified days.

        Args:
            days: Remove data older than this many days

        Returns:
            Number of records deleted
        """
        cutoff = datetime.utcnow() - timedelta(days=days)
        deleted = 0

        with self.get_session() as session:
            # Delete old posts (cascades to sentiment results)
            deleted += session.query(Post).filter(Post.created_at < cutoff).delete()

            # Delete old snapshots
            deleted += (
                session.query(CryptoSnapshot)
                .filter(CryptoSnapshot.snapshot_time < cutoff)
                .delete()
            )
            deleted += (
                session.query(MarketSnapshot)
                .filter(MarketSnapshot.snapshot_time < cutoff)
                .delete()
            )

            session.commit()

        self.logger.info(f"Cleaned up {deleted} old records")
        return deleted
