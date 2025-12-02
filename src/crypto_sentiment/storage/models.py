"""SQLAlchemy models for storing sentiment analysis data."""

from datetime import datetime
from typing import Optional
from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    DateTime,
    Text,
    Boolean,
    JSON,
    ForeignKey,
    Index,
    create_engine,
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


class Post(Base):
    """Model for storing collected social media posts."""

    __tablename__ = "posts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    external_id = Column(String(100), unique=True, nullable=False)
    platform = Column(String(50), nullable=False)
    content = Column(Text, nullable=False)
    author = Column(String(255))
    created_at = Column(DateTime, nullable=False)
    collected_at = Column(DateTime, default=datetime.utcnow)
    url = Column(String(500))
    likes = Column(Integer, default=0)
    shares = Column(Integer, default=0)
    comments = Column(Integer, default=0)
    hashtags = Column(JSON, default=list)
    mentions = Column(JSON, default=list)
    cryptocurrencies = Column(JSON, default=list)
    raw_data = Column(JSON)

    # Relationships
    sentiment_result = relationship(
        "SentimentResult",
        back_populates="post",
        uselist=False,
        cascade="all, delete-orphan",
    )

    __table_args__ = (
        Index("ix_posts_platform", "platform"),
        Index("ix_posts_created_at", "created_at"),
        Index("ix_posts_platform_created", "platform", "created_at"),
    )

    def __repr__(self) -> str:
        return f"<Post(id={self.id}, platform={self.platform}, author={self.author})>"

    def to_dict(self) -> dict:
        """Convert model to dictionary."""
        return {
            "id": self.id,
            "external_id": self.external_id,
            "platform": self.platform,
            "content": self.content,
            "author": self.author,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "collected_at": self.collected_at.isoformat() if self.collected_at else None,
            "url": self.url,
            "likes": self.likes,
            "shares": self.shares,
            "comments": self.comments,
            "hashtags": self.hashtags,
            "mentions": self.mentions,
            "cryptocurrencies": self.cryptocurrencies,
        }


class SentimentResult(Base):
    """Model for storing sentiment analysis results."""

    __tablename__ = "sentiment_results"

    id = Column(Integer, primary_key=True, autoincrement=True)
    post_id = Column(Integer, ForeignKey("posts.id"), nullable=False)
    analyzed_at = Column(DateTime, default=datetime.utcnow)
    model = Column(String(50), nullable=False)
    compound = Column(Float, nullable=False)
    positive = Column(Float, nullable=False)
    negative = Column(Float, nullable=False)
    neutral = Column(Float, nullable=False)
    label = Column(String(50), nullable=False)
    confidence = Column(Float, nullable=False)

    # Relationship
    post = relationship("Post", back_populates="sentiment_result")

    __table_args__ = (
        Index("ix_sentiment_compound", "compound"),
        Index("ix_sentiment_label", "label"),
        Index("ix_sentiment_analyzed", "analyzed_at"),
    )

    def __repr__(self) -> str:
        return f"<SentimentResult(post_id={self.post_id}, label={self.label}, compound={self.compound})>"

    def to_dict(self) -> dict:
        """Convert model to dictionary."""
        return {
            "id": self.id,
            "post_id": self.post_id,
            "analyzed_at": self.analyzed_at.isoformat() if self.analyzed_at else None,
            "model": self.model,
            "compound": self.compound,
            "positive": self.positive,
            "negative": self.negative,
            "neutral": self.neutral,
            "label": self.label,
            "confidence": self.confidence,
        }


class CryptoSnapshot(Base):
    """Model for storing cryptocurrency sentiment snapshots."""

    __tablename__ = "crypto_snapshots"

    id = Column(Integer, primary_key=True, autoincrement=True)
    cryptocurrency = Column(String(100), nullable=False)
    snapshot_time = Column(DateTime, default=datetime.utcnow)
    total_mentions = Column(Integer, default=0)
    mean_sentiment = Column(Float)
    positive_ratio = Column(Float)
    negative_ratio = Column(Float)
    neutral_ratio = Column(Float)
    trending_score = Column(Float)
    platform_breakdown = Column(JSON)
    hourly_sentiment = Column(JSON)

    __table_args__ = (
        Index("ix_crypto_name", "cryptocurrency"),
        Index("ix_crypto_time", "snapshot_time"),
        Index("ix_crypto_name_time", "cryptocurrency", "snapshot_time"),
    )

    def __repr__(self) -> str:
        return f"<CryptoSnapshot(crypto={self.cryptocurrency}, time={self.snapshot_time})>"

    def to_dict(self) -> dict:
        """Convert model to dictionary."""
        return {
            "id": self.id,
            "cryptocurrency": self.cryptocurrency,
            "snapshot_time": self.snapshot_time.isoformat() if self.snapshot_time else None,
            "total_mentions": self.total_mentions,
            "mean_sentiment": self.mean_sentiment,
            "positive_ratio": self.positive_ratio,
            "negative_ratio": self.negative_ratio,
            "neutral_ratio": self.neutral_ratio,
            "trending_score": self.trending_score,
            "platform_breakdown": self.platform_breakdown,
        }


class MarketSnapshot(Base):
    """Model for storing overall market sentiment snapshots."""

    __tablename__ = "market_snapshots"

    id = Column(Integer, primary_key=True, autoincrement=True)
    snapshot_time = Column(DateTime, default=datetime.utcnow)
    total_posts = Column(Integer, default=0)
    overall_sentiment = Column(Float)
    market_mood = Column(String(50))
    fear_greed_index = Column(Float)
    trending_cryptos = Column(JSON)
    top_gainers = Column(JSON)
    top_losers = Column(JSON)

    __table_args__ = (Index("ix_market_time", "snapshot_time"),)

    def __repr__(self) -> str:
        return f"<MarketSnapshot(time={self.snapshot_time}, mood={self.market_mood})>"

    def to_dict(self) -> dict:
        """Convert model to dictionary."""
        return {
            "id": self.id,
            "snapshot_time": self.snapshot_time.isoformat() if self.snapshot_time else None,
            "total_posts": self.total_posts,
            "overall_sentiment": self.overall_sentiment,
            "market_mood": self.market_mood,
            "fear_greed_index": self.fear_greed_index,
            "trending_cryptos": self.trending_cryptos,
            "top_gainers": self.top_gainers,
            "top_losers": self.top_losers,
        }
