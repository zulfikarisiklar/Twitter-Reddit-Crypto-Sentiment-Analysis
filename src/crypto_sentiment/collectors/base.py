"""Base collector class for social media data collection."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional, Dict, Any
from crypto_sentiment.utils.logger import LoggerMixin


@dataclass
class CollectedPost:
    """Data class representing a collected social media post."""

    id: str
    platform: str
    content: str
    author: str
    created_at: datetime
    url: Optional[str] = None
    likes: int = 0
    shares: int = 0
    comments: int = 0
    hashtags: List[str] = field(default_factory=list)
    mentions: List[str] = field(default_factory=list)
    cryptocurrencies: List[str] = field(default_factory=list)
    raw_data: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "platform": self.platform,
            "content": self.content,
            "author": self.author,
            "created_at": self.created_at.isoformat(),
            "url": self.url,
            "likes": self.likes,
            "shares": self.shares,
            "comments": self.comments,
            "hashtags": self.hashtags,
            "mentions": self.mentions,
            "cryptocurrencies": self.cryptocurrencies,
        }


class BaseCollector(ABC, LoggerMixin):
    """Abstract base class for social media data collectors."""

    def __init__(self, platform: str):
        """Initialize the collector.

        Args:
            platform: Name of the social media platform
        """
        self.platform = platform
        self._is_authenticated = False

    @abstractmethod
    def authenticate(self) -> bool:
        """Authenticate with the platform API.

        Returns:
            True if authentication successful, False otherwise
        """
        pass

    @abstractmethod
    def collect(
        self,
        query: str,
        limit: int = 100,
        since: Optional[datetime] = None,
        until: Optional[datetime] = None,
    ) -> List[CollectedPost]:
        """Collect posts matching the query.

        Args:
            query: Search query (e.g., cryptocurrency name)
            limit: Maximum number of posts to collect
            since: Collect posts after this datetime
            until: Collect posts before this datetime

        Returns:
            List of collected posts
        """
        pass

    @abstractmethod
    def collect_by_hashtag(
        self,
        hashtag: str,
        limit: int = 100,
    ) -> List[CollectedPost]:
        """Collect posts by hashtag.

        Args:
            hashtag: Hashtag to search for (without #)
            limit: Maximum number of posts to collect

        Returns:
            List of collected posts
        """
        pass

    @property
    def is_authenticated(self) -> bool:
        """Check if collector is authenticated."""
        return self._is_authenticated

    def validate_credentials(self) -> bool:
        """Validate that credentials are configured.

        Returns:
            True if credentials are available
        """
        return False

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(platform={self.platform}, authenticated={self.is_authenticated})"
