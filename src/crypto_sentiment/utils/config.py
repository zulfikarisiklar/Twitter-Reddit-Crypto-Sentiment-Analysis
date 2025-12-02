"""Configuration management for the crypto sentiment analyzer."""

import os
from pathlib import Path
from typing import List, Optional
from dotenv import load_dotenv


class Config:
    """Configuration manager for the application."""

    def __init__(self, env_path: Optional[str] = None):
        """Initialize configuration from environment variables.

        Args:
            env_path: Optional path to .env file
        """
        if env_path:
            load_dotenv(env_path)
        else:
            load_dotenv()

        # Twitter API Credentials
        self.twitter_api_key = os.getenv("TWITTER_API_KEY", "")
        self.twitter_api_secret = os.getenv("TWITTER_API_SECRET", "")
        self.twitter_access_token = os.getenv("TWITTER_ACCESS_TOKEN", "")
        self.twitter_access_token_secret = os.getenv("TWITTER_ACCESS_TOKEN_SECRET", "")
        self.twitter_bearer_token = os.getenv("TWITTER_BEARER_TOKEN", "")

        # Reddit API Credentials
        self.reddit_client_id = os.getenv("REDDIT_CLIENT_ID", "")
        self.reddit_client_secret = os.getenv("REDDIT_CLIENT_SECRET", "")
        self.reddit_user_agent = os.getenv(
            "REDDIT_USER_AGENT", "CryptoSentimentAnalyzer/1.0"
        )

        # Database Configuration
        self.database_url = os.getenv(
            "DATABASE_URL", "sqlite:///data/crypto_sentiment.db"
        )

        # Analysis Settings
        self.default_cryptocurrencies = self._parse_list(
            os.getenv("DEFAULT_CRYPTOCURRENCIES", "bitcoin,ethereum,solana,cardano,dogecoin")
        )
        self.sentiment_model = os.getenv("SENTIMENT_MODEL", "vader")

        # Logging
        self.log_level = os.getenv("LOG_LEVEL", "INFO")

        # Paths
        self.base_dir = Path(__file__).parent.parent.parent.parent.parent
        self.data_dir = self.base_dir / "data"
        self.logs_dir = self.base_dir / "logs"

    def _parse_list(self, value: str) -> List[str]:
        """Parse comma-separated string into list."""
        return [item.strip().lower() for item in value.split(",") if item.strip()]

    def has_twitter_credentials(self) -> bool:
        """Check if Twitter API credentials are configured."""
        return bool(
            self.twitter_bearer_token
            or (
                self.twitter_api_key
                and self.twitter_api_secret
                and self.twitter_access_token
                and self.twitter_access_token_secret
            )
        )

    def has_reddit_credentials(self) -> bool:
        """Check if Reddit API credentials are configured."""
        return bool(self.reddit_client_id and self.reddit_client_secret)

    def validate(self) -> dict:
        """Validate configuration and return status."""
        return {
            "twitter_configured": self.has_twitter_credentials(),
            "reddit_configured": self.has_reddit_credentials(),
            "database_url": self.database_url,
            "sentiment_model": self.sentiment_model,
            "cryptocurrencies": self.default_cryptocurrencies,
        }

    def __repr__(self) -> str:
        return (
            f"Config(twitter={self.has_twitter_credentials()}, "
            f"reddit={self.has_reddit_credentials()}, "
            f"model={self.sentiment_model})"
        )
