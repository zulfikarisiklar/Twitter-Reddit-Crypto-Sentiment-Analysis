"""Twitter data collector for cryptocurrency sentiment analysis."""

from datetime import datetime
from typing import List, Optional
import tweepy

from crypto_sentiment.collectors.base import BaseCollector, CollectedPost
from crypto_sentiment.utils.config import Config
from crypto_sentiment.utils.text_processor import TextProcessor


class TwitterCollector(BaseCollector):
    """Collector for Twitter/X data using the Twitter API v2."""

    def __init__(self, config: Optional[Config] = None):
        """Initialize Twitter collector.

        Args:
            config: Configuration object with API credentials
        """
        super().__init__(platform="twitter")
        self.config = config or Config()
        self.client: Optional[tweepy.Client] = None
        self.api: Optional[tweepy.API] = None
        self.text_processor = TextProcessor()

    def validate_credentials(self) -> bool:
        """Validate that Twitter credentials are configured."""
        return self.config.has_twitter_credentials()

    def authenticate(self) -> bool:
        """Authenticate with Twitter API.

        Returns:
            True if authentication successful
        """
        if not self.validate_credentials():
            self.logger.error("Twitter API credentials not configured")
            return False

        try:
            # Use Twitter API v2 with Bearer Token (preferred)
            if self.config.twitter_bearer_token:
                self.client = tweepy.Client(
                    bearer_token=self.config.twitter_bearer_token,
                    consumer_key=self.config.twitter_api_key,
                    consumer_secret=self.config.twitter_api_secret,
                    access_token=self.config.twitter_access_token,
                    access_token_secret=self.config.twitter_access_token_secret,
                    wait_on_rate_limit=True,
                )
            else:
                # Use OAuth 1.0a for full access
                auth = tweepy.OAuthHandler(
                    self.config.twitter_api_key,
                    self.config.twitter_api_secret,
                )
                auth.set_access_token(
                    self.config.twitter_access_token,
                    self.config.twitter_access_token_secret,
                )
                self.api = tweepy.API(auth, wait_on_rate_limit=True)
                self.client = tweepy.Client(
                    consumer_key=self.config.twitter_api_key,
                    consumer_secret=self.config.twitter_api_secret,
                    access_token=self.config.twitter_access_token,
                    access_token_secret=self.config.twitter_access_token_secret,
                    wait_on_rate_limit=True,
                )

            # Verify credentials
            if self.client:
                self._is_authenticated = True
                self.logger.info("Successfully authenticated with Twitter API")
                return True

        except tweepy.TweepyException as e:
            self.logger.error(f"Twitter authentication failed: {e}")
            return False

        return False

    def collect(
        self,
        query: str,
        limit: int = 100,
        since: Optional[datetime] = None,
        until: Optional[datetime] = None,
    ) -> List[CollectedPost]:
        """Collect tweets matching the query.

        Args:
            query: Search query (e.g., "bitcoin" or "$BTC")
            limit: Maximum number of tweets to collect
            since: Collect tweets after this datetime
            until: Collect tweets before this datetime

        Returns:
            List of collected tweets as CollectedPost objects
        """
        if not self.is_authenticated:
            if not self.authenticate():
                return []

        posts = []
        try:
            # Build search query for crypto-related content
            search_query = f"{query} -is:retweet lang:en"

            # Use Twitter API v2 search
            tweets = self.client.search_recent_tweets(
                query=search_query,
                max_results=min(limit, 100),
                start_time=since,
                end_time=until,
                tweet_fields=["created_at", "public_metrics", "author_id", "entities"],
                user_fields=["username"],
                expansions=["author_id"],
            )

            if tweets.data is None:
                self.logger.info(f"No tweets found for query: {query}")
                return []

            # Create user lookup dictionary
            users = {}
            if tweets.includes and "users" in tweets.includes:
                users = {user.id: user.username for user in tweets.includes["users"]}

            for tweet in tweets.data:
                # Extract hashtags from entities
                hashtags = []
                if hasattr(tweet, "entities") and tweet.entities:
                    if "hashtags" in tweet.entities:
                        hashtags = [
                            tag["tag"].lower() for tag in tweet.entities["hashtags"]
                        ]

                # Extract mentions
                mentions = self.text_processor.extract_mentions(tweet.text)

                # Extract cryptocurrency mentions
                cryptos = self.text_processor.extract_cryptocurrencies(tweet.text)

                # Get metrics
                metrics = tweet.public_metrics or {}

                post = CollectedPost(
                    id=str(tweet.id),
                    platform="twitter",
                    content=tweet.text,
                    author=users.get(tweet.author_id, str(tweet.author_id)),
                    created_at=tweet.created_at or datetime.utcnow(),
                    url=f"https://twitter.com/i/status/{tweet.id}",
                    likes=metrics.get("like_count", 0),
                    shares=metrics.get("retweet_count", 0),
                    comments=metrics.get("reply_count", 0),
                    hashtags=hashtags,
                    mentions=mentions,
                    cryptocurrencies=cryptos,
                    raw_data=tweet.data,
                )
                posts.append(post)

            self.logger.info(f"Collected {len(posts)} tweets for query: {query}")

        except tweepy.TweepyException as e:
            self.logger.error(f"Error collecting tweets: {e}")

        return posts

    def collect_by_hashtag(
        self,
        hashtag: str,
        limit: int = 100,
    ) -> List[CollectedPost]:
        """Collect tweets by hashtag.

        Args:
            hashtag: Hashtag to search for (without #)
            limit: Maximum number of tweets to collect

        Returns:
            List of collected tweets
        """
        query = f"#{hashtag.lstrip('#')}"
        return self.collect(query=query, limit=limit)

    def collect_user_tweets(
        self,
        username: str,
        limit: int = 100,
    ) -> List[CollectedPost]:
        """Collect tweets from a specific user.

        Args:
            username: Twitter username (without @)
            limit: Maximum number of tweets to collect

        Returns:
            List of collected tweets
        """
        if not self.is_authenticated:
            if not self.authenticate():
                return []

        posts = []
        try:
            # Get user ID
            user = self.client.get_user(username=username)
            if not user.data:
                self.logger.warning(f"User not found: {username}")
                return []

            # Get user's tweets
            tweets = self.client.get_users_tweets(
                id=user.data.id,
                max_results=min(limit, 100),
                tweet_fields=["created_at", "public_metrics", "entities"],
            )

            if tweets.data is None:
                return []

            for tweet in tweets.data:
                hashtags = []
                if hasattr(tweet, "entities") and tweet.entities:
                    if "hashtags" in tweet.entities:
                        hashtags = [
                            tag["tag"].lower() for tag in tweet.entities["hashtags"]
                        ]

                mentions = self.text_processor.extract_mentions(tweet.text)
                cryptos = self.text_processor.extract_cryptocurrencies(tweet.text)
                metrics = tweet.public_metrics or {}

                post = CollectedPost(
                    id=str(tweet.id),
                    platform="twitter",
                    content=tweet.text,
                    author=username,
                    created_at=tweet.created_at or datetime.utcnow(),
                    url=f"https://twitter.com/{username}/status/{tweet.id}",
                    likes=metrics.get("like_count", 0),
                    shares=metrics.get("retweet_count", 0),
                    comments=metrics.get("reply_count", 0),
                    hashtags=hashtags,
                    mentions=mentions,
                    cryptocurrencies=cryptos,
                    raw_data=tweet.data,
                )
                posts.append(post)

            self.logger.info(f"Collected {len(posts)} tweets from @{username}")

        except tweepy.TweepyException as e:
            self.logger.error(f"Error collecting user tweets: {e}")

        return posts

    def stream_crypto_tweets(
        self,
        cryptocurrencies: List[str],
        callback: callable,
    ):
        """Stream real-time tweets about cryptocurrencies.

        Args:
            cryptocurrencies: List of cryptocurrencies to track
            callback: Function to call for each tweet
        """
        if not self.is_authenticated:
            if not self.authenticate():
                return

        class CryptoStreamListener(tweepy.StreamingClient):
            def __init__(self, bearer_token, outer_callback, text_processor):
                super().__init__(bearer_token)
                self.outer_callback = outer_callback
                self.text_processor = text_processor

            def on_tweet(self, tweet):
                post = CollectedPost(
                    id=str(tweet.id),
                    platform="twitter",
                    content=tweet.text,
                    author=str(tweet.author_id),
                    created_at=datetime.utcnow(),
                    cryptocurrencies=self.text_processor.extract_cryptocurrencies(
                        tweet.text
                    ),
                )
                self.outer_callback(post)

        try:
            stream = CryptoStreamListener(
                self.config.twitter_bearer_token,
                callback,
                self.text_processor,
            )

            # Add rules for each cryptocurrency
            for crypto in cryptocurrencies:
                stream.add_rules(tweepy.StreamRule(crypto))

            self.logger.info(f"Starting stream for: {', '.join(cryptocurrencies)}")
            stream.filter()

        except tweepy.TweepyException as e:
            self.logger.error(f"Streaming error: {e}")
