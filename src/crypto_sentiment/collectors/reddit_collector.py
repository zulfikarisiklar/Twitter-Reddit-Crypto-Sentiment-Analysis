"""Reddit data collector for cryptocurrency sentiment analysis."""

from datetime import datetime
from typing import List, Optional
import praw
from prawcore.exceptions import PrawcoreException

from crypto_sentiment.collectors.base import BaseCollector, CollectedPost
from crypto_sentiment.utils.config import Config
from crypto_sentiment.utils.text_processor import TextProcessor


class RedditCollector(BaseCollector):
    """Collector for Reddit data using PRAW (Python Reddit API Wrapper)."""

    # Popular cryptocurrency subreddits
    CRYPTO_SUBREDDITS = [
        "cryptocurrency",
        "bitcoin",
        "ethereum",
        "cryptomarkets",
        "altcoin",
        "defi",
        "nft",
        "solana",
        "cardano",
        "dogecoin",
        "binance",
        "satoshistreetbets",
        "wallstreetbetscrypto",
    ]

    def __init__(self, config: Optional[Config] = None):
        """Initialize Reddit collector.

        Args:
            config: Configuration object with API credentials
        """
        super().__init__(platform="reddit")
        self.config = config or Config()
        self.reddit: Optional[praw.Reddit] = None
        self.text_processor = TextProcessor()

    def validate_credentials(self) -> bool:
        """Validate that Reddit credentials are configured."""
        return self.config.has_reddit_credentials()

    def authenticate(self) -> bool:
        """Authenticate with Reddit API.

        Returns:
            True if authentication successful
        """
        if not self.validate_credentials():
            self.logger.error("Reddit API credentials not configured")
            return False

        try:
            self.reddit = praw.Reddit(
                client_id=self.config.reddit_client_id,
                client_secret=self.config.reddit_client_secret,
                user_agent=self.config.reddit_user_agent,
            )

            # Verify authentication by accessing read-only data
            _ = self.reddit.user.me()
            self._is_authenticated = True
            self.logger.info("Successfully authenticated with Reddit API")
            return True

        except PrawcoreException as e:
            # Read-only mode is acceptable
            if "401" not in str(e):
                self._is_authenticated = True
                self.logger.info("Connected to Reddit API in read-only mode")
                return True
            self.logger.error(f"Reddit authentication failed: {e}")
            return False

    def collect(
        self,
        query: str,
        limit: int = 100,
        since: Optional[datetime] = None,
        until: Optional[datetime] = None,
    ) -> List[CollectedPost]:
        """Collect Reddit posts matching the query.

        Args:
            query: Search query (e.g., "bitcoin")
            limit: Maximum number of posts to collect
            since: Collect posts after this datetime
            until: Collect posts before this datetime

        Returns:
            List of collected posts
        """
        if not self.is_authenticated:
            if not self.authenticate():
                return []

        posts = []
        try:
            # Search across all of Reddit
            search_results = self.reddit.subreddit("all").search(
                query=query,
                sort="new",
                time_filter="week",
                limit=limit,
            )

            for submission in search_results:
                created = datetime.fromtimestamp(submission.created_utc)

                # Filter by date if specified
                if since and created < since:
                    continue
                if until and created > until:
                    continue

                # Combine title and selftext for analysis
                content = f"{submission.title} {submission.selftext or ''}"

                # Extract cryptocurrency mentions
                cryptos = self.text_processor.extract_cryptocurrencies(content)

                post = CollectedPost(
                    id=submission.id,
                    platform="reddit",
                    content=content.strip(),
                    author=str(submission.author) if submission.author else "[deleted]",
                    created_at=created,
                    url=f"https://reddit.com{submission.permalink}",
                    likes=submission.score,
                    shares=0,
                    comments=submission.num_comments,
                    hashtags=[],
                    mentions=[],
                    cryptocurrencies=cryptos,
                    raw_data={
                        "subreddit": str(submission.subreddit),
                        "title": submission.title,
                        "selftext": submission.selftext,
                        "upvote_ratio": submission.upvote_ratio,
                        "is_self": submission.is_self,
                        "flair": submission.link_flair_text,
                    },
                )
                posts.append(post)

            self.logger.info(f"Collected {len(posts)} Reddit posts for query: {query}")

        except PrawcoreException as e:
            self.logger.error(f"Error collecting Reddit posts: {e}")

        return posts

    def collect_by_hashtag(
        self,
        hashtag: str,
        limit: int = 100,
    ) -> List[CollectedPost]:
        """Collect Reddit posts by topic (Reddit doesn't use hashtags).

        Args:
            hashtag: Topic/keyword to search for
            limit: Maximum number of posts to collect

        Returns:
            List of collected posts
        """
        return self.collect(query=hashtag, limit=limit)

    def collect_from_subreddit(
        self,
        subreddit: str,
        sort: str = "new",
        limit: int = 100,
        time_filter: str = "week",
    ) -> List[CollectedPost]:
        """Collect posts from a specific subreddit.

        Args:
            subreddit: Subreddit name (without r/)
            sort: Sort method (new, hot, top, rising)
            limit: Maximum number of posts to collect
            time_filter: Time filter for top posts (hour, day, week, month, year, all)

        Returns:
            List of collected posts
        """
        if not self.is_authenticated:
            if not self.authenticate():
                return []

        posts = []
        try:
            sub = self.reddit.subreddit(subreddit)

            # Get posts based on sort method
            if sort == "new":
                submissions = sub.new(limit=limit)
            elif sort == "hot":
                submissions = sub.hot(limit=limit)
            elif sort == "top":
                submissions = sub.top(time_filter=time_filter, limit=limit)
            elif sort == "rising":
                submissions = sub.rising(limit=limit)
            else:
                submissions = sub.new(limit=limit)

            for submission in submissions:
                content = f"{submission.title} {submission.selftext or ''}"
                cryptos = self.text_processor.extract_cryptocurrencies(content)

                post = CollectedPost(
                    id=submission.id,
                    platform="reddit",
                    content=content.strip(),
                    author=str(submission.author) if submission.author else "[deleted]",
                    created_at=datetime.fromtimestamp(submission.created_utc),
                    url=f"https://reddit.com{submission.permalink}",
                    likes=submission.score,
                    shares=0,
                    comments=submission.num_comments,
                    hashtags=[],
                    mentions=[],
                    cryptocurrencies=cryptos,
                    raw_data={
                        "subreddit": subreddit,
                        "title": submission.title,
                        "selftext": submission.selftext,
                        "upvote_ratio": submission.upvote_ratio,
                        "is_self": submission.is_self,
                        "flair": submission.link_flair_text,
                    },
                )
                posts.append(post)

            self.logger.info(
                f"Collected {len(posts)} posts from r/{subreddit} ({sort})"
            )

        except PrawcoreException as e:
            self.logger.error(f"Error collecting from r/{subreddit}: {e}")

        return posts

    def collect_comments(
        self,
        post_id: str,
        limit: int = 100,
    ) -> List[CollectedPost]:
        """Collect comments from a specific post.

        Args:
            post_id: Reddit post ID
            limit: Maximum number of comments to collect

        Returns:
            List of collected comments as CollectedPost objects
        """
        if not self.is_authenticated:
            if not self.authenticate():
                return []

        comments = []
        try:
            submission = self.reddit.submission(id=post_id)
            submission.comments.replace_more(limit=0)

            for comment in submission.comments.list()[:limit]:
                if not hasattr(comment, "body"):
                    continue

                cryptos = self.text_processor.extract_cryptocurrencies(comment.body)

                post = CollectedPost(
                    id=comment.id,
                    platform="reddit",
                    content=comment.body,
                    author=str(comment.author) if comment.author else "[deleted]",
                    created_at=datetime.fromtimestamp(comment.created_utc),
                    url=f"https://reddit.com{comment.permalink}",
                    likes=comment.score,
                    shares=0,
                    comments=len(comment.replies) if hasattr(comment, "replies") else 0,
                    hashtags=[],
                    mentions=[],
                    cryptocurrencies=cryptos,
                    raw_data={
                        "parent_id": comment.parent_id,
                        "is_submitter": comment.is_submitter,
                        "depth": comment.depth if hasattr(comment, "depth") else 0,
                    },
                )
                comments.append(post)

            self.logger.info(f"Collected {len(comments)} comments from post {post_id}")

        except PrawcoreException as e:
            self.logger.error(f"Error collecting comments: {e}")

        return comments

    def collect_crypto_subreddits(
        self,
        limit_per_subreddit: int = 50,
        subreddits: Optional[List[str]] = None,
    ) -> List[CollectedPost]:
        """Collect posts from multiple cryptocurrency subreddits.

        Args:
            limit_per_subreddit: Maximum posts per subreddit
            subreddits: List of subreddits (defaults to CRYPTO_SUBREDDITS)

        Returns:
            List of all collected posts
        """
        subreddits = subreddits or self.CRYPTO_SUBREDDITS
        all_posts = []

        for subreddit in subreddits:
            try:
                posts = self.collect_from_subreddit(
                    subreddit=subreddit,
                    sort="hot",
                    limit=limit_per_subreddit,
                )
                all_posts.extend(posts)
            except Exception as e:
                self.logger.warning(f"Failed to collect from r/{subreddit}: {e}")
                continue

        self.logger.info(
            f"Collected {len(all_posts)} total posts from {len(subreddits)} subreddits"
        )
        return all_posts
