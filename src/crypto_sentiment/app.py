"""Main application module for programmatic usage."""

from datetime import datetime
from typing import List, Optional, Dict

from crypto_sentiment.utils.config import Config
from crypto_sentiment.utils.logger import setup_logger, LoggerMixin
from crypto_sentiment.collectors.twitter_collector import TwitterCollector
from crypto_sentiment.collectors.reddit_collector import RedditCollector
from crypto_sentiment.collectors.base import CollectedPost
from crypto_sentiment.analyzers.sentiment import SentimentAnalyzer, SentimentScore
from crypto_sentiment.analyzers.crypto_analyzer import (
    CryptoSentimentAnalyzer,
    MarketSentiment,
    CryptoSentiment,
)
from crypto_sentiment.storage.database import Database
from crypto_sentiment.visualization.charts import ChartGenerator
from crypto_sentiment.visualization.reports import ReportGenerator


class CryptoSentimentApp(LoggerMixin):
    """Main application class for crypto sentiment analysis."""

    def __init__(
        self,
        config: Optional[Config] = None,
        database_url: Optional[str] = None,
    ):
        """Initialize the crypto sentiment application.

        Args:
            config: Configuration object (created from env if not provided)
            database_url: Optional database URL override
        """
        self.config = config or Config()
        self.logger = setup_logger(level=self.config.log_level)

        # Initialize database
        db_url = database_url or self.config.database_url
        self.database = Database(db_url)

        # Initialize collectors
        self.twitter_collector = None
        self.reddit_collector = None

        if self.config.has_twitter_credentials():
            self.twitter_collector = TwitterCollector(self.config)

        if self.config.has_reddit_credentials():
            self.reddit_collector = RedditCollector(self.config)

        # Initialize analyzers
        self.sentiment_analyzer = SentimentAnalyzer(model=self.config.sentiment_model)
        self.crypto_analyzer = CryptoSentimentAnalyzer(model=self.config.sentiment_model)

        # Initialize visualization
        self.chart_generator = ChartGenerator()
        self.report_generator = ReportGenerator(database=self.database)

        self.logger.info("CryptoSentimentApp initialized")

    def collect_data(
        self,
        cryptocurrencies: Optional[List[str]] = None,
        limit_per_source: int = 100,
        include_twitter: bool = True,
        include_reddit: bool = True,
    ) -> List[CollectedPost]:
        """Collect data from configured sources.

        Args:
            cryptocurrencies: List of cryptocurrencies to search for
            limit_per_source: Maximum posts per source
            include_twitter: Whether to include Twitter data
            include_reddit: Whether to include Reddit data

        Returns:
            List of collected posts
        """
        cryptos = cryptocurrencies or self.config.default_cryptocurrencies
        all_posts = []

        # Collect from Twitter
        if include_twitter and self.twitter_collector:
            for crypto in cryptos:
                try:
                    posts = self.twitter_collector.collect(crypto, limit=limit_per_source)
                    all_posts.extend(posts)
                    self.logger.info(f"Collected {len(posts)} tweets for {crypto}")
                except Exception as e:
                    self.logger.error(f"Error collecting Twitter data for {crypto}: {e}")

        # Collect from Reddit
        if include_reddit and self.reddit_collector:
            try:
                posts = self.reddit_collector.collect_crypto_subreddits(
                    limit_per_subreddit=limit_per_source // 5
                )
                all_posts.extend(posts)
                self.logger.info(f"Collected {len(posts)} Reddit posts")
            except Exception as e:
                self.logger.error(f"Error collecting Reddit data: {e}")

        self.logger.info(f"Total posts collected: {len(all_posts)}")
        return all_posts

    def analyze_text(self, text: str) -> SentimentScore:
        """Analyze sentiment of a single text.

        Args:
            text: Text to analyze

        Returns:
            SentimentScore with analysis results
        """
        return self.sentiment_analyzer.analyze(text)

    def analyze_posts(
        self,
        posts: List[CollectedPost],
        cryptocurrencies: Optional[List[str]] = None,
    ) -> MarketSentiment:
        """Analyze sentiment of collected posts.

        Args:
            posts: List of collected posts
            cryptocurrencies: Optional filter for specific cryptocurrencies

        Returns:
            MarketSentiment analysis result
        """
        return self.crypto_analyzer.analyze_posts(posts, cryptocurrencies)

    def run_full_analysis(
        self,
        cryptocurrencies: Optional[List[str]] = None,
        limit: int = 100,
        save_to_db: bool = True,
        generate_report: bool = False,
    ) -> MarketSentiment:
        """Run a complete analysis pipeline.

        Args:
            cryptocurrencies: Cryptocurrencies to analyze
            limit: Posts per source
            save_to_db: Whether to save results to database
            generate_report: Whether to generate a report

        Returns:
            MarketSentiment analysis result
        """
        # Collect data
        posts = self.collect_data(
            cryptocurrencies=cryptocurrencies,
            limit_per_source=limit,
        )

        if not posts:
            self.logger.warning("No posts collected")
            return MarketSentiment(
                timestamp=datetime.now(),
                total_posts_analyzed=0,
            )

        # Analyze sentiment
        market_sentiment = self.analyze_posts(posts, cryptocurrencies)

        # Save to database
        if save_to_db:
            # Save posts with sentiment
            sentiments = [self.sentiment_analyzer.analyze(p.content) for p in posts]
            self.database.save_posts_batch(posts, sentiments)
            self.database.save_market_snapshot(market_sentiment)
            self.logger.info("Results saved to database")

        # Generate report
        if generate_report:
            report_path = self.report_generator.generate_market_report(market_sentiment)
            self.logger.info(f"Report generated: {report_path}")

        return market_sentiment

    def get_crypto_sentiment(
        self,
        cryptocurrency: str,
        limit: int = 100,
    ) -> Optional[CryptoSentiment]:
        """Get sentiment for a specific cryptocurrency.

        Args:
            cryptocurrency: Cryptocurrency to analyze
            limit: Maximum posts to analyze

        Returns:
            CryptoSentiment result or None
        """
        posts = self.collect_data(
            cryptocurrencies=[cryptocurrency],
            limit_per_source=limit,
        )

        if not posts:
            return None

        market = self.analyze_posts(posts, [cryptocurrency])
        return market.cryptocurrencies.get(cryptocurrency)

    def compare_cryptocurrencies(
        self,
        cryptocurrencies: List[str],
        limit_per_crypto: int = 50,
    ) -> Dict[str, CryptoSentiment]:
        """Compare sentiment across multiple cryptocurrencies.

        Args:
            cryptocurrencies: List of cryptocurrencies to compare
            limit_per_crypto: Posts per cryptocurrency

        Returns:
            Dictionary of cryptocurrency -> CryptoSentiment
        """
        posts = self.collect_data(
            cryptocurrencies=cryptocurrencies,
            limit_per_source=limit_per_crypto,
        )

        market = self.analyze_posts(posts, cryptocurrencies)
        return market.cryptocurrencies

    def get_trending(self, limit: int = 10) -> List[Dict]:
        """Get trending cryptocurrencies from database.

        Args:
            limit: Number of cryptocurrencies to return

        Returns:
            List of trending cryptocurrency data
        """
        return self.database.get_trending_cryptocurrencies(limit=limit)

    def get_historical_sentiment(
        self,
        cryptocurrency: str,
        days: int = 30,
    ) -> Dict:
        """Get historical sentiment for a cryptocurrency.

        Args:
            cryptocurrency: Cryptocurrency name
            days: Number of days of history

        Returns:
            Dictionary with historical data
        """
        return self.database.get_sentiment_stats(
            cryptocurrency=cryptocurrency,
            days=days,
        )

    def generate_dashboard(
        self,
        market_sentiment: MarketSentiment,
    ) -> str:
        """Generate an interactive dashboard.

        Args:
            market_sentiment: MarketSentiment to visualize

        Returns:
            Path to generated dashboard
        """
        return self.chart_generator.create_dashboard(market_sentiment)


def quick_analyze(
    cryptocurrencies: List[str] = None,
    limit: int = 50,
) -> MarketSentiment:
    """Quick analysis function for simple use cases.

    Args:
        cryptocurrencies: Cryptocurrencies to analyze
        limit: Posts per source

    Returns:
        MarketSentiment result
    """
    app = CryptoSentimentApp()
    return app.run_full_analysis(
        cryptocurrencies=cryptocurrencies,
        limit=limit,
        save_to_db=False,
        generate_report=False,
    )
