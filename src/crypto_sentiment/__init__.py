"""
Crypto Sentiment Analyzer

A comprehensive cryptocurrency sentiment analysis tool for Twitter and Reddit.
"""

__version__ = "1.0.0"
__author__ = "Crypto Sentiment Team"

from crypto_sentiment.analyzers.sentiment import SentimentAnalyzer
from crypto_sentiment.collectors.twitter_collector import TwitterCollector
from crypto_sentiment.collectors.reddit_collector import RedditCollector

__all__ = [
    "SentimentAnalyzer",
    "TwitterCollector",
    "RedditCollector",
]
