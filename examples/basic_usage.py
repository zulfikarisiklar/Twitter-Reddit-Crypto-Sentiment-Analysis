#!/usr/bin/env python3
"""
Basic usage example for the Crypto Sentiment Analyzer.

This script demonstrates how to use the library programmatically.
"""

from crypto_sentiment.analyzers.sentiment import SentimentAnalyzer
from crypto_sentiment.analyzers.crypto_analyzer import CryptoSentimentAnalyzer
from crypto_sentiment.collectors.base import CollectedPost
from crypto_sentiment.utils.text_processor import TextProcessor
from datetime import datetime


def analyze_single_text():
    """Example: Analyze sentiment of a single text."""
    print("=" * 60)
    print("Example 1: Analyze Single Text")
    print("=" * 60)

    analyzer = SentimentAnalyzer(model="vader")

    texts = [
        "Bitcoin is going to the moon! Very bullish! 🚀",
        "Crypto market crash! Everything is dumping!",
        "Just bought some Ethereum, seems stable.",
        "HODL! Diamond hands! We're all going to make it!",
        "This project is a total scam, got rugged!",
    ]

    for text in texts:
        result = analyzer.analyze(text)
        print(f"\nText: {text}")
        print(f"  Sentiment: {result.label.value}")
        print(f"  Score: {result.compound:.4f}")
        print(f"  Confidence: {result.confidence:.4f}")


def extract_cryptocurrencies():
    """Example: Extract cryptocurrency mentions from text."""
    print("\n" + "=" * 60)
    print("Example 2: Extract Cryptocurrency Mentions")
    print("=" * 60)

    processor = TextProcessor()

    texts = [
        "I just bought some BTC and ETH!",
        "Solana (SOL) is faster than Ethereum",
        "DOGE to the moon! Also loving Cardano",
        "Bitcoin and Litecoin are my favorites",
    ]

    for text in texts:
        cryptos = processor.extract_cryptocurrencies(text)
        print(f"\nText: {text}")
        print(f"  Cryptocurrencies: {', '.join(cryptos)}")


def analyze_mock_posts():
    """Example: Analyze a collection of posts."""
    print("\n" + "=" * 60)
    print("Example 3: Analyze Multiple Posts")
    print("=" * 60)

    # Create mock posts
    posts = [
        CollectedPost(
            id="1",
            platform="twitter",
            content="Bitcoin breaking resistance! Very bullish pattern forming!",
            author="crypto_trader",
            created_at=datetime.now(),
            cryptocurrencies=["bitcoin"],
        ),
        CollectedPost(
            id="2",
            platform="twitter",
            content="ETH 2.0 is revolutionary. The future of DeFi!",
            author="defi_enthusiast",
            created_at=datetime.now(),
            cryptocurrencies=["ethereum"],
        ),
        CollectedPost(
            id="3",
            platform="reddit",
            content="Just got rugged on another memecoin. Be careful out there.",
            author="cautious_investor",
            created_at=datetime.now(),
            cryptocurrencies=["bitcoin"],
        ),
        CollectedPost(
            id="4",
            platform="reddit",
            content="Solana network congestion again, this is frustrating!",
            author="sol_user",
            created_at=datetime.now(),
            cryptocurrencies=["solana"],
        ),
        CollectedPost(
            id="5",
            platform="twitter",
            content="WAGMI! Diamond hands never sell! Bitcoin to 100k!",
            author="hodler",
            created_at=datetime.now(),
            cryptocurrencies=["bitcoin"],
        ),
    ]

    # Analyze posts
    analyzer = CryptoSentimentAnalyzer(model="vader", min_mentions=1)
    market_sentiment = analyzer.analyze_posts(posts)

    print(f"\nMarket Overview:")
    print(f"  Total Posts: {market_sentiment.total_posts_analyzed}")
    print(f"  Market Mood: {market_sentiment.market_mood}")
    print(f"  Fear & Greed Index: {market_sentiment.fear_greed_index:.1f}/100")
    print(f"  Overall Sentiment: {market_sentiment.overall_sentiment:.4f}")

    print(f"\nCryptocurrency Breakdown:")
    for crypto, sentiment in market_sentiment.cryptocurrencies.items():
        print(f"\n  {crypto.upper()}:")
        print(f"    Mentions: {sentiment.total_mentions}")
        print(f"    Sentiment: {sentiment.mean_sentiment:.4f}")
        print(f"    Positive %: {sentiment.positive_ratio:.1%}")
        print(f"    Label: {sentiment._get_overall_label()}")


def compare_models():
    """Example: Compare different sentiment models."""
    print("\n" + "=" * 60)
    print("Example 4: Compare Sentiment Models")
    print("=" * 60)

    text = "Bitcoin is showing incredible strength! HODL for the long term!"

    models = ["vader", "textblob", "ensemble"]

    print(f"\nText: {text}\n")

    for model_name in models:
        analyzer = SentimentAnalyzer(model=model_name)
        result = analyzer.analyze(text)
        print(f"{model_name.upper()}:")
        print(f"  Score: {result.compound:.4f}")
        print(f"  Label: {result.label.value}")


if __name__ == "__main__":
    analyze_single_text()
    extract_cryptocurrencies()
    analyze_mock_posts()
    compare_models()

    print("\n" + "=" * 60)
    print("Examples completed!")
    print("=" * 60)
