#!/usr/bin/env python3
"""
Example: Collect data from Twitter/Reddit and analyze sentiment.

This script demonstrates the full data collection and analysis pipeline.
Requires API credentials to be configured in .env file.
"""

import os
import sys

# Add the src directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from crypto_sentiment.app import CryptoSentimentApp
from crypto_sentiment.utils.config import Config


def main():
    """Run the full analysis pipeline."""
    # Check configuration
    config = Config()
    print("Configuration Status:")
    print(f"  Twitter configured: {config.has_twitter_credentials()}")
    print(f"  Reddit configured: {config.has_reddit_credentials()}")

    if not config.has_twitter_credentials() and not config.has_reddit_credentials():
        print("\nNo API credentials configured!")
        print("Please copy .env.example to .env and add your credentials.")
        print("\nRunning with mock data instead...\n")
        run_mock_analysis()
        return

    # Initialize the app
    app = CryptoSentimentApp(config=config)

    # Define cryptocurrencies to analyze
    cryptocurrencies = ["bitcoin", "ethereum", "solana"]

    print(f"\nAnalyzing: {', '.join(c.upper() for c in cryptocurrencies)}")
    print("-" * 50)

    # Run full analysis
    market_sentiment = app.run_full_analysis(
        cryptocurrencies=cryptocurrencies,
        limit=50,  # Posts per source
        save_to_db=True,
        generate_report=True,
    )

    # Display results
    print("\n" + "=" * 50)
    print("ANALYSIS RESULTS")
    print("=" * 50)

    print(f"\nMarket Overview:")
    print(f"  Total Posts Analyzed: {market_sentiment.total_posts_analyzed}")
    print(f"  Market Mood: {market_sentiment.market_mood.upper()}")
    print(f"  Fear & Greed Index: {market_sentiment.fear_greed_index:.1f}/100")
    print(f"  Overall Sentiment: {market_sentiment.overall_sentiment:.4f}")

    print(f"\nTrending Cryptocurrencies:")
    for i, crypto in enumerate(market_sentiment.trending_cryptos[:5], 1):
        cs = market_sentiment.cryptocurrencies.get(crypto)
        if cs:
            emoji = "🟢" if cs.mean_sentiment > 0.2 else "🔴" if cs.mean_sentiment < -0.2 else "🟡"
            print(f"  {i}. {emoji} {crypto.upper()}: {cs.mean_sentiment:.4f} ({cs.total_mentions} mentions)")

    print("\nDetailed Breakdown:")
    for crypto, cs in market_sentiment.cryptocurrencies.items():
        print(f"\n  {crypto.upper()}:")
        print(f"    Sentiment: {cs.mean_sentiment:.4f}")
        print(f"    Positive: {cs.positive_ratio:.1%}")
        print(f"    Negative: {cs.negative_ratio:.1%}")
        print(f"    Trending Score: {cs.trending_score:.4f}")

        if cs.platform_breakdown:
            print("    Platform Breakdown:")
            for platform, data in cs.platform_breakdown.items():
                print(f"      {platform}: {data.get('count', 0)} posts, sentiment: {data.get('mean_sentiment', 0):.4f}")

    print("\n" + "=" * 50)
    print("Analysis complete! Check the output directory for reports.")


def run_mock_analysis():
    """Run analysis with mock data when no API credentials."""
    from datetime import datetime
    from crypto_sentiment.analyzers.crypto_analyzer import CryptoSentimentAnalyzer
    from crypto_sentiment.collectors.base import CollectedPost

    # Create mock posts
    mock_posts = [
        CollectedPost(
            id="mock_1",
            platform="twitter",
            content="Bitcoin breaking all-time high! This is incredible! 🚀",
            author="btc_bull",
            created_at=datetime.now(),
            cryptocurrencies=["bitcoin"],
        ),
        CollectedPost(
            id="mock_2",
            platform="twitter",
            content="ETH gas fees are insane, this is unsustainable",
            author="eth_user",
            created_at=datetime.now(),
            cryptocurrencies=["ethereum"],
        ),
        CollectedPost(
            id="mock_3",
            platform="reddit",
            content="Just staked my Bitcoin. Long term holder here. HODL!",
            author="diamond_hands",
            created_at=datetime.now(),
            cryptocurrencies=["bitcoin"],
        ),
        CollectedPost(
            id="mock_4",
            platform="reddit",
            content="Solana is the future of blockchain. Fast and cheap transactions!",
            author="sol_fan",
            created_at=datetime.now(),
            cryptocurrencies=["solana"],
        ),
        CollectedPost(
            id="mock_5",
            platform="twitter",
            content="Market looking bearish, be careful out there",
            author="cautious_trader",
            created_at=datetime.now(),
            cryptocurrencies=["bitcoin", "ethereum"],
        ),
    ]

    print("Analyzing mock data...")
    analyzer = CryptoSentimentAnalyzer(model="vader", min_mentions=1)
    market_sentiment = analyzer.analyze_posts(mock_posts)

    print(f"\nMarket Overview (Mock Data):")
    print(f"  Total Posts: {market_sentiment.total_posts_analyzed}")
    print(f"  Market Mood: {market_sentiment.market_mood.upper()}")
    print(f"  Fear & Greed: {market_sentiment.fear_greed_index:.1f}/100")

    for crypto, cs in market_sentiment.cryptocurrencies.items():
        emoji = "🟢" if cs.mean_sentiment > 0.2 else "🔴" if cs.mean_sentiment < -0.2 else "🟡"
        print(f"\n  {emoji} {crypto.upper()}: {cs.mean_sentiment:.4f}")


if __name__ == "__main__":
    main()
