# Crypto Sentiment Analyzer

A comprehensive cryptocurrency sentiment analysis tool that collects and analyzes social media data from Twitter and Reddit to gauge market sentiment.

## Features

- **Multi-Platform Data Collection**: Collect posts from Twitter/X and Reddit
- **Advanced Sentiment Analysis**: Uses VADER (with custom crypto lexicon) and TextBlob
- **Cryptocurrency Detection**: Automatically identifies cryptocurrency mentions
- **Market Sentiment Metrics**: Fear & Greed Index, trending analysis, platform comparison
- **Data Persistence**: SQLite database for historical tracking
- **Rich Visualizations**: Charts, dashboards, and detailed reports
- **CLI Interface**: Easy-to-use command-line tool
- **Programmatic API**: Python library for integration

## Installation

### Prerequisites

- Python 3.9 or higher
- Twitter API credentials (optional)
- Reddit API credentials (optional)

### Install from source

```bash
git clone https://github.com/yourusername/crypto-sentiment-analyzer.git
cd crypto-sentiment-analyzer
pip install -e .
```

### Install with all dependencies

```bash
pip install -e ".[all]"
```

## Configuration

1. Copy the example environment file:

```bash
cp .env.example .env
```

2. Edit `.env` with your API credentials:

```env
# Twitter API (get from https://developer.twitter.com/)
TWITTER_BEARER_TOKEN=your_bearer_token

# Reddit API (get from https://www.reddit.com/prefs/apps)
REDDIT_CLIENT_ID=your_client_id
REDDIT_CLIENT_SECRET=your_client_secret
```

## Quick Start

### Command Line

```bash
# Check configuration status
crypto-sentiment status

# Analyze sentiment for Bitcoin and Ethereum
crypto-sentiment analyze -c bitcoin -c ethereum

# Collect posts about a specific topic
crypto-sentiment collect "solana" --limit 100 --save

# Analyze a single text
crypto-sentiment analyze-text "Bitcoin is going to the moon! Very bullish!"

# View trending cryptocurrencies
crypto-sentiment trending

# Generate full analysis with report
crypto-sentiment analyze -c bitcoin -c ethereum --report --dashboard
```

### Python API

```python
from crypto_sentiment import CryptoSentimentApp

# Initialize the app
app = CryptoSentimentApp()

# Run full analysis
market_sentiment = app.run_full_analysis(
    cryptocurrencies=["bitcoin", "ethereum", "solana"],
    limit=100,
    generate_report=True
)

# Print results
print(f"Market Mood: {market_sentiment.market_mood}")
print(f"Fear & Greed Index: {market_sentiment.fear_greed_index}")

for crypto, sentiment in market_sentiment.cryptocurrencies.items():
    print(f"{crypto}: {sentiment.mean_sentiment:.4f}")
```

### Analyze Single Text

```python
from crypto_sentiment import SentimentAnalyzer

analyzer = SentimentAnalyzer(model="vader")
result = analyzer.analyze("Bitcoin is looking very bullish today! HODL!")

print(f"Sentiment: {result.label.value}")
print(f"Score: {result.compound}")
```

## CLI Commands

| Command | Description |
|---------|-------------|
| `status` | Check API connections and configuration |
| `collect <query>` | Collect posts about a topic |
| `analyze` | Run full sentiment analysis |
| `analyze-text <text>` | Analyze sentiment of text |
| `trending` | Show trending cryptocurrencies |
| `history` | View historical sentiment data |
| `cleanup` | Remove old data from database |

## Project Structure

```
crypto-sentiment-analyzer/
├── src/
│   └── crypto_sentiment/
│       ├── __init__.py
│       ├── app.py              # Main application
│       ├── cli.py              # Command-line interface
│       ├── collectors/         # Data collection
│       │   ├── base.py
│       │   ├── twitter_collector.py
│       │   └── reddit_collector.py
│       ├── analyzers/          # Sentiment analysis
│       │   ├── sentiment.py
│       │   └── crypto_analyzer.py
│       ├── storage/            # Database
│       │   ├── database.py
│       │   └── models.py
│       ├── visualization/      # Charts & reports
│       │   ├── charts.py
│       │   └── reports.py
│       └── utils/              # Utilities
│           ├── config.py
│           ├── logger.py
│           └── text_processor.py
├── tests/
├── data/
├── notebooks/
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Sentiment Analysis Models

### VADER (Default)
- Optimized for social media text
- Custom crypto-specific lexicon
- Fast and lightweight

### TextBlob
- General-purpose sentiment analysis
- Based on pattern analysis

### Ensemble
- Combines VADER and TextBlob
- Averages scores for more robust results

## Crypto-Specific Features

The analyzer includes a custom lexicon for cryptocurrency terminology:

| Term | Sentiment |
|------|-----------|
| bullish, mooning, diamond hands | Positive |
| bearish, rekt, rugpull, dump | Negative |
| hodl, wagmi, lfg | Positive |
| fud, ngmi, paper hands | Negative |

## Output Examples

### Market Report

```
Market Mood: BULLISH
Fear & Greed Index: 68.5/100
Overall Sentiment: 0.2847
Posts Analyzed: 1,247

Trending Cryptocurrencies:
1. BITCOIN  - Sentiment: 0.3421 (523 mentions)
2. ETHEREUM - Sentiment: 0.2890 (412 mentions)
3. SOLANA   - Sentiment: 0.1956 (189 mentions)
```

### Visualization

The tool generates:
- Fear & Greed gauge charts
- Sentiment timeline graphs
- Platform comparison charts
- Cryptocurrency heatmaps
- Interactive HTML dashboards
- Word clouds

## API Rate Limits

Be aware of API rate limits:
- **Twitter**: Varies by access level (check your developer account)
- **Reddit**: 60 requests per minute

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Disclaimer

This tool is for educational and research purposes only. Cryptocurrency sentiment should not be used as financial advice. Always do your own research (DYOR) before making investment decisions.
