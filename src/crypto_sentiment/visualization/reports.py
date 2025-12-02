"""Report generation for crypto sentiment analysis."""

from datetime import datetime
from typing import Dict, List, Optional
from pathlib import Path
import json

from crypto_sentiment.analyzers.crypto_analyzer import CryptoSentiment, MarketSentiment
from crypto_sentiment.storage.database import Database
from crypto_sentiment.visualization.charts import ChartGenerator
from crypto_sentiment.utils.logger import LoggerMixin


class ReportGenerator(LoggerMixin):
    """Generate comprehensive sentiment analysis reports."""

    def __init__(
        self,
        output_dir: str = "output/reports",
        database: Optional[Database] = None,
    ):
        """Initialize report generator.

        Args:
            output_dir: Directory to save reports
            database: Optional database instance for historical data
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.database = database
        self.chart_generator = ChartGenerator(output_dir=str(self.output_dir / "charts"))

    def generate_market_report(
        self,
        market_sentiment: MarketSentiment,
        include_charts: bool = True,
    ) -> str:
        """Generate a comprehensive market sentiment report.

        Args:
            market_sentiment: MarketSentiment analysis result
            include_charts: Whether to generate and include charts

        Returns:
            Path to the generated report
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_dir = self.output_dir / f"market_report_{timestamp}"
        report_dir.mkdir(parents=True, exist_ok=True)

        # Generate charts
        charts = {}
        if include_charts:
            charts = self._generate_report_charts(market_sentiment, report_dir)

        # Generate markdown report
        report_content = self._create_market_report_markdown(
            market_sentiment, charts
        )

        # Save markdown report
        report_path = report_dir / "report.md"
        with open(report_path, "w") as f:
            f.write(report_content)

        # Save JSON data
        json_path = report_dir / "data.json"
        with open(json_path, "w") as f:
            json.dump(market_sentiment.to_dict(), f, indent=2)

        self.logger.info(f"Generated market report at {report_dir}")
        return str(report_path)

    def _generate_report_charts(
        self,
        market_sentiment: MarketSentiment,
        report_dir: Path,
    ) -> Dict[str, str]:
        """Generate charts for the report."""
        charts = {}

        # Fear/Greed gauge
        charts["fear_greed"] = self.chart_generator.fear_greed_gauge(
            market_sentiment.fear_greed_index,
            save_path=str(report_dir / "fear_greed.png"),
        )

        # Crypto heatmap
        if market_sentiment.cryptocurrencies:
            charts["heatmap"] = self.chart_generator.crypto_heatmap(
                market_sentiment.cryptocurrencies,
                save_path=str(report_dir / "heatmap.png"),
            )

        # Dashboard
        charts["dashboard"] = self.chart_generator.create_dashboard(
            market_sentiment,
            save_path=str(report_dir / "dashboard.html"),
        )

        return charts

    def _create_market_report_markdown(
        self,
        market_sentiment: MarketSentiment,
        charts: Dict[str, str],
    ) -> str:
        """Create markdown content for market report."""
        report = f"""# Crypto Market Sentiment Report

**Generated:** {market_sentiment.timestamp.strftime("%Y-%m-%d %H:%M:%S UTC")}

---

## Executive Summary

| Metric | Value |
|--------|-------|
| **Market Mood** | {market_sentiment.market_mood.upper()} |
| **Fear & Greed Index** | {market_sentiment.fear_greed_index:.1f}/100 |
| **Overall Sentiment** | {market_sentiment.overall_sentiment:.4f} |
| **Total Posts Analyzed** | {market_sentiment.total_posts_analyzed:,} |

---

## Fear & Greed Index

"""
        if charts.get("fear_greed"):
            report += f"![Fear & Greed Index](charts/{Path(charts['fear_greed']).name})\n\n"

        report += self._get_fear_greed_interpretation(market_sentiment.fear_greed_index)

        report += """

---

## Trending Cryptocurrencies

"""
        if market_sentiment.trending_cryptos:
            report += "| Rank | Cryptocurrency | Sentiment | Trend |\n"
            report += "|------|---------------|-----------|-------|\n"

            for i, crypto in enumerate(market_sentiment.trending_cryptos[:10], 1):
                cs = market_sentiment.cryptocurrencies.get(crypto)
                if cs:
                    trend = "🔼" if cs.mean_sentiment > 0 else "🔽" if cs.mean_sentiment < 0 else "➡️"
                    report += f"| {i} | **{crypto.upper()}** | {cs.mean_sentiment:.4f} | {trend} |\n"

        report += """

---

## Top Gainers (Most Bullish)

"""
        for crypto in market_sentiment.top_gainers_sentiment[:5]:
            cs = market_sentiment.cryptocurrencies.get(crypto)
            if cs:
                report += f"- **{crypto.upper()}**: {cs.mean_sentiment:.4f} ({cs.total_mentions} mentions)\n"

        report += """

## Top Losers (Most Bearish)

"""
        for crypto in market_sentiment.top_losers_sentiment[:5]:
            cs = market_sentiment.cryptocurrencies.get(crypto)
            if cs:
                report += f"- **{crypto.upper()}**: {cs.mean_sentiment:.4f} ({cs.total_mentions} mentions)\n"

        report += """

---

## Detailed Cryptocurrency Analysis

"""
        if charts.get("heatmap"):
            report += f"![Sentiment Heatmap](charts/{Path(charts['heatmap']).name})\n\n"

        for crypto, cs in list(market_sentiment.cryptocurrencies.items())[:10]:
            report += self._create_crypto_section(crypto, cs)

        report += """

---

## Platform Breakdown

"""
        all_platforms = set()
        for cs in market_sentiment.cryptocurrencies.values():
            all_platforms.update(cs.platform_breakdown.keys())

        if all_platforms:
            report += "| Platform | Posts | Avg Sentiment | Positive % |\n"
            report += "|----------|-------|---------------|------------|\n"

            platform_totals: Dict[str, Dict] = {}
            for cs in market_sentiment.cryptocurrencies.values():
                for platform, data in cs.platform_breakdown.items():
                    if platform not in platform_totals:
                        platform_totals[platform] = {"count": 0, "sentiment_sum": 0, "positive_sum": 0}
                    platform_totals[platform]["count"] += data.get("count", 0)
                    platform_totals[platform]["sentiment_sum"] += data.get("mean_sentiment", 0) * data.get("count", 0)
                    platform_totals[platform]["positive_sum"] += data.get("positive_ratio", 0) * data.get("count", 0)

            for platform, totals in platform_totals.items():
                count = totals["count"]
                if count > 0:
                    avg_sentiment = totals["sentiment_sum"] / count
                    avg_positive = totals["positive_sum"] / count
                    emoji = "🐦" if platform == "twitter" else "👽" if platform == "reddit" else "📱"
                    report += f"| {emoji} {platform.capitalize()} | {count:,} | {avg_sentiment:.4f} | {avg_positive:.1%} |\n"

        report += """

---

## Methodology

This report was generated using the Crypto Sentiment Analyzer, which collects data from:
- **Twitter/X**: Recent tweets mentioning cryptocurrencies
- **Reddit**: Posts from cryptocurrency-related subreddits

Sentiment analysis is performed using a combination of:
- **VADER**: Specialized for social media text with custom crypto lexicon
- **TextBlob**: General-purpose sentiment analysis

The Fear & Greed Index is calculated based on the weighted average sentiment across all analyzed cryptocurrencies.

---

*Report generated by Crypto Sentiment Analyzer v1.0*
"""

        return report

    def _create_crypto_section(self, name: str, cs: CryptoSentiment) -> str:
        """Create markdown section for a single cryptocurrency."""
        sentiment_emoji = "🟢" if cs.mean_sentiment > 0.2 else "🔴" if cs.mean_sentiment < -0.2 else "🟡"

        section = f"""
### {sentiment_emoji} {name.upper()}

| Metric | Value |
|--------|-------|
| Total Mentions | {cs.total_mentions} |
| Mean Sentiment | {cs.mean_sentiment:.4f} |
| Positive Ratio | {cs.positive_ratio:.1%} |
| Negative Ratio | {cs.negative_ratio:.1%} |
| Trending Score | {cs.trending_score:.4f} |

"""
        return section

    def _get_fear_greed_interpretation(self, index: float) -> str:
        """Get interpretation text for fear/greed index."""
        if index >= 75:
            return """
**Interpretation: Extreme Greed**

The market is showing signs of extreme greed. This typically indicates:
- High buying pressure and FOMO (Fear Of Missing Out)
- Potential overvaluation of assets
- Increased risk of correction

*Historical note: Extreme greed often precedes market corrections.*
"""
        elif index >= 55:
            return """
**Interpretation: Greed**

The market sentiment is greedy. This indicates:
- Generally positive outlook among investors
- Confidence in upward price movement
- Active buying behavior

*Consider: Markets may be approaching overbought conditions.*
"""
        elif index >= 45:
            return """
**Interpretation: Neutral**

The market is in a neutral state. This indicates:
- Balanced buying and selling pressure
- Uncertainty about market direction
- Wait-and-see attitude from investors

*Consider: Good time to analyze fundamentals and make informed decisions.*
"""
        elif index >= 25:
            return """
**Interpretation: Fear**

The market sentiment is fearful. This indicates:
- Increased selling pressure
- Concern about price drops
- Defensive positioning by investors

*Consider: Fear can create buying opportunities for long-term investors.*
"""
        else:
            return """
**Interpretation: Extreme Fear**

The market is showing signs of extreme fear. This typically indicates:
- Panic selling
- Potentially undervalued assets
- High uncertainty and volatility

*Historical note: Extreme fear often precedes market recoveries (buy when others are fearful).*
"""

    def generate_crypto_report(
        self,
        crypto_sentiment: CryptoSentiment,
        include_charts: bool = True,
    ) -> str:
        """Generate a detailed report for a single cryptocurrency.

        Args:
            crypto_sentiment: CryptoSentiment analysis result
            include_charts: Whether to generate charts

        Returns:
            Path to the generated report
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        crypto_name = crypto_sentiment.cryptocurrency
        report_dir = self.output_dir / f"{crypto_name}_report_{timestamp}"
        report_dir.mkdir(parents=True, exist_ok=True)

        # Generate timeline chart
        charts = {}
        if include_charts and crypto_sentiment.hourly_sentiment:
            charts["timeline"] = self.chart_generator.sentiment_timeline(
                crypto_sentiment.hourly_sentiment,
                cryptocurrency=crypto_name,
                save_path=str(report_dir / "timeline.png"),
            )

        report_content = f"""# {crypto_name.upper()} Sentiment Analysis Report

**Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")}

---

## Summary

| Metric | Value |
|--------|-------|
| **Cryptocurrency** | {crypto_name.upper()} |
| **Total Mentions** | {crypto_sentiment.total_mentions:,} |
| **Mean Sentiment** | {crypto_sentiment.mean_sentiment:.4f} |
| **Sentiment Label** | {crypto_sentiment._get_overall_label().upper()} |
| **Positive Ratio** | {crypto_sentiment.positive_ratio:.1%} |
| **Negative Ratio** | {crypto_sentiment.negative_ratio:.1%} |
| **Neutral Ratio** | {crypto_sentiment.neutral_ratio:.1%} |
| **Trending Score** | {crypto_sentiment.trending_score:.4f} |

---

## Sentiment Over Time

"""
        if charts.get("timeline"):
            report_content += f"![Sentiment Timeline](charts/{Path(charts['timeline']).name})\n\n"

        report_content += """
## Top Positive Posts

"""
        for i, post in enumerate(crypto_sentiment.top_positive_posts[:5], 1):
            report_content += f"{i}. **Score: {post['score']:.4f}**\n"
            report_content += f"   > {post['content'][:200]}...\n"
            if post.get('url'):
                report_content += f"   [View Post]({post['url']})\n"
            report_content += "\n"

        report_content += """
## Top Negative Posts

"""
        for i, post in enumerate(crypto_sentiment.top_negative_posts[:5], 1):
            report_content += f"{i}. **Score: {post['score']:.4f}**\n"
            report_content += f"   > {post['content'][:200]}...\n"
            if post.get('url'):
                report_content += f"   [View Post]({post['url']})\n"
            report_content += "\n"

        report_content += """
## Platform Breakdown

| Platform | Posts | Sentiment | Positive % |
|----------|-------|-----------|------------|
"""
        for platform, data in crypto_sentiment.platform_breakdown.items():
            emoji = "🐦" if platform == "twitter" else "👽" if platform == "reddit" else "📱"
            report_content += f"| {emoji} {platform.capitalize()} | {data.get('count', 0)} | {data.get('mean_sentiment', 0):.4f} | {data.get('positive_ratio', 0):.1%} |\n"

        report_content += """

---

*Report generated by Crypto Sentiment Analyzer v1.0*
"""

        # Save report
        report_path = report_dir / "report.md"
        with open(report_path, "w") as f:
            f.write(report_content)

        # Save JSON data
        json_path = report_dir / "data.json"
        with open(json_path, "w") as f:
            json.dump(crypto_sentiment.to_dict(), f, indent=2)

        self.logger.info(f"Generated {crypto_name} report at {report_dir}")
        return str(report_path)

    def generate_comparison_report(
        self,
        crypto_sentiments: Dict[str, CryptoSentiment],
    ) -> str:
        """Generate a comparison report for multiple cryptocurrencies.

        Args:
            crypto_sentiments: Dictionary of CryptoSentiment objects

        Returns:
            Path to the generated report
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_dir = self.output_dir / f"comparison_report_{timestamp}"
        report_dir.mkdir(parents=True, exist_ok=True)

        # Sort by sentiment
        sorted_cryptos = sorted(
            crypto_sentiments.items(),
            key=lambda x: x[1].mean_sentiment,
            reverse=True,
        )

        report_content = f"""# Cryptocurrency Sentiment Comparison Report

**Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")}

**Cryptocurrencies Analyzed:** {len(crypto_sentiments)}

---

## Ranking by Sentiment

| Rank | Cryptocurrency | Sentiment | Mentions | Label |
|------|---------------|-----------|----------|-------|
"""
        for i, (name, cs) in enumerate(sorted_cryptos, 1):
            emoji = "🟢" if cs.mean_sentiment > 0.2 else "🔴" if cs.mean_sentiment < -0.2 else "🟡"
            report_content += f"| {i} | {emoji} {name.upper()} | {cs.mean_sentiment:.4f} | {cs.total_mentions} | {cs._get_overall_label()} |\n"

        report_content += """

---

## Detailed Metrics

| Cryptocurrency | Positive % | Negative % | Neutral % | Trending |
|---------------|------------|------------|-----------|----------|
"""
        for name, cs in sorted_cryptos:
            report_content += f"| {name.upper()} | {cs.positive_ratio:.1%} | {cs.negative_ratio:.1%} | {cs.neutral_ratio:.1%} | {cs.trending_score:.4f} |\n"

        report_content += """

---

*Report generated by Crypto Sentiment Analyzer v1.0*
"""

        # Save report
        report_path = report_dir / "comparison.md"
        with open(report_path, "w") as f:
            f.write(report_content)

        self.logger.info(f"Generated comparison report at {report_dir}")
        return str(report_path)
