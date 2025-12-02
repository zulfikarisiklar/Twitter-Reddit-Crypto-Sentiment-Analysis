"""Chart generation for crypto sentiment visualization."""

from datetime import datetime
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import numpy as np

try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots

    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

try:
    from wordcloud import WordCloud

    WORDCLOUD_AVAILABLE = True
except ImportError:
    WORDCLOUD_AVAILABLE = False

from crypto_sentiment.analyzers.crypto_analyzer import CryptoSentiment, MarketSentiment
from crypto_sentiment.utils.logger import LoggerMixin


class ChartGenerator(LoggerMixin):
    """Generate charts and visualizations for sentiment data."""

    # Color schemes
    SENTIMENT_COLORS = {
        "very_positive": "#00C853",
        "positive": "#4CAF50",
        "neutral": "#9E9E9E",
        "negative": "#F44336",
        "very_negative": "#B71C1C",
    }

    PLATFORM_COLORS = {
        "twitter": "#1DA1F2",
        "reddit": "#FF4500",
    }

    def __init__(self, output_dir: str = "output/charts"):
        """Initialize chart generator.

        Args:
            output_dir: Directory to save chart images
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Set style
        plt.style.use("seaborn-v0_8-whitegrid")
        sns.set_palette("husl")

    def sentiment_pie_chart(
        self,
        sentiment_data: Dict[str, float],
        title: str = "Sentiment Distribution",
        save_path: Optional[str] = None,
    ) -> str:
        """Create a pie chart of sentiment distribution.

        Args:
            sentiment_data: Dictionary with sentiment labels and ratios
            title: Chart title
            save_path: Optional path to save the chart

        Returns:
            Path to saved chart
        """
        fig, ax = plt.subplots(figsize=(10, 8))

        labels = list(sentiment_data.keys())
        sizes = list(sentiment_data.values())
        colors = [
            self.SENTIMENT_COLORS.get(label.lower().replace(" ", "_"), "#9E9E9E")
            for label in labels
        ]

        wedges, texts, autotexts = ax.pie(
            sizes,
            labels=labels,
            colors=colors,
            autopct="%1.1f%%",
            startangle=90,
            explode=[0.02] * len(labels),
        )

        ax.set_title(title, fontsize=16, fontweight="bold")

        # Save chart
        if not save_path:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = self.output_dir / f"sentiment_pie_{timestamp}.png"

        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

        self.logger.info(f"Saved pie chart to {save_path}")
        return str(save_path)

    def sentiment_timeline(
        self,
        timeline_data: Dict[str, float],
        title: str = "Sentiment Over Time",
        cryptocurrency: Optional[str] = None,
        save_path: Optional[str] = None,
    ) -> str:
        """Create a timeline chart of sentiment.

        Args:
            timeline_data: Dictionary with timestamps and sentiment values
            title: Chart title
            cryptocurrency: Optional cryptocurrency name for title
            save_path: Optional path to save the chart

        Returns:
            Path to saved chart
        """
        fig, ax = plt.subplots(figsize=(14, 6))

        # Parse timestamps and values
        timestamps = [datetime.fromisoformat(ts) for ts in timeline_data.keys()]
        values = list(timeline_data.values())

        # Create gradient color based on sentiment
        colors = ["#4CAF50" if v >= 0 else "#F44336" for v in values]

        ax.bar(timestamps, values, color=colors, alpha=0.7, width=0.03)
        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)

        # Fill areas
        ax.fill_between(
            timestamps,
            values,
            0,
            where=[v >= 0 for v in values],
            alpha=0.3,
            color="#4CAF50",
            interpolate=True,
        )
        ax.fill_between(
            timestamps,
            values,
            0,
            where=[v < 0 for v in values],
            alpha=0.3,
            color="#F44336",
            interpolate=True,
        )

        # Format x-axis
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d %H:%M"))
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        plt.xticks(rotation=45)

        # Labels
        if cryptocurrency:
            title = f"{title} - {cryptocurrency.upper()}"
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xlabel("Time")
        ax.set_ylabel("Sentiment Score")
        ax.set_ylim(-1, 1)

        plt.tight_layout()

        # Save chart
        if not save_path:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = self.output_dir / f"sentiment_timeline_{timestamp}.png"

        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

        self.logger.info(f"Saved timeline chart to {save_path}")
        return str(save_path)

    def platform_comparison(
        self,
        platform_data: Dict[str, Dict],
        title: str = "Platform Sentiment Comparison",
        save_path: Optional[str] = None,
    ) -> str:
        """Create a comparison chart across platforms.

        Args:
            platform_data: Dictionary with platform sentiment data
            title: Chart title
            save_path: Optional path to save the chart

        Returns:
            Path to saved chart
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        platforms = list(platform_data.keys())
        sentiments = [d.get("mean_sentiment", 0) for d in platform_data.values()]
        counts = [d.get("count", 0) for d in platform_data.values()]
        colors = [self.PLATFORM_COLORS.get(p, "#9E9E9E") for p in platforms]

        # Sentiment comparison
        bars1 = axes[0].bar(platforms, sentiments, color=colors, alpha=0.8)
        axes[0].axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        axes[0].set_title("Mean Sentiment by Platform", fontsize=12)
        axes[0].set_ylabel("Sentiment Score")
        axes[0].set_ylim(-1, 1)

        # Add value labels
        for bar, val in zip(bars1, sentiments):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{val:.3f}",
                ha="center",
                fontsize=10,
            )

        # Post count comparison
        bars2 = axes[1].bar(platforms, counts, color=colors, alpha=0.8)
        axes[1].set_title("Post Count by Platform", fontsize=12)
        axes[1].set_ylabel("Number of Posts")

        for bar, val in zip(bars2, counts):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                str(val),
                ha="center",
                fontsize=10,
            )

        fig.suptitle(title, fontsize=14, fontweight="bold")
        plt.tight_layout()

        # Save chart
        if not save_path:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = self.output_dir / f"platform_comparison_{timestamp}.png"

        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

        self.logger.info(f"Saved platform comparison to {save_path}")
        return str(save_path)

    def crypto_heatmap(
        self,
        crypto_sentiments: Dict[str, CryptoSentiment],
        title: str = "Cryptocurrency Sentiment Heatmap",
        save_path: Optional[str] = None,
    ) -> str:
        """Create a heatmap of cryptocurrency sentiments.

        Args:
            crypto_sentiments: Dictionary of CryptoSentiment objects
            title: Chart title
            save_path: Optional path to save the chart

        Returns:
            Path to saved chart
        """
        if not crypto_sentiments:
            self.logger.warning("No data for heatmap")
            return ""

        # Prepare data
        cryptos = list(crypto_sentiments.keys())
        metrics = ["mean_sentiment", "positive_ratio", "negative_ratio", "trending_score"]

        data = []
        for crypto in cryptos:
            cs = crypto_sentiments[crypto]
            data.append([
                cs.mean_sentiment,
                cs.positive_ratio,
                cs.negative_ratio,
                cs.trending_score,
            ])

        fig, ax = plt.subplots(figsize=(12, max(6, len(cryptos) * 0.5)))

        # Create heatmap
        im = ax.imshow(data, cmap="RdYlGn", aspect="auto", vmin=-1, vmax=1)

        # Set ticks
        ax.set_xticks(np.arange(len(metrics)))
        ax.set_yticks(np.arange(len(cryptos)))
        ax.set_xticklabels(["Sentiment", "Positive %", "Negative %", "Trending"])
        ax.set_yticklabels([c.upper() for c in cryptos])

        # Rotate x labels
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

        # Add colorbar
        cbar = ax.figure.colorbar(im, ax=ax)
        cbar.ax.set_ylabel("Score", rotation=-90, va="bottom")

        # Add text annotations
        for i in range(len(cryptos)):
            for j in range(len(metrics)):
                text = ax.text(
                    j, i, f"{data[i][j]:.2f}",
                    ha="center", va="center", color="black", fontsize=9
                )

        ax.set_title(title, fontsize=14, fontweight="bold")
        plt.tight_layout()

        # Save chart
        if not save_path:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = self.output_dir / f"crypto_heatmap_{timestamp}.png"

        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

        self.logger.info(f"Saved heatmap to {save_path}")
        return str(save_path)

    def fear_greed_gauge(
        self,
        fear_greed_index: float,
        title: str = "Market Fear & Greed Index",
        save_path: Optional[str] = None,
    ) -> str:
        """Create a gauge chart for the fear/greed index.

        Args:
            fear_greed_index: Index value (0-100)
            title: Chart title
            save_path: Optional path to save the chart

        Returns:
            Path to saved chart
        """
        fig, ax = plt.subplots(figsize=(10, 6), subplot_kw=dict(projection="polar"))

        # Create gauge
        theta = np.linspace(0, np.pi, 100)
        colors = plt.cm.RdYlGn(np.linspace(0, 1, 100))

        for i in range(99):
            ax.bar(
                (theta[i] + theta[i + 1]) / 2,
                1,
                width=theta[1] - theta[0],
                bottom=0.5,
                color=colors[i],
                alpha=0.8,
            )

        # Add needle
        needle_angle = np.pi * (1 - fear_greed_index / 100)
        ax.annotate(
            "",
            xy=(needle_angle, 1.3),
            xytext=(needle_angle, 0.5),
            arrowprops=dict(arrowstyle="->", color="black", lw=3),
        )

        # Configure polar plot
        ax.set_theta_zero_location("W")
        ax.set_theta_direction(-1)
        ax.set_ylim(0, 1.5)
        ax.set_yticks([])
        ax.set_xticks([0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi])
        ax.set_xticklabels(["Greed", "", "Neutral", "", "Fear"])

        # Add center text
        ax.text(
            np.pi / 2, 0, f"{fear_greed_index:.0f}",
            ha="center", va="center", fontsize=36, fontweight="bold"
        )

        # Determine label
        if fear_greed_index >= 75:
            label = "Extreme Greed"
        elif fear_greed_index >= 55:
            label = "Greed"
        elif fear_greed_index >= 45:
            label = "Neutral"
        elif fear_greed_index >= 25:
            label = "Fear"
        else:
            label = "Extreme Fear"

        ax.text(
            np.pi / 2, -0.3, label,
            ha="center", va="center", fontsize=14
        )

        plt.title(title, fontsize=14, fontweight="bold", y=1.1)

        # Save chart
        if not save_path:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = self.output_dir / f"fear_greed_{timestamp}.png"

        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

        self.logger.info(f"Saved fear/greed gauge to {save_path}")
        return str(save_path)

    def word_cloud(
        self,
        text: str,
        title: str = "Word Cloud",
        save_path: Optional[str] = None,
    ) -> str:
        """Generate a word cloud from text.

        Args:
            text: Text to generate word cloud from
            title: Chart title
            save_path: Optional path to save the chart

        Returns:
            Path to saved chart
        """
        if not WORDCLOUD_AVAILABLE:
            self.logger.warning("WordCloud not available, skipping")
            return ""

        wordcloud = WordCloud(
            width=1200,
            height=600,
            background_color="white",
            colormap="viridis",
            max_words=100,
            min_font_size=10,
        ).generate(text)

        fig, ax = plt.subplots(figsize=(14, 7))
        ax.imshow(wordcloud, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(title, fontsize=14, fontweight="bold")

        # Save chart
        if not save_path:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = self.output_dir / f"wordcloud_{timestamp}.png"

        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

        self.logger.info(f"Saved word cloud to {save_path}")
        return str(save_path)

    def create_dashboard(
        self,
        market_sentiment: MarketSentiment,
        save_path: Optional[str] = None,
    ) -> str:
        """Create a comprehensive dashboard with multiple charts.

        Args:
            market_sentiment: MarketSentiment analysis result
            save_path: Optional path to save the chart

        Returns:
            Path to saved dashboard
        """
        if not PLOTLY_AVAILABLE:
            self.logger.warning("Plotly not available, using matplotlib fallback")
            return self._create_matplotlib_dashboard(market_sentiment, save_path)

        fig = make_subplots(
            rows=2,
            cols=2,
            specs=[
                [{"type": "indicator"}, {"type": "pie"}],
                [{"type": "bar"}, {"type": "heatmap"}],
            ],
            subplot_titles=(
                "Fear & Greed Index",
                "Sentiment Distribution",
                "Top Cryptocurrencies",
                "Platform Breakdown",
            ),
        )

        # Fear & Greed Gauge
        fig.add_trace(
            go.Indicator(
                mode="gauge+number",
                value=market_sentiment.fear_greed_index,
                domain={"x": [0, 1], "y": [0, 1]},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "darkblue"},
                    "steps": [
                        {"range": [0, 25], "color": "#B71C1C"},
                        {"range": [25, 45], "color": "#F44336"},
                        {"range": [45, 55], "color": "#9E9E9E"},
                        {"range": [55, 75], "color": "#4CAF50"},
                        {"range": [75, 100], "color": "#00C853"},
                    ],
                },
            ),
            row=1,
            col=1,
        )

        # Sentiment Distribution Pie
        crypto_list = list(market_sentiment.cryptocurrencies.values())[:8]
        if crypto_list:
            labels = [cs.cryptocurrency.upper() for cs in crypto_list]
            values = [cs.total_mentions for cs in crypto_list]
            colors = [
                "#4CAF50" if cs.mean_sentiment >= 0 else "#F44336"
                for cs in crypto_list
            ]

            fig.add_trace(
                go.Pie(labels=labels, values=values, marker_colors=colors),
                row=1,
                col=2,
            )

        # Top Cryptos Bar Chart
        if crypto_list:
            fig.add_trace(
                go.Bar(
                    x=[cs.cryptocurrency.upper() for cs in crypto_list],
                    y=[cs.mean_sentiment for cs in crypto_list],
                    marker_color=[
                        "#4CAF50" if cs.mean_sentiment >= 0 else "#F44336"
                        for cs in crypto_list
                    ],
                ),
                row=2,
                col=1,
            )

        fig.update_layout(
            title_text=f"Crypto Market Sentiment Dashboard - {market_sentiment.market_mood.upper()}",
            showlegend=False,
            height=800,
        )

        # Save chart
        if not save_path:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = self.output_dir / f"dashboard_{timestamp}.html"

        fig.write_html(str(save_path))
        self.logger.info(f"Saved interactive dashboard to {save_path}")
        return str(save_path)

    def _create_matplotlib_dashboard(
        self,
        market_sentiment: MarketSentiment,
        save_path: Optional[str] = None,
    ) -> str:
        """Create dashboard using matplotlib (fallback)."""
        fig = plt.figure(figsize=(16, 12))

        # Title
        fig.suptitle(
            f"Crypto Market Sentiment Dashboard\n"
            f"Market Mood: {market_sentiment.market_mood.upper()} | "
            f"Fear/Greed: {market_sentiment.fear_greed_index:.0f}",
            fontsize=16,
            fontweight="bold",
        )

        # Create subplots
        gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

        # Top cryptos bar chart
        ax1 = fig.add_subplot(gs[0, :])
        crypto_list = list(market_sentiment.cryptocurrencies.values())[:10]
        if crypto_list:
            names = [cs.cryptocurrency.upper() for cs in crypto_list]
            sentiments = [cs.mean_sentiment for cs in crypto_list]
            colors = ["#4CAF50" if s >= 0 else "#F44336" for s in sentiments]

            bars = ax1.bar(names, sentiments, color=colors, alpha=0.8)
            ax1.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
            ax1.set_title("Top Cryptocurrencies by Sentiment", fontsize=12)
            ax1.set_ylabel("Sentiment Score")
            ax1.set_ylim(-1, 1)

        # Sentiment distribution pie
        ax2 = fig.add_subplot(gs[1, 0])
        if crypto_list:
            positive = sum(1 for cs in crypto_list if cs.mean_sentiment > 0.2)
            negative = sum(1 for cs in crypto_list if cs.mean_sentiment < -0.2)
            neutral = len(crypto_list) - positive - negative

            ax2.pie(
                [positive, neutral, negative],
                labels=["Bullish", "Neutral", "Bearish"],
                colors=["#4CAF50", "#9E9E9E", "#F44336"],
                autopct="%1.0f%%",
                startangle=90,
            )
            ax2.set_title("Sentiment Distribution", fontsize=12)

        # Summary stats
        ax3 = fig.add_subplot(gs[1, 1])
        ax3.axis("off")
        stats_text = (
            f"Total Posts Analyzed: {market_sentiment.total_posts_analyzed}\n\n"
            f"Overall Sentiment: {market_sentiment.overall_sentiment:.3f}\n\n"
            f"Trending Cryptos:\n"
            f"  {', '.join(market_sentiment.trending_cryptos[:5])}\n\n"
            f"Top Gainers:\n"
            f"  {', '.join(market_sentiment.top_gainers_sentiment[:3])}\n\n"
            f"Top Losers:\n"
            f"  {', '.join(market_sentiment.top_losers_sentiment[:3])}"
        )
        ax3.text(0.1, 0.9, stats_text, transform=ax3.transAxes, fontsize=11,
                 verticalalignment="top", fontfamily="monospace")
        ax3.set_title("Summary Statistics", fontsize=12)

        # Save
        if not save_path:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = self.output_dir / f"dashboard_{timestamp}.png"

        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

        self.logger.info(f"Saved dashboard to {save_path}")
        return str(save_path)
