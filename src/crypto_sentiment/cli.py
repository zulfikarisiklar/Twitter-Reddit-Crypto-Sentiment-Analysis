"""Command-line interface for the Crypto Sentiment Analyzer."""

import sys
from datetime import datetime
from typing import List, Optional

import click
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

from crypto_sentiment.utils.config import Config
from crypto_sentiment.utils.logger import setup_logger
from crypto_sentiment.collectors.twitter_collector import TwitterCollector
from crypto_sentiment.collectors.reddit_collector import RedditCollector
from crypto_sentiment.analyzers.sentiment import SentimentAnalyzer
from crypto_sentiment.analyzers.crypto_analyzer import CryptoSentimentAnalyzer
from crypto_sentiment.storage.database import Database
from crypto_sentiment.visualization.charts import ChartGenerator
from crypto_sentiment.visualization.reports import ReportGenerator

console = Console()


@click.group()
@click.option("--debug", is_flag=True, help="Enable debug logging")
@click.pass_context
def main(ctx, debug):
    """Crypto Sentiment Analyzer - Analyze cryptocurrency sentiment from Twitter and Reddit."""
    ctx.ensure_object(dict)
    ctx.obj["config"] = Config()
    ctx.obj["logger"] = setup_logger(level="DEBUG" if debug else "INFO")


@main.command()
@click.pass_context
def status(ctx):
    """Check the status of API connections and configuration."""
    config = ctx.obj["config"]
    validation = config.validate()

    console.print(Panel.fit("Configuration Status", style="bold blue"))

    table = Table(show_header=True, header_style="bold")
    table.add_column("Setting")
    table.add_column("Status")
    table.add_column("Value")

    # Twitter
    twitter_status = "✅ Configured" if validation["twitter_configured"] else "❌ Not configured"
    table.add_row("Twitter API", twitter_status, "***" if validation["twitter_configured"] else "Missing credentials")

    # Reddit
    reddit_status = "✅ Configured" if validation["reddit_configured"] else "❌ Not configured"
    table.add_row("Reddit API", reddit_status, "***" if validation["reddit_configured"] else "Missing credentials")

    # Database
    table.add_row("Database", "✅ Ready", validation["database_url"])

    # Model
    table.add_row("Sentiment Model", "✅ Loaded", validation["sentiment_model"])

    # Cryptocurrencies
    table.add_row("Default Cryptos", "✅ Set", ", ".join(validation["cryptocurrencies"][:5]) + "...")

    console.print(table)


@main.command()
@click.argument("query")
@click.option("--limit", "-l", default=50, help="Maximum number of posts to collect")
@click.option("--platform", "-p", type=click.Choice(["twitter", "reddit", "all"]), default="all")
@click.option("--save", "-s", is_flag=True, help="Save results to database")
@click.pass_context
def collect(ctx, query, limit, platform, save):
    """Collect posts about a cryptocurrency or topic."""
    config = ctx.obj["config"]
    all_posts = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        if platform in ["twitter", "all"]:
            if config.has_twitter_credentials():
                task = progress.add_task("Collecting from Twitter...", total=None)
                twitter = TwitterCollector(config)
                posts = twitter.collect(query, limit=limit)
                all_posts.extend(posts)
                progress.update(task, completed=True, description=f"Twitter: {len(posts)} posts")
            else:
                console.print("[yellow]Twitter API not configured, skipping...[/yellow]")

        if platform in ["reddit", "all"]:
            if config.has_reddit_credentials():
                task = progress.add_task("Collecting from Reddit...", total=None)
                reddit = RedditCollector(config)
                posts = reddit.collect(query, limit=limit)
                all_posts.extend(posts)
                progress.update(task, completed=True, description=f"Reddit: {len(posts)} posts")
            else:
                console.print("[yellow]Reddit API not configured, skipping...[/yellow]")

    console.print(f"\n[bold green]Collected {len(all_posts)} total posts[/bold green]\n")

    if save and all_posts:
        db = Database(config.database_url)
        saved = db.save_posts_batch(all_posts)
        console.print(f"[blue]Saved {saved} new posts to database[/blue]")

    # Show sample
    if all_posts:
        table = Table(title="Sample Posts", show_header=True)
        table.add_column("Platform")
        table.add_column("Author")
        table.add_column("Content", max_width=60)
        table.add_column("Likes")

        for post in all_posts[:5]:
            content = post.content[:57] + "..." if len(post.content) > 60 else post.content
            table.add_row(
                post.platform,
                post.author[:15],
                content,
                str(post.likes),
            )

        console.print(table)


@main.command()
@click.argument("text")
@click.option("--model", "-m", type=click.Choice(["vader", "textblob", "ensemble"]), default="vader")
@click.pass_context
def analyze_text(ctx, text, model):
    """Analyze sentiment of a single text."""
    analyzer = SentimentAnalyzer(model=model)
    result = analyzer.analyze(text)

    # Color based on sentiment
    if result.is_positive:
        color = "green"
        emoji = "🟢"
    elif result.is_negative:
        color = "red"
        emoji = "🔴"
    else:
        color = "yellow"
        emoji = "🟡"

    console.print(Panel(
        f"{emoji} **{result.label.value.upper()}**\n\n"
        f"Compound: {result.compound:.4f}\n"
        f"Positive: {result.positive:.4f}\n"
        f"Negative: {result.negative:.4f}\n"
        f"Neutral: {result.neutral:.4f}\n"
        f"Confidence: {result.confidence:.4f}\n"
        f"Model: {result.model}",
        title="Sentiment Analysis",
        style=color,
    ))


@main.command()
@click.option("--crypto", "-c", multiple=True, help="Cryptocurrencies to analyze (can specify multiple)")
@click.option("--limit", "-l", default=100, help="Posts per source")
@click.option("--report", "-r", is_flag=True, help="Generate full report")
@click.option("--dashboard", "-d", is_flag=True, help="Generate interactive dashboard")
@click.pass_context
def analyze(ctx, crypto, limit, report, dashboard):
    """Run full sentiment analysis on cryptocurrencies."""
    config = ctx.obj["config"]

    # Use default cryptos if none specified
    cryptos = list(crypto) if crypto else config.default_cryptocurrencies[:3]

    console.print(Panel(
        f"Analyzing: {', '.join(c.upper() for c in cryptos)}",
        title="Crypto Sentiment Analysis",
        style="bold blue",
    ))

    all_posts = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        # Collect from Twitter
        if config.has_twitter_credentials():
            for c in cryptos:
                task = progress.add_task(f"Twitter: {c}...", total=None)
                twitter = TwitterCollector(config)
                posts = twitter.collect(c, limit=limit)
                all_posts.extend(posts)
                progress.update(task, completed=True, description=f"Twitter {c}: {len(posts)}")

        # Collect from Reddit
        if config.has_reddit_credentials():
            task = progress.add_task("Reddit: crypto subreddits...", total=None)
            reddit = RedditCollector(config)
            posts = reddit.collect_crypto_subreddits(limit_per_subreddit=limit // 5)
            all_posts.extend(posts)
            progress.update(task, completed=True, description=f"Reddit: {len(posts)}")

    if not all_posts:
        console.print("[red]No posts collected. Check your API credentials.[/red]")
        return

    # Analyze sentiment
    console.print("\n[bold]Analyzing sentiment...[/bold]")
    crypto_analyzer = CryptoSentimentAnalyzer(model=config.sentiment_model)
    market_sentiment = crypto_analyzer.analyze_posts(all_posts, cryptocurrencies=cryptos)

    # Display results
    _display_market_results(market_sentiment)

    # Generate report if requested
    if report:
        console.print("\n[bold]Generating report...[/bold]")
        report_gen = ReportGenerator()
        report_path = report_gen.generate_market_report(market_sentiment)
        console.print(f"[green]Report saved to: {report_path}[/green]")

    # Generate dashboard if requested
    if dashboard:
        console.print("\n[bold]Generating dashboard...[/bold]")
        charts = ChartGenerator()
        dash_path = charts.create_dashboard(market_sentiment)
        console.print(f"[green]Dashboard saved to: {dash_path}[/green]")

    # Save to database
    db = Database(config.database_url)
    db.save_market_snapshot(market_sentiment)
    console.print("[blue]Results saved to database[/blue]")


def _display_market_results(market_sentiment):
    """Display market sentiment results in a nice table."""
    # Market overview
    mood_color = {
        "extremely_bullish": "green",
        "bullish": "green",
        "neutral": "yellow",
        "bearish": "red",
        "extremely_bearish": "red",
    }.get(market_sentiment.market_mood, "white")

    console.print(Panel(
        f"Market Mood: [bold {mood_color}]{market_sentiment.market_mood.upper()}[/bold {mood_color}]\n"
        f"Fear & Greed: {market_sentiment.fear_greed_index:.1f}/100\n"
        f"Overall Sentiment: {market_sentiment.overall_sentiment:.4f}\n"
        f"Posts Analyzed: {market_sentiment.total_posts_analyzed}",
        title="Market Overview",
        style="bold",
    ))

    # Cryptocurrency table
    if market_sentiment.cryptocurrencies:
        table = Table(title="Cryptocurrency Sentiment", show_header=True, header_style="bold")
        table.add_column("Crypto")
        table.add_column("Sentiment")
        table.add_column("Label")
        table.add_column("Mentions")
        table.add_column("Positive %")
        table.add_column("Trending")

        sorted_cryptos = sorted(
            market_sentiment.cryptocurrencies.items(),
            key=lambda x: x[1].trending_score,
            reverse=True,
        )

        for name, cs in sorted_cryptos[:10]:
            emoji = "🟢" if cs.mean_sentiment > 0.2 else "🔴" if cs.mean_sentiment < -0.2 else "🟡"
            table.add_row(
                f"{emoji} {name.upper()}",
                f"{cs.mean_sentiment:.4f}",
                cs._get_overall_label(),
                str(cs.total_mentions),
                f"{cs.positive_ratio:.1%}",
                f"{cs.trending_score:.3f}",
            )

        console.print(table)


@main.command()
@click.option("--crypto", "-c", help="Filter by cryptocurrency")
@click.option("--days", "-d", default=7, help="Number of days to include")
@click.pass_context
def history(ctx, crypto, days):
    """View historical sentiment data."""
    config = ctx.obj["config"]
    db = Database(config.database_url)

    stats = db.get_sentiment_stats(cryptocurrency=crypto, days=days)

    console.print(Panel(
        f"Period: Last {days} days\n"
        f"Cryptocurrency: {crypto.upper() if crypto else 'All'}\n"
        f"Total Posts: {stats['total_posts']}\n"
        f"Average Sentiment: {stats['avg_sentiment']:.4f}\n"
        f"Average Positive: {stats['avg_positive']:.4f}\n"
        f"Average Negative: {stats['avg_negative']:.4f}",
        title="Historical Sentiment",
        style="blue",
    ))

    # Label distribution
    if stats.get("label_distribution"):
        table = Table(title="Sentiment Distribution", show_header=True)
        table.add_column("Label")
        table.add_column("Count")

        for label, count in stats["label_distribution"].items():
            table.add_row(label, str(count))

        console.print(table)


@main.command()
@click.option("--limit", "-l", default=10, help="Number of cryptos to show")
@click.pass_context
def trending(ctx, limit):
    """Show trending cryptocurrencies."""
    config = ctx.obj["config"]
    db = Database(config.database_url)

    trending_list = db.get_trending_cryptocurrencies(limit=limit)

    if not trending_list:
        console.print("[yellow]No trending data available. Run 'analyze' first.[/yellow]")
        return

    table = Table(title="Trending Cryptocurrencies", show_header=True, header_style="bold")
    table.add_column("Rank")
    table.add_column("Cryptocurrency")
    table.add_column("Sentiment")
    table.add_column("Mentions")
    table.add_column("Trending Score")

    for i, crypto in enumerate(trending_list, 1):
        emoji = "🟢" if crypto.get("mean_sentiment", 0) > 0.2 else "🔴" if crypto.get("mean_sentiment", 0) < -0.2 else "🟡"
        table.add_row(
            str(i),
            f"{emoji} {crypto['cryptocurrency'].upper()}",
            f"{crypto.get('mean_sentiment', 0):.4f}",
            str(crypto.get("total_mentions", 0)),
            f"{crypto.get('trending_score', 0):.4f}",
        )

    console.print(table)


@main.command()
@click.option("--days", "-d", default=90, help="Remove data older than this many days")
@click.confirmation_option(prompt="Are you sure you want to cleanup old data?")
@click.pass_context
def cleanup(ctx, days):
    """Remove old data from the database."""
    config = ctx.obj["config"]
    db = Database(config.database_url)

    deleted = db.cleanup_old_data(days=days)
    console.print(f"[green]Deleted {deleted} old records[/green]")


if __name__ == "__main__":
    main()
