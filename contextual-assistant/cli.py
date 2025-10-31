"""
Command Line Interface for the Contextual Personal Assistant
"""

import typer
import json
from typing import Optional
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from datetime import datetime
import os
from pathlib import Path

from src.agents.ingestion_agent import IngestionAgent
from src.agents.thinking_agent import ThinkingAgent
from src.utils.context_manager import ContextManager
from src.storage.database import DatabaseManager

app = typer.Typer(
    name="personal-assistant",
    help="🧠 Contextual Personal Assistant - Transform your notes into organized knowledge",
    rich_markup_mode="rich"
)
console = Console()

# Global instances
agent = None
thinking_agent = None
context_manager = None

def get_agents():
    """Initialize agents lazily"""
    global agent, thinking_agent, context_manager
    
    if agent is None:
        database_path = os.getenv("DATABASE_PATH", "./data/assistant.db")
        
        # Ensure data directory exists
        Path("./data").mkdir(exist_ok=True)
        
        agent = IngestionAgent(database_url=f"sqlite:///{database_path}")
        thinking_agent = ThinkingAgent(database_url=f"sqlite:///{database_path}")
        context_manager = ContextManager(database_url=f"sqlite:///{database_path}")
    
    return agent, thinking_agent, context_manager

@app.command()
def process(
    note: str = typer.Argument(..., help="The note to process"),
    show_details: bool = typer.Option(False, "--details", "-d", help="Show detailed processing information")
):
    """
    🚀 Process a raw note into a structured card
    
    Example: personal-assistant process "Call Sarah about the Q3 budget next Monday"
    """
    ing_agent, _, _ = get_agents()
    
    console.print(f"[bold blue]Processing note:[/bold blue] {note}")
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Processing...", total=None)
        
        try:
            result = ing_agent.process_note(note)
            progress.update(task, completed=True)
            
            if result.success:
                console.print("[bold green]✅ Successfully processed![/bold green]\n")
                
                # Display card information
                card = result.card
                envelope = result.envelope
                
                # Create card display
                card_info = f"""
[bold]Type:[/bold] {card.card_type.value.title()}
[bold]Description:[/bold] {card.description}
[bold]Priority:[/bold] {card.priority.value.title()}
[bold]Status:[/bold] {card.status.value.replace('_', ' ').title()}
"""
                
                # Always show assignee and due date fields when present
                card_info += f"[bold]Assignee:[/bold] {card.assignee.title() if card.assignee else 'Not assigned'}\n"
                card_info += f"[bold]Due Date:[/bold] {card.due_date.strftime('%Y-%m-%d') if card.due_date else 'No due date'}\n"
                
                if card.location:
                    card_info += f"[bold]Location:[/bold] {card.location}\n"
                
                if card.keywords:
                    card_info += f"[bold]Keywords:[/bold] {', '.join(card.keywords)}\n"
                
                console.print(Panel(card_info.strip(), title="📋 Created Card", border_style="green"))
                
                # Display envelope information
                if envelope:
                    envelope_info = f"""
[bold]Name:[/bold] {envelope.name}
[bold]Type:[/bold] {envelope.envelope_type.title()}
[bold]Total Cards:[/bold] {envelope.card_count}
"""
                    console.print(Panel(envelope_info.strip(), title="📁 Envelope", border_style="blue"))
                
                # Show processing details if requested
                if show_details:
                    details = f"""
[bold]Processing Time:[/bold] {result.processing_time_ms}ms
[bold]Confidence Scores:[/bold]
"""
                    for card_type, score in result.confidence_scores.items():
                        details += f"  • {card_type.title()}: {score:.2f}\n"
                    
                    console.print(Panel(details.strip(), title="🔍 Processing Details", border_style="yellow"))
                
            else:
                console.print(f"[bold red]❌ Processing failed:[/bold red] {result.error_message}")
                
        except Exception as e:
            progress.update(task, completed=True)
            console.print(f"[bold red]❌ Error:[/bold red] {str(e)}")

@app.command()
def list_cards(
    card_type: Optional[str] = typer.Option(None, "--type", "-t", help="Filter by card type (task, reminder, idea)"),
    status: Optional[str] = typer.Option(None, "--status", "-s", help="Filter by status (pending, completed, etc.)"),
    limit: int = typer.Option(10, "--limit", "-l", help="Maximum number of cards to show")
):
    """
    📋 List existing cards with optional filters
    """
    _, _, _ = get_agents()
    
    # Get database session
    db_manager = DatabaseManager()
    session = db_manager.get_session()
    
    try:
        from src.storage.database import Card
        
        query = session.query(Card)
        
        if card_type:
            query = query.filter(Card.card_type == card_type.lower())
        
        if status:
            query = query.filter(Card.status == status.lower().replace(' ', '_'))
        
        cards = query.order_by(Card.created_at.desc()).limit(limit).all()
        
        if not cards:
            console.print("[yellow]No cards found matching the criteria.[/yellow]")
            return
        
        # Create table
        table = Table(title=f"📋 Cards ({len(cards)} found)")
        table.add_column("ID", style="cyan", no_wrap=True)
        table.add_column("Type", style="green")
        table.add_column("Description", style="white", max_width=40)
        table.add_column("Status", style="yellow")
        table.add_column("Priority", style="red")
        table.add_column("Due Date", style="blue")
        table.add_column("Assignee", style="magenta")
        
        for card in cards:
            due_date = card.due_date.strftime('%m-%d') if card.due_date else "-"
            assignee = card.assignee.title() if card.assignee else "-"
            
            table.add_row(
                str(card.id),
                card.card_type.title(),
                card.description[:40] + "..." if len(card.description) > 40 else card.description,
                card.status.replace('_', ' ').title(),
                card.priority.title(),
                due_date,
                assignee
            )
        
        console.print(table)
        
    finally:
        session.close()

@app.command()
def list_envelopes(
    limit: int = typer.Option(10, "--limit", "-l", help="Maximum number of envelopes to show")
):
    """
    📁 List existing envelopes
    """
    _, _, _ = get_agents()
    
    # Get database session
    db_manager = DatabaseManager()
    session = db_manager.get_session()
    
    try:
        from src.storage.database import Envelope
        
        envelopes = session.query(Envelope).filter(
            Envelope.is_active == True
        ).order_by(Envelope.card_count.desc()).limit(limit).all()
        
        if not envelopes:
            console.print("[yellow]No envelopes found.[/yellow]")
            return
        
        # Create table
        table = Table(title=f"📁 Envelopes ({len(envelopes)} found)")
        table.add_column("ID", style="cyan", no_wrap=True)
        table.add_column("Name", style="green")
        table.add_column("Type", style="yellow")
        table.add_column("Cards", style="red", justify="right")
        table.add_column("Created", style="blue")
        
        for envelope in envelopes:
            created_date = envelope.created_at.strftime('%Y-%m-%d')
            
            table.add_row(
                str(envelope.id),
                envelope.name,
                envelope.envelope_type.title(),
                str(envelope.card_count),
                created_date
            )
        
        console.print(table)
        
    finally:
        session.close()

@app.command()
def context(
    analyze: bool = typer.Option(False, "--analyze", "-a", help="Show context analysis")
):
    """
    🧠 Show current user context
    """
    _, _, ctx_manager = get_agents()
    
    if analyze:
        console.print("[bold blue]🔍 Analyzing context patterns...[/bold blue]\n")
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Analyzing...", total=None)
            
            try:
                analysis = ctx_manager.analyze_context_patterns()
                progress.update(task, completed=True)
                
                # Display most active people
                if analysis["most_active_people"]:
                    people_table = Table(title="👥 Most Active People")
                    people_table.add_column("Name", style="green")
                    people_table.add_column("Relevance", style="yellow")
                    people_table.add_column("Recent Cards", style="red")
                    
                    for person in analysis["most_active_people"][:5]:
                        people_table.add_row(
                            person["name"],
                            f"{person['relevance_score']:.2f}",
                            str(person["card_count"])
                        )
                    
                    console.print(people_table)
                    console.print()
                
                # Display trending themes
                if analysis["trending_themes"]:
                    themes_table = Table(title="🎯 Trending Themes")
                    themes_table.add_column("Theme", style="green")
                    themes_table.add_column("Frequency", style="red")
                    
                    for theme in analysis["trending_themes"][:5]:
                        themes_table.add_row(
                            theme["theme"],
                            str(theme["frequency"])
                        )
                    
                    console.print(themes_table)
                    console.print()
                
                # Display context evolution
                evolution = analysis["context_evolution"]
                evolution_info = f"""
[bold]Total Contexts:[/bold] {evolution['total_contexts']}
[bold]New This Month:[/bold] {evolution['monthly_new']}
[bold]New This Week:[/bold] {evolution['weekly_new']}
[bold]Growth Rate:[/bold] {evolution['growth_rate']:.1f}%
"""
                console.print(Panel(evolution_info.strip(), title="📊 Context Evolution", border_style="blue"))
                
            except Exception as e:
                progress.update(task, completed=True)
                console.print(f"[bold red]❌ Error analyzing context:[/bold red] {str(e)}")
    
    else:
        # Show current context
        context_data = ctx_manager.get_current_context(limit_per_type=5)
        
        for context_type, contexts in context_data.items():
            if contexts:
                table = Table(title=f"{context_type.title()} Context")
                table.add_column("Name", style="green")
                table.add_column("Relevance", style="yellow")
                table.add_column("Last Referenced", style="blue")
                
                for context in contexts:
                    last_ref = context.last_referenced.strftime('%Y-%m-%d')
                    table.add_row(
                        context.name.title(),
                        f"{context.relevance_score:.2f}",
                        last_ref
                    )
                
                console.print(table)
                console.print()

@app.command()
def insights(
    limit: int = typer.Option(10, "--limit", "-l", help="Maximum number of insights to show"),
    run_analysis: bool = typer.Option(False, "--analyze", "-a", help="Run new analysis first")
):
    """
    💡 Show thinking agent insights
    """
    _, think_agent, _ = get_agents()
    
    if run_analysis:
        console.print("[bold blue]🧠 Running thinking agent analysis...[/bold blue]\n")
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Analyzing...", total=None)
            
            try:
                results = think_agent.run_analysis()
                progress.update(task, completed=True)
                
                # Show analysis results
                results_info = f"""
[bold]Insights Generated:[/bold] {results['insights_generated']}
[bold]Analysis Time:[/bold] {results['analysis_duration_ms']}ms
[bold]Categories:[/bold]
  • Next Steps: {results['categories']['next_step']}
  • Recommendations: {results['categories']['recommendation']}
  • Conflicts: {results['categories']['conflict']}  
  • Optimizations: {results['categories']['optimization']}
"""
                console.print(Panel(results_info.strip(), title="🧠 Analysis Results", border_style="green"))
                console.print()
                
            except Exception as e:
                progress.update(task, completed=True)
                console.print(f"[bold red]❌ Error running analysis:[/bold red] {str(e)}")
                return
    
    # Get and display insights
    try:
        insights = think_agent.get_active_insights(limit=limit)
        
        if not insights:
            console.print("[yellow]No active insights found. Try running --analyze first.[/yellow]")
            return
        
        for i, insight in enumerate(insights, 1):
            # Choose color based on insight type
            type_colors = {
                "next_step": "green",
                "recommendation": "blue", 
                "conflict": "red",
                "optimization": "yellow"
            }
            color = type_colors.get(insight.insight_type.value, "white")
            
            # Choose emoji based on type
            type_emojis = {
                "next_step": "➡️",
                "recommendation": "💡",
                "conflict": "⚠️", 
                "optimization": "⚡"
            }
            emoji = type_emojis.get(insight.insight_type.value, "💭")
            
            insight_info = f"""
[bold]Type:[/bold] {insight.insight_type.value.replace('_', ' ').title()}
[bold]Confidence:[/bold] {insight.confidence_score:.2f}
[bold]Priority:[/bold] {insight.priority.value.title()}

{insight.description}
"""
            
            if insight.suggested_action:
                insight_info += f"\n[bold]Suggested Action:[/bold] {insight.suggested_action}"
            
            console.print(Panel(
                insight_info.strip(), 
                title=f"{emoji} Insight {i}: {insight.title}",
                border_style=color
            ))
            console.print()
            
    except Exception as e:
        console.print(f"[bold red]❌ Error getting insights:[/bold red] {str(e)}")

@app.command()
def stats():
    """
    📊 Show system statistics
    """
    _, _, _ = get_agents()
    
    # Get database session
    db_manager = DatabaseManager()
    session = db_manager.get_session()
    
    try:
        from src.storage.database import Card, Envelope, UserContext, ThinkingInsight
        from sqlalchemy import func
        
        # Get counts
        total_cards = session.query(Card).count()
        total_envelopes = session.query(Envelope).filter(Envelope.is_active == True).count()
        active_contexts = session.query(UserContext).filter(UserContext.is_active == True).count()
        recent_insights = session.query(ThinkingInsight).filter(
            ThinkingInsight.is_dismissed == False,
            ThinkingInsight.is_acted_upon == False
        ).count()
        
        # Get card type distribution
        card_types = session.query(
            Card.card_type, 
            func.count(Card.id)
        ).group_by(Card.card_type).all()
        
        # Get status distribution
        statuses = session.query(
            Card.status,
            func.count(Card.id)
        ).group_by(Card.status).all()
        
        # Create main stats panel
        stats_info = f"""
[bold]Total Cards:[/bold] {total_cards}
[bold]Active Envelopes:[/bold] {total_envelopes}
[bold]Active Contexts:[/bold] {active_contexts}
[bold]Pending Insights:[/bold] {recent_insights}
"""
        console.print(Panel(stats_info.strip(), title="📊 System Statistics", border_style="blue"))
        console.print()
        
        # Card types table
        if card_types:
            types_table = Table(title="Card Types Distribution")
            types_table.add_column("Type", style="green")
            types_table.add_column("Count", style="red", justify="right")
            types_table.add_column("Percentage", style="yellow", justify="right")
            
            for card_type, count in card_types:
                percentage = (count / total_cards * 100) if total_cards > 0 else 0
                types_table.add_row(
                    card_type.title(),
                    str(count),
                    f"{percentage:.1f}%"
                )
            
            console.print(types_table)
            console.print()
        
        # Status distribution table
        if statuses:
            status_table = Table(title="Status Distribution")
            status_table.add_column("Status", style="green")
            status_table.add_column("Count", style="red", justify="right")
            status_table.add_column("Percentage", style="yellow", justify="right")
            
            for status, count in statuses:
                percentage = (count / total_cards * 100) if total_cards > 0 else 0
                status_table.add_row(
                    status.replace('_', ' ').title(),
                    str(count),
                    f"{percentage:.1f}%"
                )
            
            console.print(status_table)
        
    finally:
        session.close()

@app.command()
def setup():
    """
    🔧 Setup the system (create database, download models, etc.)
    """
    console.print("[bold blue]🔧 Setting up Contextual Personal Assistant...[/bold blue]\n")
    
    with console.status("[bold green]Setting up...", spinner="dots"):
        try:
            # Create data directory
            Path("./data").mkdir(exist_ok=True)
            console.print("✅ Created data directory")
            
            # Initialize database
            db_manager = DatabaseManager()
            console.print("✅ Initialized database")
            
            # Try to initialize agents (this will download models if needed)
            get_agents()
            console.print("✅ Initialized AI agents")
            
            console.print("\n[bold green]🎉 Setup complete![/bold green]")
            console.print("\n[bold]Next steps:[/bold]")
            console.print("1. Try: [cyan]personal-assistant process \"Call John about the meeting\"[/cyan]")
            console.print("2. View cards: [cyan]personal-assistant list-cards[/cyan]")
            console.print("3. Check insights: [cyan]personal-assistant insights --analyze[/cyan]")
            
        except Exception as e:
            console.print(f"[bold red]❌ Setup failed:[/bold red] {str(e)}")
            console.print("\n[bold]Troubleshooting:[/bold]")
            console.print("1. Make sure you have Python 3.8+ installed")
            console.print("2. Install dependencies: [cyan]pip install -r requirements.txt[/cyan]")
            console.print("3. Download spaCy model: [cyan]python -m spacy download en_core_web_sm[/cyan]")

if __name__ == "__main__":
    app()