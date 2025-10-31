#!/usr/bin/env python3
"""
Demo script for the Contextual Personal Assistant
Demonstrates the key features with sample data
"""

import time
import random
import os
from pathlib import Path
from dotenv import load_dotenv

from src.agents.ingestion_agent import IngestionAgent
from src.agents.thinking_agent import ThinkingAgent
from src.utils.context_manager import ContextManager

# Load environment variables from .env file
load_dotenv()

# Verify OpenRouter API key is loaded
api_key = os.getenv("OPENROUTER_API_KEY")
if not api_key:
    print("⚠️ Warning: OPENROUTER_API_KEY not found in environment variables")
else:
    print("✅ OpenRouter API key loaded successfully")

def print_header(title):
    """Print a formatted header"""
    print("\n" + "="*60)
    print(f"🧠 {title}")
    print("="*60)

def print_step(step, description):
    """Print a formatted step"""
    print(f"\n{step}. {description}")
    print("-" * 40)

def demo_note_processing(agent):
    """Demonstrate note processing"""
    print_header("DEMO: Note Processing")
    
    sample_notes = [
        "Call Sarah about the Q3 budget review next Monday",
        "Remember to pick up coffee for the office meeting",
        "Idea: new company logo should use blue and green colors",
        "Schedule design review meeting for Project Alpha next week",
        "Email John about the marketing campaign deadline",
        "Buy groceries: milk, bread, eggs, coffee",
        "Research competitors for the product launch",
        "Book flight tickets for the conference in Seattle",
        "Draft proposal for the new client meeting",
        "Remind team about the sprint retrospective tomorrow"
    ]
    
    print_step(1, "Processing sample notes...")
    
    processed_results = []
    for i, note in enumerate(sample_notes, 1):
        print(f"\n📝 Processing note {i}: '{note}'")
        
        result = agent.process_note(note)
        if result.success:
            card = result.card
            envelope = result.envelope
            
            print(f"   ✅ Created {card.card_type.value.title()} card")
            print(f"   📋 Description: {card.description}")
            
            if card.assignee:
                print(f"   👤 Assignee: {card.assignee.title()}")
            
            if card.due_date:
                print(f"   📅 Due: {card.due_date.strftime('%Y-%m-%d')}")
            
            if envelope:
                print(f"   📁 Envelope: {envelope.name}")
            
            if card.keywords:
                print(f"   🏷️  Keywords: {', '.join(card.keywords)}")
            
            processed_results.append(result)
        else:
            print(f"   ❌ Failed: {result.error_message}")
        
        # Small delay for demo effect
        time.sleep(0.5)
    
    print(f"\n🎉 Successfully processed {len(processed_results)} notes!")
    return processed_results

def demo_context_analysis(context_manager):
    """Demonstrate context analysis"""
    print_header("DEMO: Context Analysis")
    
    print_step(1, "Analyzing current user context...")
    
    try:
        current_context = context_manager.get_current_context(limit_per_type=5)
        
        for context_type, contexts in current_context.items():
            if contexts:
                print(f"\n📊 {context_type.title()} Context:")
                for context in contexts:
                    print(f"   • {context.name.title()} (relevance: {context.relevance_score:.2f})")
        
        print_step(2, "Analyzing context patterns...")
        analysis = context_manager.analyze_context_patterns()
        
        # Most active people
        if analysis["most_active_people"]:
            print("\n👥 Most Active People:")
            for person in analysis["most_active_people"][:3]:
                print(f"   • {person['name'].title()} ({person['card_count']} recent cards)")
        
        # Trending themes
        if analysis["trending_themes"]:
            print("\n🎯 Trending Themes:")
            for theme in analysis["trending_themes"][:3]:
                print(f"   • {theme['theme'].title()} (frequency: {theme['frequency']})")
        
        # Context evolution
        evolution = analysis["context_evolution"]
        print(f"\n📈 Context Evolution:")
        print(f"   • Total contexts: {evolution['total_contexts']}")
        if evolution.get("growth_rates"):
            avg_growth = sum(evolution["growth_rates"].values()) / len(evolution["growth_rates"])
            print(f"   • Average growth rate: {avg_growth:.1f}%")
        else:
            print("   • Growth rate not available")
        
    except Exception as e:
        print(f"❌ Context analysis failed: {str(e)}")

def demo_thinking_agent(thinking_agent):
    """Demonstrate thinking agent insights"""
    print_header("DEMO: Thinking Agent Analysis")
    
    print_step(1, "Running LLM-powered intelligent analysis...")
    
    try:
        print("🤖 Analyzing data with AI...")
        # Run analysis
        results = thinking_agent.run_analysis()
        
        print(f"✅ Generated {results['insights_generated']} insights in {results['analysis_duration_ms']}ms")
        
        # Show category breakdown
        categories = results["categories"]
        print(f"\n📊 Insight Categories:")
        print(f"   • Next Steps: {categories['next_step']}")
        print(f"   • Recommendations: {categories['recommendation']}")
        print(f"   • Conflicts: {categories['conflict']}")
        print(f"   • Optimizations: {categories['optimization']}")
        
        print_step(2, "Displaying generated insights...")
        
        # Get and display insights
        insights = thinking_agent.get_active_insights(limit=5)
        
        if insights:
            for i, insight in enumerate(insights.get("insights", []), 1):
                type_emojis = {
                    "next_step": "➡️",
                    "recommendation": "💡",
                    "conflict": "⚠️",
                    "optimization": "⚡"
                }
                emoji = type_emojis.get(str(insight.get("insight_type", "")), "💭")
                
                print(f"\n{emoji} Insight {i}: {insight.get('title', '')}")
                print(f"   📝 {insight.get('description', '')}")
                print(f"   🎯 Confidence: {insight.get('confidence_score', 0):.2f}")
                
                if insight.get("suggested_action"):
                    print(f"   💡 Action: {insight.get('suggested_action')}")
        else:
            print("ℹ️  No insights generated (this is normal for a fresh system)")
            
    except Exception as e:
        print(f"❌ Thinking agent analysis failed: {str(e)}")

def demo_system_stats(agent):
    """Show system statistics"""
    print_header("DEMO: System Statistics")
    
    try:
        from src.storage.database import DatabaseManager, Card, Envelope, UserContext
        from sqlalchemy import func
        
        db_manager = DatabaseManager()
        session = db_manager.get_session()
        
        try:
            # Get basic stats
            total_cards = session.query(Card).count()
            total_envelopes = session.query(Envelope).filter(Envelope.is_active == True).count()
            active_contexts = session.query(UserContext).filter(UserContext.is_active == True).count()
            
            print(f"📊 System Statistics:")
            print(f"   • Total Cards: {total_cards}")
            print(f"   • Active Envelopes: {total_envelopes}")
            print(f"   • Active Contexts: {active_contexts}")
            
            # Card type distribution
            card_types = session.query(
                Card.card_type, 
                func.count(Card.id)
            ).group_by(Card.card_type).all()
            
            if card_types:
                print(f"\n📋 Card Type Distribution:")
                for card_type, count in card_types:
                    percentage = (count / total_cards * 100) if total_cards > 0 else 0
                    print(f"   • {card_type.title()}: {count} ({percentage:.1f}%)")
            
            # Status distribution
            statuses = session.query(
                Card.status,
                func.count(Card.id)
            ).group_by(Card.status).all()
            
            if statuses:
                print(f"\n⚡ Status Distribution:")
                for status, count in statuses:
                    percentage = (count / total_cards * 100) if total_cards > 0 else 0
                    print(f"   • {status.replace('_', ' ').title()}: {count} ({percentage:.1f}%)")
                    
        finally:
            session.close()
            
    except Exception as e:
        print(f"❌ Failed to get system stats: {str(e)}")

def main():
    """Run the complete demo"""
    print("🧠 Contextual Personal Assistant Demo")
    print("====================================")
    print("This demo showcases the key features of the system")
    print("with sample data and real AI processing.\n")
    
    # Initialize components
    print("🚀 Initializing system components...")
    
    try:
        # Ensure data directory exists
        Path("./data").mkdir(exist_ok=True)
        
        # Initialize agents
        print("📝 Initializing Ingestion Agent...")
        agent = IngestionAgent()
        
        print("🤖 Initializing Thinking Agent with LLM capabilities...")
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OpenRouter API key is required. Please set OPENROUTER_API_KEY environment variable.")
        thinking_agent = ThinkingAgent(api_key=api_key)
        
        print("🧠 Initializing Context Manager...")
        context_manager = ContextManager()
        
        print("✅ System initialized successfully!\n")
        
        # Run demo sections
        demo_note_processing(agent)
        time.sleep(1)
        
        demo_context_analysis(context_manager)
        time.sleep(1)
        
        demo_thinking_agent(thinking_agent)
        time.sleep(1)
        
        demo_system_stats(agent)
        
        # Conclusion
        print_header("DEMO COMPLETE")
        print("🎉 Demo completed successfully!")
        print("\nWhat you've seen:")
        print("• 📝 Automatic note processing and classification")
        print("• 🧠 Dynamic context management")
        print("• 💡 Intelligent insights and recommendations") 
        print("• 📊 System analytics and statistics")
        print("\nNext steps:")
        print("• Try the CLI: python cli.py --help")
        print("• Start the web interface: streamlit run app.py")
        print("• Process your own notes and see the magic!")
        
    except Exception as e:
        print(f"❌ Demo failed: {str(e)}")
        print("\nTroubleshooting:")
        print("• Run setup.py first: python setup.py")
        print("• Check that all dependencies are installed")
        print("• Make sure you're in the project root directory")

if __name__ == "__main__":
    main()