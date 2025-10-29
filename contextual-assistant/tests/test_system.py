"""
Test suite for the Contextual Personal Assistant
"""

import pytest
import tempfile
import os
from datetime import datetime
from pathlib import Path

from src.agents.ingestion_agent import IngestionAgent
from src.agents.thinking_agent import ThinkingAgent
from src.utils.context_manager import ContextManager
from src.nlp.processor import NLPPipeline
from src.storage.database import DatabaseManager
from src.models.schemas import CardType, Priority, Status

class TestIngestionAgent:
    """Test the main ingestion agent"""
    
    @pytest.fixture
    def temp_db_path(self):
        """Create a temporary database for testing"""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = f.name
        yield db_path
        os.unlink(db_path)
    
    @pytest.fixture
    def agent(self, temp_db_path):
        """Create an ingestion agent with temporary database"""
        return IngestionAgent(database_url=f"sqlite:///{temp_db_path}")
    
    def test_process_task_note(self, agent):
        """Test processing a task note"""
        note = "Call Sarah about the Q3 budget next Monday"
        result = agent.process_note(note)
        
        assert result.success
        assert result.card is not None
        assert result.card.card_type == CardType.TASK
        assert "sarah" in result.card.assignee.lower()
        assert result.card.description.lower() == "call sarah about the q3 budget next monday"
    
    def test_process_reminder_note(self, agent):
        """Test processing a reminder note"""
        note = "Remember to pick up milk on the way home"
        result = agent.process_note(note)
        
        assert result.success
        assert result.card is not None
        assert result.card.card_type == CardType.REMINDER
        assert "milk" in result.card.description.lower()
    
    def test_process_idea_note(self, agent):
        """Test processing an idea note"""
        note = "Idea: new logo should be blue and green"
        result = agent.process_note(note)
        
        assert result.success
        assert result.card is not None
        assert result.card.card_type == CardType.IDEA
        assert "logo" in result.card.description.lower()
    
    def test_envelope_creation(self, agent):
        """Test that envelopes are created appropriately"""
        note = "Schedule meeting with the design team for project Alpha"
        result = agent.process_note(note)
        
        assert result.success
        assert result.envelope is not None
        # Should create envelope based on project or team

class TestNLPPipeline:
    """Test the NLP processing pipeline"""
    
    @pytest.fixture
    def nlp_pipeline(self):
        """Create NLP pipeline for testing"""
        return NLPPipeline()
    
    def test_entity_extraction(self, nlp_pipeline):
        """Test entity extraction"""
        text = "Call John Smith at Google tomorrow about the marketing campaign"
        result = nlp_pipeline.process(text)
        
        assert result["success"]
        entities = result["entities"]
        
        # Should extract person
        assert len(entities.people) > 0
        assert any("john" in person.lower() for person in entities.people)
        
        # Should extract organization
        assert len(entities.organizations) > 0
        assert any("google" in org.lower() for org in entities.organizations)
    
    def test_classification(self, nlp_pipeline):
        """Test card type classification"""
        test_cases = [
            ("Call someone about something", CardType.TASK),
            ("Remember to buy groceries", CardType.REMINDER),
            ("Idea for a new feature", CardType.IDEA)
        ]
        
        for text, expected_type in test_cases:
            result = nlp_pipeline.process(text)
            assert result["success"]
            assert result["classification"].predicted_type == expected_type

class TestContextManager:
    """Test the context management system"""
    
    @pytest.fixture
    def temp_db_path(self):
        """Create a temporary database for testing"""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = f.name
        yield db_path
        os.unlink(db_path)
    
    @pytest.fixture
    def context_manager(self, temp_db_path):
        """Create context manager with temporary database"""
        return ContextManager(database_url=f"sqlite:///{temp_db_path}")
    
    def test_context_creation(self, context_manager):
        """Test creating user context"""
        card_data = {
            "assignee": "John Doe",
            "additional_entities": {"organizations": ["Acme Corp"]},
            "keywords": ["marketing", "campaign"],
            "envelope_id": None
        }
        
        contexts = context_manager.update_context_from_card(card_data)
        assert len(contexts) > 0
        
        # Should create person context
        person_contexts = [c for c in contexts if c.context_type.value == "person"]
        assert len(person_contexts) > 0
        assert person_contexts[0].name == "john doe"

class TestThinkingAgent:
    """Test the thinking agent"""
    
    @pytest.fixture
    def temp_db_path(self):
        """Create a temporary database for testing"""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = f.name
        yield db_path
        os.unlink(db_path)
    
    @pytest.fixture
    def thinking_agent(self, temp_db_path):
        """Create thinking agent with temporary database"""
        return ThinkingAgent(database_url=f"sqlite:///{temp_db_path}")
    
    def test_analysis_runs(self, thinking_agent):
        """Test that analysis runs without errors"""
        # This is a basic test - in a real scenario we'd populate the database first
        result = thinking_agent.run_analysis()
        
        assert "timestamp" in result
        assert "insights_generated" in result
        assert result["insights_generated"] >= 0

class TestIntegration:
    """Integration tests for the complete system"""
    
    @pytest.fixture
    def temp_db_path(self):
        """Create a temporary database for testing"""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = f.name
        yield db_path
        os.unlink(db_path)
    
    @pytest.fixture
    def full_system(self, temp_db_path):
        """Create all system components"""
        agent = IngestionAgent(database_url=f"sqlite:///{temp_db_path}")
        thinking_agent = ThinkingAgent(database_url=f"sqlite:///{temp_db_path}")
        context_manager = ContextManager(database_url=f"sqlite:///{temp_db_path}")
        
        return agent, thinking_agent, context_manager
    
    def test_end_to_end_workflow(self, full_system):
        """Test complete workflow from note to insights"""
        agent, thinking_agent, context_manager = full_system
        
        # Process several notes
        notes = [
            "Call Sarah about the Q3 budget next Monday",
            "Schedule design review meeting for project Alpha",
            "Idea: use blue and green colors for the new logo",
            "Remember to buy coffee for the office",
            "Email John about the marketing campaign deadline"
        ]
        
        processed_cards = []
        for note in notes:
            result = agent.process_note(note)
            assert result.success
            processed_cards.append(result.card)
        
        # Check that we have different card types
        card_types = {card.card_type for card in processed_cards}
        assert len(card_types) > 1  # Should have multiple types
        
        # Check context was updated
        current_context = context_manager.get_current_context()
        assert len(current_context) > 0
        
        # Run thinking agent analysis
        analysis_result = thinking_agent.run_analysis()
        assert analysis_result["insights_generated"] >= 0
    
    def test_database_persistence(self, temp_db_path):
        """Test that data persists across agent instances"""
        # Create first agent and process a note
        agent1 = IngestionAgent(database_url=f"sqlite:///{temp_db_path}")
        result1 = agent1.process_note("Test note for persistence")
        assert result1.success
        card_id = result1.card.id
        
        # Create new agent instance and verify data persists
        agent2 = IngestionAgent(database_url=f"sqlite:///{temp_db_path}")
        
        # Check database directly
        db_manager = DatabaseManager(database_url=f"sqlite:///{temp_db_path}")
        session = db_manager.get_session()
        
        try:
            from src.storage.database import Card
            persisted_card = session.query(Card).get(card_id)
            assert persisted_card is not None
            assert persisted_card.content == "Test note for persistence"
        finally:
            session.close()

if __name__ == "__main__":
    pytest.main([__file__])