"""
Main Ingestion & Organization Agent using LangChain framework
"""

from langchain.agents import Tool, AgentExecutor, create_react_agent
from langchain.prompts import PromptTemplate
from langchain.schema import BaseOutputParser
from langchain_openai import ChatOpenAI
from langchain_community.llms import HuggingFacePipeline

import os
import logging
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
import json

from ..models.schemas import (
    ProcessingResult, CardCreate, CardEntity, CardResponse, 
    EnvelopeCreate, EnvelopeResponse, CardType, Priority, Status
)
from ..nlp.processor import NLPPipeline, NLPConfig
from ..storage.database import DatabaseManager, Card, Envelope, Keyword, UserContext
from sqlalchemy.orm import Session
from sqlalchemy import func

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class IngestionAgent:
    """
    Main agent responsible for processing raw notes into structured cards
    """
    
    def __init__(self, database_url: str = None, openai_api_key: str = None):
        self.db_manager = DatabaseManager(database_url or "sqlite:///./data/assistant.db")
        self.nlp_pipeline = NLPPipeline()
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        
        # Initialize LangChain components
        self._setup_llm()
        self._setup_tools()
        self._setup_agent()
    
    def _setup_llm(self):
        """Setup the language model for the agent"""
        if self.openai_api_key:
            self.llm = ChatOpenAI(
                api_key=self.openai_api_key,
                model="gpt-3.5-turbo",
                temperature=0.1
            )
            logger.info("Using OpenAI GPT-3.5-turbo for enhanced processing")
        else:
            # Fallback to local processing without LLM
            self.llm = None
            logger.info("No OpenAI API key provided, using local NLP processing only")
    
    def _setup_tools(self):
        """Setup tools for the LangChain agent"""
        self.tools = [
            Tool(
                name="classify_note",
                description="Classify a note into Task, Reminder, or Idea based on content",
                func=self._classify_note_tool
            ),
            Tool(
                name="extract_entities",
                description="Extract entities like people, dates, locations from text",
                func=self._extract_entities_tool
            ),
            Tool(
                name="find_envelope",
                description="Find the best matching envelope for a note or suggest creating a new one",
                func=self._find_envelope_tool
            ),
            Tool(
                name="create_card",
                description="Create a new card with extracted information",
                func=self._create_card_tool
            ),
            Tool(
                name="update_context",
                description="Update user context based on the processed note",
                func=self._update_context_tool
            )
        ]
    
    def _setup_agent(self):
        """Setup the LangChain agent"""
        if not self.llm:
            # Skip agent setup if no LLM is available
            self.agent_executor = None
            return
        
        template = """
        You are an intelligent personal assistant that processes unstructured notes into organized information.
        
        Your task is to:
        1. Analyze the input note and classify it as Task, Reminder, or Idea
        2. Extract key entities like people, dates, locations, and keywords
        3. Find the most appropriate envelope (category) for this note
        4. Create a structured card with all the information
        5. Update the user's context if needed
        
        Use the following tools to accomplish this:
        {tools}
        
        Use the following format:
        Question: the input note to process
        Thought: think about what you need to do
        Action: the action to take, should be one of [{tool_names}]
        Action Input: the input to the action
        Observation: the result of the action
        ... (this Thought/Action/Action Input/Observation can repeat N times)
        Thought: I now know the final answer
        Final Answer: a JSON object with the processing results
        
        Question: {input}
        
        {agent_scratchpad}
        """
        
        prompt = PromptTemplate.from_template(template)
        
        try:
            self.agent_executor = create_react_agent(
                llm=self.llm,
                tools=self.tools,
                prompt=prompt
            )
        except Exception as e:
            logger.error(f"Failed to create agent: {e}")
            self.agent_executor = None
    
    def process_note(self, note_text: str) -> ProcessingResult:
        """
        Main method to process a raw note into a structured card
        """
        start_time = datetime.now()
        
        try:
            logger.info(f"Processing note: {note_text[:50]}...")
            
            if self.agent_executor and self.llm:
                # Use LangChain agent for enhanced processing
                result = self._process_with_agent(note_text)
            else:
                # Use local NLP processing
                result = self._process_with_nlp(note_text)
            
            processing_time = int((datetime.now() - start_time).total_seconds() * 1000)
            result.processing_time_ms = processing_time
            
            logger.info(f"Successfully processed note in {processing_time}ms")
            return result
            
        except Exception as e:
            processing_time = int((datetime.now() - start_time).total_seconds() * 1000)
            logger.error(f"Error processing note: {e}", exc_info=True)
            
            return ProcessingResult(
                success=False,
                error_message=str(e),
                processing_time_ms=processing_time
            )
    
    def _process_with_agent(self, note_text: str) -> ProcessingResult:
        """Process note using LangChain agent"""
        try:
            # Execute the agent
            result = self.agent_executor.invoke({"input": note_text})
            
            # Parse the agent's response
            final_answer = result.get("output", "{}")
            if isinstance(final_answer, str):
                try:
                    parsed_result = json.loads(final_answer)
                except json.JSONDecodeError:
                    # Fallback to local processing if agent output is malformed
                    return self._process_with_nlp(note_text)
            else:
                parsed_result = final_answer
            
            # Convert to ProcessingResult
            return self._convert_agent_result(parsed_result)
            
        except Exception as e:
            logger.warning(f"Agent processing failed, falling back to local NLP: {e}")
            return self._process_with_nlp(note_text)
    
    def _process_with_nlp(self, note_text: str) -> ProcessingResult:
        """Process note using local NLP pipeline"""
        
        # Get existing envelopes for matching
        session = self.db_manager.get_session()
        try:
            existing_envelopes = self._get_existing_envelopes(session)
            
            # Process with NLP pipeline
            nlp_result = self.nlp_pipeline.process(note_text, existing_envelopes)
            
            if not nlp_result["success"]:
                return ProcessingResult(
                    success=False,
                    error_message=nlp_result.get("error", "NLP processing failed")
                )
            
            # Extract results
            entities = nlp_result["entities"]
            classification = nlp_result["classification"]
            envelope_match = nlp_result["envelope_match"]
            
            # Create or get envelope
            envelope = self._handle_envelope(session, envelope_match, entities)
            
            # Create card
            card = self._create_card_from_nlp(session, note_text, classification, entities, envelope)
            
            # Update user context
            self._update_user_context(session, entities, envelope)
            
            session.commit()
            
            # Convert to response format
            card_response = self._convert_card_to_response(card, envelope)
            envelope_response = self._convert_envelope_to_response(envelope) if envelope else None
            
            return ProcessingResult(
                success=True,
                card=card_response,
                envelope=envelope_response,
                confidence_scores=classification.confidence_scores,
                extracted_entities=entities.dict()
            )
            
        finally:
            session.close()
    
    def _get_existing_envelopes(self, session: Session) -> List[Dict[str, Any]]:
        """Get existing envelopes for matching"""
        envelopes = session.query(Envelope).filter(Envelope.is_active == True).all()
        
        result = []
        for envelope in envelopes:
            keywords = [kw.word for kw in envelope.keywords]
            result.append({
                "id": envelope.id,
                "name": envelope.name,
                "description": envelope.description,
                "envelope_type": envelope.envelope_type,
                "keywords": keywords
            })
        
        return result
    
    def _handle_envelope(self, session: Session, envelope_match, entities) -> Optional[Envelope]:
        """Handle envelope creation or selection"""
        
        if envelope_match.should_create_new:
            # Create new envelope
            envelope = Envelope(
                name=envelope_match.suggested_name or "General",
                envelope_type=envelope_match.suggested_type.value if envelope_match.suggested_type else "general",
                description=f"Auto-created for: {envelope_match.suggested_name}"
            )
            session.add(envelope)
            session.flush()  # Get the ID
            
            # Add keywords
            self._add_keywords_to_envelope(session, envelope, entities.keywords)
            
            logger.info(f"Created new envelope: {envelope.name}")
            return envelope
            
        elif envelope_match.matched_envelope:
            # Use existing envelope
            envelope_id = envelope_match.matched_envelope["id"]
            envelope = session.query(Envelope).get(envelope_id)
            
            # Update envelope keywords
            if envelope:
                self._add_keywords_to_envelope(session, envelope, entities.keywords)
            
            return envelope
        
        return None
    
    def _add_keywords_to_envelope(self, session: Session, envelope: Envelope, keywords: List[str]):
        """Add keywords to envelope"""
        for keyword_text in keywords:
            # Get or create keyword
            keyword = session.query(Keyword).filter(Keyword.word == keyword_text.lower()).first()
            if not keyword:
                keyword = Keyword(word=keyword_text.lower())
                session.add(keyword)
                session.flush()
            
            # Add to envelope if not already present
            if keyword not in envelope.keywords:
                envelope.keywords.append(keyword)
                keyword.frequency += 1
    
    def _create_card_from_nlp(
        self, 
        session: Session, 
        note_text: str, 
        classification, 
        entities, 
        envelope: Optional[Envelope]
    ) -> Card:
        """Create a card from NLP results"""
        
        # Determine priority based on keywords and urgency indicators
        priority = self._determine_priority(note_text, entities)
        
        # Extract the first date as due date
        due_date = entities.dates[0] if entities.dates else None
        
        # Extract assignee (first person mentioned)
        assignee = entities.people[0] if entities.people else None
        
        # Extract location
        location = entities.locations[0] if entities.locations else None
        
        # Create card
        card = Card(
            content=note_text,
            description=self._create_description(note_text, entities),
            card_type=classification.predicted_type.value,
            priority=priority.value,
            status=Status.PENDING.value,
            assignee=assignee,
            due_date=due_date,
            location=location,
            envelope_id=envelope.id if envelope else None,
            confidence_score=max(classification.confidence_scores.values())
        )
        
        # Set additional entities
        additional_entities = {
            "organizations": entities.organizations,
            "keywords": entities.keywords,
            "all_entities": entities.entities
        }
        card.set_additional_entities(additional_entities)
        
        session.add(card)
        session.flush()  # Get the ID
        
        # Add keywords to card
        for keyword_text in entities.keywords:
            keyword = session.query(Keyword).filter(Keyword.word == keyword_text.lower()).first()
            if not keyword:
                keyword = Keyword(word=keyword_text.lower())
                session.add(keyword)
                session.flush()
            
            if keyword not in card.keywords:
                card.keywords.append(keyword)
                keyword.frequency += 1
        
        # Update envelope card count
        if envelope:
            envelope.card_count = session.query(func.count(Card.id)).filter(Card.envelope_id == envelope.id).scalar()
        
        return card
    
    def _determine_priority(self, text: str, entities) -> Priority:
        """Determine priority based on text analysis"""
        text_lower = text.lower()
        
        # Urgent indicators
        if any(word in text_lower for word in ["urgent", "asap", "immediately", "emergency"]):
            return Priority.URGENT
        
        # High priority indicators
        if any(word in text_lower for word in ["important", "critical", "deadline", "due"]):
            return Priority.HIGH
        
        # Low priority indicators
        if any(word in text_lower for word in ["maybe", "sometime", "eventually", "when possible"]):
            return Priority.LOW
        
        return Priority.MEDIUM
    
    def _create_description(self, text: str, entities) -> str:
        """Create a clean description from the raw text"""
        # Remove redundant phrases and clean up
        description = text.strip()
        
        # Remove common prefixes
        prefixes_to_remove = ["remember to", "remind me to", "don't forget to", "note:", "idea:"]
        for prefix in prefixes_to_remove:
            if description.lower().startswith(prefix):
                description = description[len(prefix):].strip()
        
        # Capitalize first letter
        if description:
            description = description[0].upper() + description[1:]
        
        return description
    
    def _update_user_context(self, session: Session, entities, envelope: Optional[Envelope]):
        """Update user context based on processed note"""
        
        # Update person contexts
        for person in entities.people:
            self._update_or_create_context(session, "person", person, envelope)
        
        # Update organization contexts
        for org in entities.organizations:
            self._update_or_create_context(session, "company", org, envelope)
        
        # Update theme contexts based on keywords
        for keyword in entities.keywords:
            if len(keyword) > 3:  # Only significant keywords
                self._update_or_create_context(session, "theme", keyword, envelope)
    
    def _update_or_create_context(
        self, 
        session: Session, 
        context_type: str, 
        name: str, 
        envelope: Optional[Envelope]
    ):
        """Update or create a user context entry"""
        
        context = session.query(UserContext).filter(
            UserContext.context_type == context_type,
            UserContext.name == name.lower()
        ).first()
        
        if context:
            # Update existing context
            context.last_referenced = datetime.utcnow()
            context.relevance_score = min(context.relevance_score + 0.1, 1.0)
        else:
            # Create new context
            context = UserContext(
                context_type=context_type,
                name=name.lower(),
                description=f"Auto-extracted {context_type}: {name}",
                relevance_score=0.5,
                related_envelope_id=envelope.id if envelope else None
            )
            session.add(context)
    
    def _convert_card_to_response(self, card: Card, envelope: Optional[Envelope]) -> CardResponse:
        """Convert database card to response model"""
        return CardResponse(
            id=card.id,
            content=card.content,
            description=card.description,
            card_type=CardType(card.card_type),
            priority=Priority(card.priority),
            status=Status(card.status),
            assignee=card.assignee,
            due_date=card.due_date,
            location=card.location,
            envelope_id=card.envelope_id,
            envelope_name=envelope.name if envelope else None,
            keywords=[kw.word for kw in card.keywords],
            created_at=card.created_at,
            updated_at=card.updated_at,
            confidence_score=card.confidence_score,
            additional_entities=card.get_additional_entities()
        )
    
    def _convert_envelope_to_response(self, envelope: Envelope) -> EnvelopeResponse:
        """Convert database envelope to response model"""
        return EnvelopeResponse(
            id=envelope.id,
            name=envelope.name,
            description=envelope.description,
            envelope_type=envelope.envelope_type,
            card_count=envelope.card_count,
            keywords=[kw.word for kw in envelope.keywords],
            created_at=envelope.created_at,
            updated_at=envelope.updated_at,
            is_active=envelope.is_active
        )
    
    # Tool methods for LangChain agent
    def _classify_note_tool(self, text: str) -> str:
        """Tool for classifying notes"""
        entities = self.nlp_pipeline.entity_extractor.extract_entities(text)
        classification = self.nlp_pipeline.card_classifier.classify(text, entities)
        return json.dumps({
            "predicted_type": classification.predicted_type.value,
            "confidence_scores": {k.value: v for k, v in classification.confidence_scores.items()},
            "reasoning": classification.reasoning
        })
    
    def _extract_entities_tool(self, text: str) -> str:
        """Tool for extracting entities"""
        entities = self.nlp_pipeline.entity_extractor.extract_entities(text)
        return json.dumps(entities.dict())
    
    def _find_envelope_tool(self, text: str) -> str:
        """Tool for finding envelopes"""
        session = self.db_manager.get_session()
        try:
            existing_envelopes = self._get_existing_envelopes(session)
            entities = self.nlp_pipeline.entity_extractor.extract_entities(text)
            envelope_match = self.nlp_pipeline.envelope_matcher.find_best_envelope(
                text, entities, existing_envelopes
            )
            return json.dumps(envelope_match.dict())
        finally:
            session.close()
    
    def _create_card_tool(self, data: str) -> str:
        """Tool for creating cards"""
        try:
            card_data = json.loads(data)
            # This would implement card creation logic
            return json.dumps({"success": True, "card_id": "placeholder"})
        except Exception as e:
            return json.dumps({"success": False, "error": str(e)})
    
    def _update_context_tool(self, data: str) -> str:
        """Tool for updating context"""
        try:
            context_data = json.loads(data)
            # This would implement context update logic
            return json.dumps({"success": True, "updated_contexts": []})
        except Exception as e:
            return json.dumps({"success": False, "error": str(e)})