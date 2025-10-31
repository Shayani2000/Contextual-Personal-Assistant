"""
LLM integration module using Groq's Llama model
"""

import os
import re
import json
from typing import List, Dict, Any, Optional
import logging
from langchain_groq import ChatGroq
from dataclasses import dataclass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class LLMConfig:
    """Configuration for LLM"""
    api_key: Optional[str] = None
    model: str = "llama-3.3-70b-versatile"  # Default Groq model
    temperature: float = 0.1
    max_tokens: int = 5000  # Token limit for Groq
    provider: str = "groq"
    
    def __init__(self, **kwargs):
        # Load model from environment if available
        model_override = os.getenv("LLM_MODEL")
        if model_override:
            self.model = model_override
        # Override any attributes with provided kwargs
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)

from langchain.llms.base import LLM
from langchain.callbacks.manager import CallbackManagerForLLMRun
from typing import Optional, List, Any

class LLMManager:
    """Manages LLM interactions using OpenRouter's Deepseek Chat model"""
    
    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig()
        self.config.api_key = self.config.api_key or os.getenv("GROQ_API_KEY")
        self._setup_client()
        
    def _setup_client(self):
        """Initialize Groq Chat client"""
        if not self.config.api_key:
            raise ValueError("API key is required for LLM functionality")
            
        try:
            self.client = ChatGroq(
                model=self.config.model,
                api_key=self.config.api_key,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens
            )
            # Test the connection with a more comprehensive query
            test_prompt = """Convert this note to structured data: "Test task: review design"
            Output ONLY valid JSON with this structure:
            {
                "card": {
                    "type": "Task",
                    "description": "Review design",
                    "date": "none",
                    "assignee": "none",
                    "context_keywords": ["design", "review", "test"]
                },
                "suggested_envelope": "Design Reviews",
                "new_context": {
                    "projects": [],
                    "people": [],
                    "companies": [],
                    "themes": ["design"]
                }
            }"""
            
            response = self.generate_response(test_prompt, temperature=0.1)
            if not response:
                raise ConnectionError("Failed to get response from LLM")
            
            # Verify JSON parsing
            try:
                test_result = json.loads(response.strip().replace('```json', '').replace('```', ''))
                if not all(k in test_result for k in ['card', 'suggested_envelope', 'new_context']):
                    raise ValueError("Test response missing required fields")
            except Exception as e:
                raise ConnectionError(f"LLM response validation failed: {str(e)}")
                
            logger.info(f"LLM initialized successfully with model: {self.config.model}")
            
        except Exception as e:
            raise RuntimeError(f"Failed to initialize LLM: {str(e)}")
            
    @property
    def _llm_type(self) -> str:
        """Return identifier of llm."""
        return "groq_llama"

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        """Execute the LLM call."""
        if not self.client:
            raise ValueError("LLM is not initialized - API key required")
            
        try:
            response = self.client.invoke(prompt)
            return response
        except Exception as e:
            logger.error(f"LLM call failed: {str(e)}")
            raise
    
    def generate_response(self, 
                         prompt: str,
                         system_prompt: Optional[str] = None,
                         temperature: Optional[float] = None) -> Optional[str]:
        """
        Generate a response using the LLM
        
        Args:
            prompt: The user prompt
            system_prompt: Optional system prompt for context
            temperature: Optional temperature override
        
        Returns:
            Generated response text or None if LLM is not available
        """
        if not self.client:
            return None
            
        try:
            # Combine system prompt and user prompt if both are provided
            full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
            
            # Update temperature if provided
            if temperature is not None:
                self.client.temperature = temperature
                
            response = self.client.invoke(full_prompt)
            return response
            
        except Exception as e:
            logger.error(f"LLM generation failed: {str(e)}")
            return None
    
    def process_note(self, text: str, current_envelopes: List[Dict] = None, user_context: Dict = None) -> Dict[str, Any]:
        """
        Process a note into a structured card with comprehensive context
        
        Args:
            text: The note to process
            current_envelopes: List of current envelopes
            user_context: Current user context
            
        Returns:
            Dictionary containing card details, envelope suggestion, and context updates
        """
        system_prompt = """You are a JSON data processor that converts notes to structured data. Return ONLY a single-line JSON object.

RULES FOR ENVELOPE NAMES AND TYPES:
Categorize envelopes into these exact types:
- "project": Project-related items, meetings, proposals
- "company": Business, client, or organization matters
- "person": Personal tasks or individual-related items
- "theme": Topics, ideas, or thematic content
- "general": Default for uncategorized items

NAMING CONVENTION:
- Projects: "Project: [Name]" (e.g., "Project: Website Redesign")
- Company: "Client: [Name]" or "Business: [Area]"
- Personal: "Personal: [Category]"
- Theme: "Topic: [Theme]"

Note to process: "{note}"
Current Envelopes: {envelopes}
User Context: {context}

DATE HANDLING RULES:
- For deadlines (before/by/until dates), set the time to 23:59:59
- Always return dates in YYYY-MM-DD format
- Convert ALL relative dates to absolute dates using current date as base:
  * "in X days/weeks/months" -> calculate from current date
  * "next Monday", "tomorrow" -> calculate from current date
  * "after X days" -> calculate from current date
  * For relative expressions, set time to 23:59:59
- For "before/by/until" dates, use the specified date as the deadline
- Current date is: {current_date}
- Examples:
  * "in 2 days" on 2025-10-30 -> "2025-11-01 23:59:59"
  * "next week" on 2025-10-30 -> "2025-11-06 23:59:59"
  * "in a month" on 2025-10-30 -> "2025-11-30 23:59:59"

Return EXACTLY this structure on a SINGLE LINE (no line breaks, no spaces after colons):
{{"card":{{"type":"task|reminder|idea","description":"text","date":"YYYY-MM-DD 23:59:59|none","assignee":"name|none","context_keywords":["3-5","keywords"]}},"suggested_envelope":{{"name":"Category: Name","type":"project|company|person|theme|general"}},"new_context":{{"projects":[],"people":[],"companies":[],"themes":[]}}}}"""
        
        from datetime import datetime
        
        # Format the prompt with current context and date
        prompt = system_prompt.format(
            envelopes=json.dumps(current_envelopes or [], indent=2),
            context=json.dumps(user_context or {}, indent=2),
            note=text,
            current_date=datetime.now().strftime('%Y-%m-%d')
        )
        
        response = self.generate_response(prompt, temperature=0.1)
        if not response:
            raise RuntimeError("Failed to get LLM response")
            
        try:
            # Aggressively clean the response
            response = response.strip()
            
            # Remove any markdown formatting
            if '```' in response:
                response = response.split('```')[1] if response.count('```') >= 2 else response.replace('```', '')
            
            # Remove any JSON code block identifier
            if response.startswith('json'):
                response = response[4:].lstrip()
                
            # Clean all whitespace and formatting
            response = re.sub(r'\s+', ' ', response)  # Replace all whitespace sequences with single space
            response = response.replace(' "', '"').replace('{ ', '{').replace(' }', '}')  # Remove spaces around brackets
            response = response.strip('` \t\n\r')  # Remove any remaining backticks and whitespace
            
            logger.debug(f"Cleaned response: {response}")
            
            # Attempt to parse JSON with error handling
            try:
                result = json.loads(response)
            except json.JSONDecodeError as e:
                # Try one more time with an even more aggressive cleaning
                try:
                    # Remove all whitespace between JSON elements
                    response = re.sub(r'"\s*:\s*"', '":"', response)
                    response = re.sub(r'"\s*,\s*"', '","', response)
                    response = re.sub(r'"\s*}', '"}', response)
                    response = re.sub(r'{\s*"', '{"', response)
                    result = json.loads(response)
                except json.JSONDecodeError as e2:
                    logger.error(f"JSON parsing failed after cleaning: {str(e2)}")
                    logger.error(f"Response was: {response}")
                    raise ValueError("Failed to parse LLM response as JSON")
            
            # Process dates in the response
            if result.get("card", {}).get("date") and result["card"]["date"] != "none":
                try:
                    # Parse the date from the response
                    from datetime import datetime
                    date_str = result["card"]["date"]
                    
                    # Check if time is included
                    if ' ' in date_str:
                        parsed_date = datetime.strptime(date_str, '%Y-%m-%d %H:%M:%S')
                    else:
                        # Add end of day time for deadline-style dates
                        parsed_date = datetime.strptime(date_str, '%Y-%m-%d').replace(hour=23, minute=59, second=59)
                    
                    # Store the datetime object directly
                    result["card"]["date"] = parsed_date
                except ValueError as e:
                    logger.error(f"Invalid date format in LLM response: {str(e)}")
                    result["card"]["date"] = "none"
            
            # Validate the response structure
            required_fields = {
                "card": ["type", "description", "date", "assignee", "context_keywords"],
                "suggested_envelope": None,
                "new_context": ["projects", "people", "companies", "themes"]
            }
            
            for field, subfields in required_fields.items():
                if field not in result:
                    raise ValueError(f"Missing required field: {field}")
                if subfields and field in result:
                    for subfield in subfields:
                        if subfield not in result[field]:
                            raise ValueError(f"Missing required subfield: {field}.{subfield}")
            
            return result
            
        except Exception as e:
            logger.error(f"Failed to process note: {str(e)}")
            raise RuntimeError(f"Failed to process note: {str(e)}")
            
    def classify_card_type(self, text: str) -> Dict[str, float]:
        """
        Classify text into card types with confidence scores
        
        Args:
            text: Text to classify
        
        Returns:
            Dictionary of card type to confidence score
        """
        try:
            # Use the comprehensive processor
            result = self.process_note(text)
            card_type = result["card"]["type"].upper()
            
            # Convert to confidence scores
            scores = {
                "TASK": 0.1,
                "REMINDER": 0.1,
                "IDEA": 0.1
            }
            scores[card_type] = 0.9
            return scores
            
        except:
            logger.error("Failed to classify note")
            return {"TASK": 0.33, "REMINDER": 0.33, "IDEA": 0.34}

    def extract_entities(self, text: str) -> Dict[str, Any]:
        """
        Extract entities from text using LLM
        
        Args:
            text: Text to extract entities from
        
        Returns:
            Dictionary of extracted entities
        """
        try:
            # Use the comprehensive processor
            result = self.process_note(text)
            return {
                "description": result["card"]["description"],
                "date": result["card"]["date"] if result["card"]["date"] != "none" else None,
                "assignee": result["card"]["assignee"] if result["card"]["assignee"] != "none" else None,
                "context_keywords": result["card"]["context_keywords"]
            }
        except:
            logger.error("Failed to extract entities")
            return {
                "description": text,
                "date": None,
                "assignee": None,
                "context_keywords": []
            }