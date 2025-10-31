"""
Thinking Agent for proactive analysis and intelligent suggestions using LLM
"""

import os
import re
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
from sqlalchemy import desc, or_, exists
import logging
from dataclasses import dataclass
import json

from ..storage.database import (
    DatabaseManager, Card, Envelope, UserContext, 
    ThinkingInsight, Keyword
)
from ..models.schemas import (
    ThinkingInsightCreate, ThinkingInsightResponse, 
    InsightType, CardType, Status
)
from ..utils.llm_manager import LLMManager, LLMConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class AnalysisConfig:
    """Configuration for thinking agent analysis"""
    lookback_days: int = 30
    min_pattern_frequency: int = 2
    conflict_detection_days: int = 14
    recommendation_confidence_threshold: float = 0.7
    max_insights_per_run: int = 20

class ThinkingAgent:
    """
    Proactive agent that analyzes Cards and Envelopes to generate insights and suggestions
    """
    
    def __init__(self, database_url: str = None, config: AnalysisConfig = None, api_key: str = None):
        self.db_manager = DatabaseManager(database_url or "sqlite:///./data/assistant.db")
        self.config = config or AnalysisConfig()
        
        # Get API key from environment if not provided
        if not api_key:
            api_key = os.getenv("OPENROUTER_API_KEY")
            if not api_key:
                raise ValueError("API key is required for LLM functionality")
        
        # Initialize LLM with API key
        llm_config = LLMConfig(api_key=api_key)
        self.llm = LLMManager(llm_config)
    
    def run_analysis(self) -> Dict[str, Any]:
        """
        Run complete analysis and generate insights with improved error handling
        """
        logger.info("Starting thinking agent analysis...")
        start_time = datetime.now()
        
        session = self.db_manager.get_session()
        try:
            # Initialize default results
            analysis_results = {
                "timestamp": start_time.isoformat(),
                "status": "success",
                "insights_generated": 0,
                "analysis_duration_ms": 0,
                "error": None,
                "categories": {
                    "next_step": 0,
                    "recommendation": 0,
                    "conflict": 0,
                    "optimization": 0
                }
            }
            
            # Clear old insights that have expired
            try:
                self._cleanup_expired_insights(session)
            except Exception as e:
                logger.error(f"Error cleaning up expired insights: {e}")
            
            # Generate insights with error handling
            insights_by_type = {
                "next_step": [],
                "recommendation": [],
                "conflict": [],
                "optimization": []
            }
            
            try:
                insights_by_type["next_steps"] = self._generate_next_step_insights(session)
            except Exception as e:
                logger.error(f"Error generating next step insights: {e}")
                analysis_results["error"] = f"Next step analysis failed: {str(e)}"
            
            try:
                insights_by_type["recommendations"] = self._generate_recommendation_insights(session)
            except Exception as e:
                logger.error(f"Error generating recommendations: {e}")
                analysis_results["error"] = f"Recommendation analysis failed: {str(e)}"
            
            try:
                insights_by_type["conflicts"] = self._generate_conflict_insights(session)
            except Exception as e:
                logger.error(f"Error generating conflict insights: {e}")
                analysis_results["error"] = f"Conflict analysis failed: {str(e)}"
            
            try:
                insights_by_type["optimizations"] = self._generate_optimization_insights(session)
            except Exception as e:
                logger.error(f"Error generating optimization insights: {e}")
                analysis_results["error"] = f"Optimization analysis failed: {str(e)}"
            
            # Combine all insights
            all_insights = []
            for insight_type, insights in insights_by_type.items():
                if insights:
                    all_insights.extend(insights)
                    analysis_results["categories"][insight_type] = len(insights)
            
            # Limit total insights and prioritize by confidence
            all_insights.sort(key=lambda x: x.confidence_score, reverse=True)
            limited_insights = all_insights[:self.config.max_insights_per_run]
            
            # Save insights to database
            for insight_create in limited_insights:
                insight = ThinkingInsight(
                    insight_type=insight_create.insight_type.value,
                    title=insight_create.title,
                    description=insight_create.description,
                    confidence_score=insight_create.confidence_score,
                    is_actionable=insight_create.is_actionable,
                    suggested_action=insight_create.suggested_action,
                    expires_at=insight_create.expires_at
                )
                
                insight.set_related_card_ids(insight_create.related_card_ids)
                insight.set_related_envelope_ids(insight_create.related_envelope_ids)
                
                session.add(insight)
                
                # Update category counts
                analysis_results["categories"][insight_create.insight_type.value] += 1
            
            session.commit()
            
            analysis_results["insights_generated"] = len(limited_insights)
            analysis_results["analysis_duration_ms"] = int(
                (datetime.now() - start_time).total_seconds() * 1000
            )
            
            if not limited_insights:
                if not analysis_results.get("error"):
                    analysis_results["error"] = "No insights generated"
                analysis_results["status"] = "warning"
            elif analysis_results.get("error"):
                analysis_results["status"] = "partial_success"
            
            logger.info(
                f"Generated {len(limited_insights)} insights in {analysis_results['analysis_duration_ms']}ms "
                f"(Status: {analysis_results['status']})"
            )
            return analysis_results
            
        except Exception as e:
            session.rollback()
            error_msg = f"Error in thinking agent analysis: {str(e)}"
            logger.error(error_msg)
            return {
                "timestamp": start_time.isoformat(),
                "status": "error",
                "insights_generated": 0,
                "analysis_duration_ms": int(
                    (datetime.now() - start_time).total_seconds() * 1000
                ),
                "error": error_msg,
                "categories": {
                    "next_steps": 0,
                    "recommendations": 0,
                    "conflicts": 0,
                    "optimizations": 0
                }
            }
        finally:
            session.close()
    
    def get_active_insights(self, limit: int = 10) -> Dict[str, Any]:
        """
        Get currently active insights with status information
        """
        session = self.db_manager.get_session()
        try:
            insights = session.query(ThinkingInsight).filter(
                ThinkingInsight.is_dismissed == False,
                ThinkingInsight.is_acted_upon == False,
                or_(
                    ThinkingInsight.expires_at.is_(None),
                    ThinkingInsight.expires_at > datetime.utcnow()
                )
            ).order_by(
                desc(ThinkingInsight.confidence_score),
                desc(ThinkingInsight.created_at)
            ).limit(limit).all()
            
            # Convert insights to response format
            insight_responses = []
            for insight in insights:
                try:
                    response = ThinkingInsightResponse(
                        id=insight.id,
                        insight_type=InsightType(insight.insight_type),
                        title=insight.title,
                        description=insight.description,
                        confidence_score=insight.confidence_score,
                        related_card_ids=insight.get_related_card_ids(),
                        related_envelope_ids=insight.get_related_envelope_ids(),
                        is_actionable=insight.is_actionable,
                        suggested_action=insight.suggested_action,
                        is_dismissed=insight.is_dismissed,
                        is_acted_upon=insight.is_acted_upon,
                        created_at=insight.created_at,
                        expires_at=insight.expires_at
                    ).dict()
                    insight_responses.append(response)
                except Exception as e:
                    logger.error(f"Error converting insight to response: {e}")
                    continue
            
            # Get counts for different insight states
            total_count = session.query(ThinkingInsight).count()
            active_count = len(insight_responses)
            
            dismissed_count = session.query(ThinkingInsight).filter(
                ThinkingInsight.is_dismissed == True
            ).count()
            
            acted_upon_count = session.query(ThinkingInsight).filter(
                ThinkingInsight.is_acted_upon == True
            ).count()
            
            # Prepare response with status information
            return {
                "status": "success",
                "insights": insight_responses,
                "metadata": {
                    "total_insights": total_count,
                    "active_insights": active_count,
                    "dismissed_insights": dismissed_count,
                    "acted_upon_insights": acted_upon_count,
                    "retrieval_time": datetime.utcnow().isoformat()
                }
            }
            
        except Exception as e:
            logger.error(f"Error retrieving active insights: {e}")
            return {
                "status": "error",
                "error": str(e),
                "insights": [],
                "metadata": {
                    "total_insights": 0,
                    "active_insights": 0,
                    "dismissed_insights": 0,
                    "acted_upon_insights": 0,
                    "retrieval_time": datetime.utcnow().isoformat()
                }
            }
        finally:
            session.close()
    
    def dismiss_insight(self, insight_id: int) -> bool:
        """
        Mark an insight as dismissed
        """
        session = self.db_manager.get_session()
        try:
            insight = session.query(ThinkingInsight).get(insight_id)
            if insight:
                insight.is_dismissed = True
                session.commit()
                return True
            return False
        finally:
            session.close()
    
    def mark_insight_acted_upon(self, insight_id: int) -> bool:
        """
        Mark an insight as acted upon
        """
        session = self.db_manager.get_session()
        try:
            insight = session.query(ThinkingInsight).get(insight_id)
            if insight:
                insight.is_acted_upon = True
                session.commit()
                return True
            return False
        finally:
            session.close()
    
    def _cleanup_expired_insights(self, session: Session):
        """Clean up expired insights"""
        expired_count = session.query(ThinkingInsight).filter(
            ThinkingInsight.expires_at < datetime.utcnow()
        ).delete()
        
        if expired_count > 0:
            logger.info(f"Cleaned up {expired_count} expired insights")
    
    def _generate_next_step_insights(self, session: Session) -> List[ThinkingInsightCreate]:
        """
        Generate next step suggestions using LLM analysis
        """
        insights = []
        
        # Get all tasks with their status and relationships
        tasks = session.query(Card).filter(
            Card.card_type == CardType.TASK.value
        ).all()
        
        # Prepare context for LLM
        task_context = [{
            "id": task.id,
            "description": task.description,
            "status": task.status,
            "envelope_id": task.envelope_id,
            "assignee": task.assignee,
            "due_date": task.due_date.isoformat() if task.due_date else None,
            "created_at": task.created_at.isoformat(),
            "updated_at": task.updated_at.isoformat()
        } for task in tasks]
        
        # Ask LLM to analyze task relationships and suggest next steps
        prompt = f"""You are a task analysis AI. Analyze the given tasks and generate next step insights.

Here are the tasks to analyze:
{json.dumps(task_context, indent=2)}

INSTRUCTION:
1. Analyze task dependencies and priorities
2. Identify tasks needing immediate attention
3. Find related tasks that should be worked on together
4. Consider deadlines and assignees

RESPONSE FORMAT:
Return a valid JSON object with this EXACT structure:
{{
  "insights": [
    {{
      "title": "Brief title here",
      "description": "Detailed description here",
      "confidence": 0.8,
      "related_task_ids": [1, 2],
      "is_actionable": true,
      "suggested_action": "Action description here"
    }}
  ]
}}

REQUIREMENTS:
- 'confidence' must be a number between 0 and 1
- 'related_task_ids' must be an array of integers
- 'is_actionable' must be true or false
- Return ONLY the JSON object, no other text
- Must be valid JSON that can be parsed
- Do not use any line breaks in string values
"""
        
        try:
            llm_response = self.llm.generate_response(prompt)
            if not llm_response:
                raise ValueError("No response from LLM")
                
            # Clean and parse the response
            llm_response = llm_response.strip()
            if '```' in llm_response:
                llm_response = llm_response.split('```')[1] if llm_response.count('```') >= 2 else llm_response.replace('```', '')
            if llm_response.startswith('json'):
                llm_response = llm_response[4:].lstrip()
                
            analysis = json.loads(llm_response)
            
            for insight_data in analysis.get("insights", []):
                insight = ThinkingInsightCreate(
                    insight_type=InsightType.NEXT_STEP,
                    title=insight_data["title"],
                    description=insight_data["description"],
                    confidence_score=insight_data["confidence"],
                    related_card_ids=insight_data["related_task_ids"],
                    related_envelope_ids=[],  # Will be filled from related tasks
                    is_actionable=insight_data["is_actionable"],
                    suggested_action=insight_data["suggested_action"],
                    expires_at=datetime.utcnow() + timedelta(days=7)
                )
                insights.append(insight)
        
        except Exception as e:
            logger.error(f"Error generating next step insights with LLM: {e}")
        
        return insights[:5]  # Limit next step insights
    
    def _generate_recommendation_insights(self, session: Session) -> List[ThinkingInsightCreate]:
        """
        Generate recommendations using LLM analysis
        """
        insights = []
        
        # Get all cards and envelopes for analysis
        cards = session.query(Card).all()
        envelopes = session.query(Envelope).filter(Envelope.is_active == True).all()
        
        # Prepare context for LLM
        analysis_context = {
            "cards": [{
                "id": card.id,
                "type": card.card_type,
                "description": card.description,
                "status": card.status,
                "envelope_id": card.envelope_id,
                "assignee": card.assignee,
                "keywords": [kw.word for kw in card.keywords],
                "created_at": card.created_at.isoformat()
            } for card in cards],
            
            "envelopes": [{
                "id": env.id,
                "name": env.name,
                "card_count": env.card_count,
                "created_at": env.created_at.isoformat()
            } for env in envelopes]
        }
        
        # Ask LLM to analyze patterns and suggest recommendations
        prompt = f"""You are a workspace optimization AI. Below is the workspace data to analyze.

DATA TO ANALYZE:
{json.dumps(analysis_context, indent=2)}

TASK:
Analyze the data and generate recommendations by looking for:
1. Items that could be grouped together
2. Workload distribution patterns
3. Organization improvements
4. Emerging themes and topics
5. Resource allocation optimizations

CRITICAL RESPONSE RULES:
1. Respond with ONLY a valid JSON object - NO other text or explanation
2. JSON must have this EXACT structure:
{{
  "recommendations": [
    {{
      "title": "Brief title",
      "description": "Description text - NO line breaks",
      "confidence": 0.8,
      "related_card_ids": [1, 2],
      "related_envelope_ids": [1],
      "is_actionable": true,
      "suggested_action": "Action description - NO line breaks"
    }}
  ]
}}

FORMAT REQUIREMENTS:
1. ONLY respond with the JSON - no markdown, no extra text
2. NO trailing commas in JSON
3. ALL strings must use double quotes
4. confidence must be a number between 0.0 and 1.0 (not a string)
5. related_card_ids and related_envelope_ids must be arrays of integers
6. is_actionable must be true or false (not strings)
7. NO line breaks in text fields
8. NO special characters or escape sequences"""
        
        try:
            # Get LLM response and do initial validation
            llm_response = self.llm.generate_response(prompt)
            if not llm_response:
                raise ValueError("No response from LLM")

            # Log raw response for debugging
            logger.debug(f"Raw LLM response:\n{llm_response}")

            try:
                # Basic cleanup of common issues before JSON parsing
                cleaned = llm_response.strip()
                if cleaned.startswith('```') and cleaned.endswith('```'):
                    cleaned = cleaned[3:-3].strip()
                if cleaned.lower().startswith('json'):
                    cleaned = cleaned[4:].strip()
                
                # Verify we have a JSON object
                if not cleaned.startswith('{'):
                    logger.error(f"Response does not start with '{{': {cleaned[:100]}")
                    raise ValueError("Response is not a JSON object")

                # Try parsing the cleaned response
                try:
                    parsed_response = json.loads(cleaned)
                except json.JSONDecodeError as e:
                    logger.error(f"JSON parse error: {str(e)}")
                    logger.error(f"Problematic JSON: {cleaned}")
                    raise

                # Validate response structure
                if not isinstance(parsed_response, dict):
                    raise ValueError(f"Expected dict, got {type(parsed_response)}")

                recommendations = parsed_response.get("recommendations")
                if recommendations is None:
                    raise ValueError("No 'recommendations' key in response")
                if not isinstance(recommendations, list):
                    raise ValueError(f"'recommendations' must be a list, got {type(recommendations)}")

                # Process each recommendation
                for i, rec_data in enumerate(recommendations):
                    try:
                        # Must be a dictionary
                        if not isinstance(rec_data, dict):
                            logger.warning(f"Recommendation {i} is not a dictionary, skipping")
                            continue

                        # Required fields validation
                        required_fields = ["title", "description", "confidence", "related_card_ids"]
                        missing_fields = [f for f in required_fields if f not in rec_data]
                        if missing_fields:
                            logger.warning(f"Recommendation {i} missing fields: {missing_fields}")
                            continue

                        # Type validation and conversion
                        try:
                            confidence = float(rec_data["confidence"])
                            if not 0 <= confidence <= 1:
                                logger.warning(f"Recommendation {i}: Invalid confidence {confidence}, using 0.5")
                                confidence = 0.5
                        except (TypeError, ValueError) as e:
                            logger.warning(f"Recommendation {i}: Confidence error {str(e)}, using 0.5")
                            confidence = 0.5

                        # Validate and clean card IDs
                        card_ids = rec_data.get("related_card_ids", [])
                        if not isinstance(card_ids, list):
                            logger.warning(f"Recommendation {i}: Invalid card_ids type")
                            card_ids = []
                        else:
                            # Filter to ensure only integers
                            card_ids = [int(id) for id in card_ids if str(id).isdigit()]

                        # Validate and clean envelope IDs
                        envelope_ids = rec_data.get("related_envelope_ids", [])
                        if not isinstance(envelope_ids, list):
                            logger.warning(f"Recommendation {i}: Invalid envelope_ids type")
                            envelope_ids = []
                        else:
                            # Filter to ensure only integers
                            envelope_ids = [int(id) for id in envelope_ids if str(id).isdigit()]

                        # Validate strings and ensure no line breaks
                        title = str(rec_data["title"]).replace('\n', ' ').strip()
                        description = str(rec_data["description"]).replace('\n', ' ').strip()
                        suggested_action = str(rec_data.get("suggested_action", "")).replace('\n', ' ').strip()

                        # Create insight with cleaned and validated data
                        insight = ThinkingInsightCreate(
                            insight_type=InsightType.RECOMMENDATION,
                            title=title[:200],  # Enforce max length
                            description=description,
                            confidence_score=confidence,
                            related_card_ids=card_ids,
                            related_envelope_ids=envelope_ids,
                            is_actionable=bool(rec_data.get("is_actionable", True)),
                            suggested_action=suggested_action,
                            expires_at=datetime.utcnow() + timedelta(days=14)
                        )
                        insights.append(insight)
                        logger.debug(f"Successfully created recommendation {i}")

                    except Exception as e:
                        logger.warning(f"Error processing recommendation {i}: {str(e)}")
                        continue

            except Exception as e:
                logger.error(f"Error processing recommendations: {str(e)}")
                logger.error(f"Raw response: {llm_response[:500]}")  # Log first 500 chars
                if insights:  # Return any valid insights we managed to create
                    return insights
                raise  # Only raise if we couldn't create any insights
                
        except Exception as e:
            logger.error(f"Error generating recommendations with LLM: {e}")
        
        return insights[:5]  # Limit recommendation insights
    
    def _generate_conflict_insights(self, session: Session) -> List[ThinkingInsightCreate]:
        """
        Generate insights about conflicts and overlaps using LLM analysis
        """
        insights = []
        
        # Get all active tasks
        tasks = session.query(Card).filter(
            Card.card_type == CardType.TASK.value,
            Card.status.in_([Status.PENDING.value, Status.IN_PROGRESS.value])
        ).all()
        
        # Prepare task data for LLM analysis
        task_data = [{
            "id": task.id,
            "description": task.description,
            "assignee": task.assignee,
            "due_date": task.due_date.isoformat() if task.due_date else None,
            "envelope_id": task.envelope_id,
            "keywords": [kw.word for kw in task.keywords],
            "status": task.status
        } for task in tasks]
        
        # Ask LLM to analyze for conflicts and overlaps
        prompt = f"""You are a conflict detection AI. Analyze the tasks for potential conflicts and overlaps.

Here are the tasks to analyze:
{json.dumps(task_data, indent=2)}

INSTRUCTION:
Look for these types of conflicts:
1. Scheduling conflicts (same person, same timeframe)
2. Similar or duplicate tasks
3. Resource allocation conflicts
4. Priority conflicts
5. Timeline overlaps

RESPONSE FORMAT:
Return a valid JSON object with this EXACT structure:
{{
  "conflicts": [
    {{
      "title": "Brief title here",
      "description": "Detailed description here",
      "confidence": 0.8,
      "related_task_ids": [1, 2],
      "severity": "high",
      "suggested_action": "Action description here"
    }}
  ]
}}

REQUIREMENTS:
- 'confidence' must be a number between 0 and 1
- 'related_task_ids' must be an array of integers
- 'severity' must be one of: "high", "medium", "low"
- Return ONLY the JSON object, no other text
- Must be valid JSON that can be parsed
- Do not use any line breaks in string values
"""
        
        try:
            llm_response = self.llm.generate_response(prompt)
            if not llm_response:
                raise ValueError("No response from LLM")
            
            try:
                # Clean and parse the response using common handler
                parsed_response = self._clean_llm_response(llm_response)
                if not isinstance(parsed_response, dict):
                    raise ValueError("LLM response is not a dictionary")
                
                conflicts = parsed_response.get("conflicts", [])
                if not isinstance(conflicts, list):
                    raise ValueError("Conflicts is not a list")
                
                for conflict_data in conflicts:
                    # Validate required fields
                    required_fields = ["title", "description", "related_task_ids"]
                    missing_fields = [field for field in required_fields if field not in conflict_data]
                    if missing_fields:
                        logger.warning(f"Skipping conflict insight due to missing fields: {missing_fields}")
                        continue
                    
                    # Convert severity to confidence score with validation
                    severity = str(conflict_data.get("severity", "medium")).lower()
                    severity_scores = {"high": 0.9, "medium": 0.7, "low": 0.5}
                    confidence = severity_scores.get(severity, 0.7)
                    
                    # Validate data types
                    if not isinstance(conflict_data["related_task_ids"], list):
                        logger.warning(f"Invalid related_task_ids type: {type(conflict_data['related_task_ids'])}")
                        continue
                    
                    insight = ThinkingInsightCreate(
                        insight_type=InsightType.CONFLICT,
                        title=str(conflict_data["title"]),
                        description=str(conflict_data["description"]),
                        confidence_score=confidence,
                        related_card_ids=conflict_data["related_task_ids"],
                        related_envelope_ids=[],  # Will be filled from related tasks
                        is_actionable=True,
                        suggested_action=str(conflict_data.get("suggested_action", "")),
                        expires_at=datetime.utcnow() + timedelta(days=7)
                    )
                    insights.append(insight)
                    
            except (ValueError, TypeError, KeyError) as e:
                logger.error(f"Error processing conflict insight: {e}")
                logger.debug(f"Raw LLM response: {llm_response}")
                
        except Exception as e:
            logger.error(f"Error generating conflict insights with LLM: {e}")
        
        return insights[:3]  # Limit conflict insights
    
    def _generate_optimization_insights(self, session: Session) -> List[ThinkingInsightCreate]:
        """
        Generate optimization suggestions using LLM analysis
        """
        insights = []
        
        # Get all cards and envelopes
        cards = session.query(Card).all()
        envelopes = session.query(Envelope).filter(Envelope.is_active == True).all()
        
        # Prepare context for LLM
        analysis_context = {
            "cards": [{
                "id": card.id,
                "type": card.card_type,
                "description": card.description,
                "status": card.status,
                "envelope_id": card.envelope_id,
                "assignee": card.assignee,
                "created_at": card.created_at.isoformat()
            } for card in cards],
            
            "envelopes": [{
                "id": env.id,
                "name": env.name,
                "card_count": env.card_count,
                "created_at": env.created_at.isoformat()
            } for env in envelopes]
        }
        
        # Ask LLM to analyze for optimization opportunities
        prompt = f"""You are an optimization analysis AI. Your task is to analyze the workspace data and identify optimization opportunities.

Here is the data to analyze:
{json.dumps(analysis_context, indent=2)}

INSTRUCTION:
Look for these optimization opportunities:
1. Aging tasks that need attention
2. Inactive or underutilized envelopes
3. Workflow bottlenecks
4. Resource allocation improvements
5. Organizational structure optimizations

RESPONSE FORMAT:
Return a valid JSON object with this EXACT structure:
{{
  "optimizations": [
    {{
      "title": "Brief title here",
      "description": "Detailed description here",
      "confidence": 0.8,
      "related_card_ids": [1, 2],
      "related_envelope_ids": [1],
      "is_actionable": true,
      "suggested_action": "Action description here"
    }}
  ]
}}

REQUIREMENTS:
- 'confidence' must be a number between 0 and 1
- 'related_card_ids' and 'related_envelope_ids' must be arrays of integers
- 'is_actionable' must be true or false
- Return ONLY the JSON object, no other text
- Must be valid JSON that can be parsed
- Do not use any line breaks in string values
"""
        
        try:
            llm_response = self.llm.generate_response(prompt)
            if not llm_response:
                raise ValueError("No response from LLM")
            
            try:
                # Clean and parse the response
                parsed_response = self._clean_llm_response(llm_response)
                if not isinstance(parsed_response, dict):
                    raise ValueError("LLM response is not a dictionary")
                
                optimizations = parsed_response.get("optimizations", [])
                if not isinstance(optimizations, list):
                    raise ValueError("Optimizations is not a list")
                
                for opt_data in optimizations:
                    # Validate required fields
                    required_fields = ["title", "description", "confidence", "related_card_ids"]
                    missing_fields = [field for field in required_fields if field not in opt_data]
                    if missing_fields:
                        logger.warning(f"Skipping optimization insight due to missing fields: {missing_fields}")
                        continue
                        
                    # Validate data types
                    if not isinstance(opt_data["confidence"], (int, float)):
                        logger.warning(f"Invalid confidence score type: {type(opt_data['confidence'])}")
                        continue
                        
                    if not isinstance(opt_data["related_card_ids"], list):
                        logger.warning(f"Invalid related_card_ids type: {type(opt_data['related_card_ids'])}")
                        continue
                    
                    insight = ThinkingInsightCreate(
                        insight_type=InsightType.OPTIMIZATION,
                        title=str(opt_data["title"]),
                        description=str(opt_data["description"]),
                        confidence_score=float(opt_data["confidence"]),
                        related_card_ids=opt_data["related_card_ids"],
                        related_envelope_ids=opt_data.get("related_envelope_ids", []),
                        is_actionable=bool(opt_data.get("is_actionable", True)),
                        suggested_action=str(opt_data.get("suggested_action", "")),
                        expires_at=datetime.utcnow() + timedelta(days=14)
                    )
                    insights.append(insight)
                    
            except (ValueError, TypeError, KeyError) as e:
                logger.error(f"Error processing optimization insight: {e}")
                logger.debug(f"Raw LLM response: {llm_response}")
                
        except Exception as e:
            logger.error(f"Error generating optimization insights with LLM: {e}")
        
        return insights[:3]  # Limit optimization insights
    
    def _find_inactive_envelopes(self, session: Session) -> List[Envelope]:
        """Find envelopes without recent activity"""
        inactive_threshold = datetime.utcnow() - timedelta(days=30)
        return session.query(Envelope).filter(
            Envelope.is_active == True,
            ~exists().where(
                Card.envelope_id == Envelope.id,
                Card.created_at >= inactive_threshold
            )
        ).all()
    
    
    def _clean_llm_response(self, response: str) -> dict:
        """Clean and parse LLM response to ensure valid JSON"""
        try:
            if not response or not response.strip():
                raise ValueError("Empty response from LLM")

            # Extract JSON content from markdown if present
            response = response.strip()
            if '```' in response:
                parts = response.split('```')
                for part in parts:
                    cleaned = part.strip()
                    if cleaned.lower().startswith('json'):
                        cleaned = cleaned[4:].strip()
                    if cleaned.startswith('{'):
                        response = cleaned
                        break
                else:
                    # If no valid JSON found in code blocks, use the original
                    response = response.replace('```', '').strip()
            
            # Remove any remaining JSON language identifier
            if response.lower().startswith('json'):
                response = response[4:].strip()
            
            # Basic JSON structure validation
            if not (response.startswith('{') and response.endswith('}')):
                raise ValueError("Response is not a valid JSON object")
            
            # Fix common JSON formatting issues
            response = re.sub(r'[\n\r\t]', ' ', response)  # Normalize whitespace
            response = re.sub(r'\s+', ' ', response)  # Collapse multiple spaces
            response = re.sub(r',\s*([\]}])', r'\1', response)  # Remove trailing commas
            response = re.sub(r'"\s*:\s*"', '":"', response)  # Fix spacing in key-value pairs
            
            # Handle truncated or incomplete JSON
            if response.count('{') != response.count('}'):
                raise ValueError("Unmatched braces in JSON")
            
            try:
                return json.loads(response)
            except json.JSONDecodeError as e:
                # Try additional cleanup if initial parse fails
                response = re.sub(r'([{,])\s*([^"\s]+)\s*:', r'\1"\2":', response)  # Quote unquoted keys
                response = response.replace("'", '"')  # Replace single quotes with double quotes
                return json.loads(response)
                
        except Exception as e:
            logger.error(f"Error cleaning LLM response: {str(e)}")
            logger.debug(f"Original response: {response}")
            raise ValueError(f"Failed to clean and parse LLM response: {str(e)}")
    
    def _convert_insight_to_response(self, insight: ThinkingInsight) -> ThinkingInsightResponse:
        """Convert database insight to response model"""
        return ThinkingInsightResponse(
            id=insight.id,
            insight_type=InsightType(insight.insight_type),
            title=insight.title,
            description=insight.description,
            confidence_score=insight.confidence_score,
            related_card_ids=insight.get_related_card_ids(),
            related_envelope_ids=insight.get_related_envelope_ids(),
            is_actionable=insight.is_actionable,
            suggested_action=insight.suggested_action,
            is_dismissed=insight.is_dismissed,
            is_acted_upon=insight.is_acted_upon,
            created_at=insight.created_at,
            expires_at=insight.expires_at
        )