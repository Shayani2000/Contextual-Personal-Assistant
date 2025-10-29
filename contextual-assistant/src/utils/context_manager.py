"""
Context Management System for maintaining dynamic user context
"""

from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
from sqlalchemy import func, desc, and_, or_
import logging
from collections import defaultdict, Counter
import json

from ..storage.database import DatabaseManager, UserContext, Card, Envelope, Keyword
from ..models.schemas import (
    UserContextCreate, UserContextResponse, ContextType,
    EnvelopeResponse, CardResponse
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ContextManager:
    """
    Manages dynamic user context including projects, companies, people, and themes
    """
    
    def __init__(self, database_url: str = None):
        self.db_manager = DatabaseManager(database_url or "sqlite:///./data/assistant.db")
        
        # Context decay parameters
        self.relevance_decay_days = 30  # Days after which relevance starts decaying
        self.min_relevance_threshold = 0.1  # Minimum relevance to keep context active
        self.max_contexts_per_type = 50  # Maximum contexts to maintain per type
    
    def get_current_context(self, limit_per_type: int = 10) -> Dict[str, List[UserContextResponse]]:
        """
        Get the current active user context organized by type
        """
        session = self.db_manager.get_session()
        try:
            # Get active contexts ordered by relevance and recency
            contexts = session.query(UserContext).filter(
                UserContext.is_active == True,
                UserContext.relevance_score >= self.min_relevance_threshold
            ).order_by(
                UserContext.context_type,
                desc(UserContext.relevance_score),
                desc(UserContext.last_referenced)
            ).all()
            
            # Group by type and limit
            context_by_type = defaultdict(list)
            type_counts = defaultdict(int)
            
            for context in contexts:
                if type_counts[context.context_type] < limit_per_type:
                    context_response = self._convert_context_to_response(context)
                    context_by_type[context.context_type].append(context_response)
                    type_counts[context.context_type] += 1
            
            return dict(context_by_type)
            
        finally:
            session.close()
    
    def update_context_from_card(self, card_data: Dict[str, Any]) -> List[UserContextResponse]:
        """
        Update user context based on a newly created card
        """
        session = self.db_manager.get_session()
        try:
            updated_contexts = []
            
            # Extract entities from card
            entities = card_data.get("additional_entities", {})
            assignee = card_data.get("assignee")
            keywords = card_data.get("keywords", [])
            envelope_id = card_data.get("envelope_id")
            
            # Update person contexts
            if assignee:
                context = self._update_or_create_person_context(session, assignee, envelope_id)
                updated_contexts.append(self._convert_context_to_response(context))
            
            # Update organization contexts
            organizations = entities.get("organizations", [])
            for org in organizations:
                context = self._update_or_create_company_context(session, org, envelope_id)
                updated_contexts.append(self._convert_context_to_response(context))
            
            # Update theme contexts from keywords
            for keyword in keywords:
                if len(keyword) > 3 and self._is_significant_keyword(keyword):
                    context = self._update_or_create_theme_context(session, keyword, envelope_id)
                    updated_contexts.append(self._convert_context_to_response(context))
            
            # Update project context if envelope represents a project
            if envelope_id:
                envelope = session.query(Envelope).get(envelope_id)
                if envelope and envelope.envelope_type == "project":
                    context = self._update_or_create_project_context(session, envelope.name, envelope_id)
                    updated_contexts.append(self._convert_context_to_response(context))
            
            session.commit()
            return updated_contexts
            
        except Exception as e:
            session.rollback()
            logger.error(f"Error updating context from card: {e}")
            raise
        finally:
            session.close()
    
    def analyze_context_patterns(self) -> Dict[str, Any]:
        """
        Analyze patterns in user context to identify trends and insights
        """
        session = self.db_manager.get_session()
        try:
            analysis = {
                "most_active_people": self._get_most_active_people(session),
                "trending_themes": self._get_trending_themes(session),
                "active_projects": self._get_active_projects(session),
                "context_evolution": self._analyze_context_evolution(session),
                "collaboration_patterns": self._analyze_collaboration_patterns(session)
            }
            
            return analysis
            
        finally:
            session.close()
    
    def refresh_context_relevance(self) -> Dict[str, int]:
        """
        Refresh context relevance scores based on recent activity and time decay
        """
        session = self.db_manager.get_session()
        try:
            updated_counts = {"updated": 0, "deactivated": 0, "deleted": 0}
            
            # Get all active contexts
            contexts = session.query(UserContext).filter(UserContext.is_active == True).all()
            
            for context in contexts:
                # Calculate time-based decay
                days_since_reference = (datetime.utcnow() - context.last_referenced).days
                
                if days_since_reference > self.relevance_decay_days:
                    # Apply decay
                    decay_factor = max(0.1, 1.0 - (days_since_reference - self.relevance_decay_days) * 0.02)
                    new_relevance = context.relevance_score * decay_factor
                    
                    if new_relevance < self.min_relevance_threshold:
                        # Deactivate context
                        context.is_active = False
                        updated_counts["deactivated"] += 1
                    else:
                        context.relevance_score = new_relevance
                        updated_counts["updated"] += 1
                
                # Boost relevance based on recent activity
                recent_activity = self._get_recent_activity_score(session, context)
                if recent_activity > 0:
                    context.relevance_score = min(1.0, context.relevance_score + recent_activity * 0.1)
                    context.last_referenced = datetime.utcnow()
                    updated_counts["updated"] += 1
            
            # Clean up old inactive contexts
            old_threshold = datetime.utcnow() - timedelta(days=90)
            deleted_count = session.query(UserContext).filter(
                UserContext.is_active == False,
                UserContext.updated_at < old_threshold
            ).delete()
            updated_counts["deleted"] = deleted_count
            
            session.commit()
            return updated_counts
            
        except Exception as e:
            session.rollback()
            logger.error(f"Error refreshing context relevance: {e}")
            raise
        finally:
            session.close()
    
    def get_context_for_text(self, text: str, limit: int = 5) -> List[UserContextResponse]:
        """
        Get relevant context based on input text for better processing
        """
        session = self.db_manager.get_session()
        try:
            # Extract keywords from text
            words = set(text.lower().split())
            
            # Find contexts that match the text
            relevant_contexts = []
            contexts = session.query(UserContext).filter(
                UserContext.is_active == True
            ).order_by(desc(UserContext.relevance_score)).all()
            
            for context in contexts:
                # Check if context name appears in text
                if context.name.lower() in text.lower():
                    context.relevance_score += 0.1  # Boost for direct mention
                    relevant_contexts.append((context, 1.0))
                
                # Check for keyword overlap
                context_keywords = set(context.name.lower().split())
                overlap = len(words.intersection(context_keywords))
                if overlap > 0:
                    relevance = overlap / len(context_keywords)
                    relevant_contexts.append((context, relevance))
            
            # Sort by relevance and return top matches
            relevant_contexts.sort(key=lambda x: x[1], reverse=True)
            
            return [
                self._convert_context_to_response(context[0]) 
                for context in relevant_contexts[:limit]
            ]
            
        finally:
            session.close()
    
    def create_context(self, context_data: UserContextCreate) -> UserContextResponse:
        """
        Manually create a new context entry
        """
        session = self.db_manager.get_session()
        try:
            context = UserContext(
                context_type=context_data.context_type.value,
                name=context_data.name.lower(),
                description=context_data.description,
                relevance_score=context_data.relevance_score,
                related_envelope_id=context_data.related_envelope_id
            )
            
            context.set_metadata(context_data.metadata)
            
            session.add(context)
            session.commit()
            
            return self._convert_context_to_response(context)
            
        except Exception as e:
            session.rollback()
            logger.error(f"Error creating context: {e}")
            raise
        finally:
            session.close()
    
    def _update_or_create_person_context(
        self, 
        session: Session, 
        person_name: str, 
        envelope_id: Optional[int]
    ) -> UserContext:
        """Update or create person context"""
        
        context = session.query(UserContext).filter(
            UserContext.context_type == ContextType.PERSON.value,
            UserContext.name == person_name.lower()
        ).first()
        
        if context:
            context.last_referenced = datetime.utcnow()
            context.relevance_score = min(context.relevance_score + 0.1, 1.0)
            if envelope_id and not context.related_envelope_id:
                context.related_envelope_id = envelope_id
        else:
            context = UserContext(
                context_type=ContextType.PERSON.value,
                name=person_name.lower(),
                description=f"Person: {person_name}",
                relevance_score=0.6,
                related_envelope_id=envelope_id
            )
            session.add(context)
        
        return context
    
    def _update_or_create_company_context(
        self, 
        session: Session, 
        company_name: str, 
        envelope_id: Optional[int]
    ) -> UserContext:
        """Update or create company context"""
        
        context = session.query(UserContext).filter(
            UserContext.context_type == ContextType.COMPANY.value,
            UserContext.name == company_name.lower()
        ).first()
        
        if context:
            context.last_referenced = datetime.utcnow()
            context.relevance_score = min(context.relevance_score + 0.15, 1.0)
        else:
            context = UserContext(
                context_type=ContextType.COMPANY.value,
                name=company_name.lower(),
                description=f"Company: {company_name}",
                relevance_score=0.7,
                related_envelope_id=envelope_id
            )
            session.add(context)
        
        return context
    
    def _update_or_create_theme_context(
        self, 
        session: Session, 
        theme: str, 
        envelope_id: Optional[int]
    ) -> UserContext:
        """Update or create theme context"""
        
        context = session.query(UserContext).filter(
            UserContext.context_type == ContextType.THEME.value,
            UserContext.name == theme.lower()
        ).first()
        
        if context:
            context.last_referenced = datetime.utcnow()
            context.relevance_score = min(context.relevance_score + 0.05, 1.0)
        else:
            context = UserContext(
                context_type=ContextType.THEME.value,
                name=theme.lower(),
                description=f"Theme: {theme}",
                relevance_score=0.4,
                related_envelope_id=envelope_id
            )
            session.add(context)
        
        return context
    
    def _update_or_create_project_context(
        self, 
        session: Session, 
        project_name: str, 
        envelope_id: Optional[int]
    ) -> UserContext:
        """Update or create project context"""
        
        context = session.query(UserContext).filter(
            UserContext.context_type == ContextType.PROJECT.value,
            UserContext.name == project_name.lower()
        ).first()
        
        if context:
            context.last_referenced = datetime.utcnow()
            context.relevance_score = min(context.relevance_score + 0.2, 1.0)
        else:
            context = UserContext(
                context_type=ContextType.PROJECT.value,
                name=project_name.lower(),
                description=f"Project: {project_name}",
                relevance_score=0.8,
                related_envelope_id=envelope_id
            )
            session.add(context)
        
        return context
    
    def _is_significant_keyword(self, keyword: str) -> bool:
        """Determine if a keyword is significant enough to track"""
        # Filter out common words and short keywords
        common_words = {
            "the", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by",
            "this", "that", "these", "those", "what", "when", "where", "why", "how",
            "can", "will", "should", "would", "could", "may", "might", "must"
        }
        
        return (
            len(keyword) > 3 and
            keyword.lower() not in common_words and
            keyword.isalpha()
        )
    
    def _get_recent_activity_score(self, session: Session, context: UserContext) -> float:
        """Get activity score based on recent cards related to this context"""
        recent_threshold = datetime.utcnow() - timedelta(days=7)
        
        # Count recent cards that mention this context
        activity_count = 0
        
        if context.context_type == ContextType.PERSON.value:
            activity_count = session.query(Card).filter(
                Card.assignee == context.name,
                Card.created_at >= recent_threshold
            ).count()
        
        elif context.related_envelope_id:
            activity_count = session.query(Card).filter(
                Card.envelope_id == context.related_envelope_id,
                Card.created_at >= recent_threshold
            ).count()
        
        # Normalize activity score
        return min(activity_count * 0.1, 0.5)
    
    def _get_most_active_people(self, session: Session) -> List[Dict[str, Any]]:
        """Get most active people based on recent interactions"""
        recent_threshold = datetime.utcnow() - timedelta(days=30)
        
        people_contexts = session.query(UserContext).filter(
            UserContext.context_type == ContextType.PERSON.value,
            UserContext.is_active == True,
            UserContext.last_referenced >= recent_threshold
        ).order_by(desc(UserContext.relevance_score)).limit(10).all()
        
        result = []
        for context in people_contexts:
            # Count related cards
            card_count = session.query(Card).filter(
                Card.assignee == context.name,
                Card.created_at >= recent_threshold
            ).count()
            
            result.append({
                "name": context.name.title(),
                "relevance_score": context.relevance_score,
                "card_count": card_count,
                "last_referenced": context.last_referenced
            })
        
        return result
    
    def _get_trending_themes(self, session: Session) -> List[Dict[str, Any]]:
        """Get trending themes based on keyword frequency"""
        recent_threshold = datetime.utcnow() - timedelta(days=14)
        
        # Get keywords from recent cards
        keywords = session.query(Keyword).join(Keyword.cards).filter(
            Card.created_at >= recent_threshold
        ).order_by(desc(Keyword.frequency)).limit(20).all()
        
        result = []
        for keyword in keywords:
            result.append({
                "theme": keyword.word.title(),
                "frequency": keyword.frequency,
                "importance_score": keyword.importance_score
            })
        
        return result
    
    def _get_active_projects(self, session: Session) -> List[Dict[str, Any]]:
        """Get active projects based on recent activity"""
        recent_threshold = datetime.utcnow() - timedelta(days=30)
        
        project_contexts = session.query(UserContext).filter(
            UserContext.context_type == ContextType.PROJECT.value,
            UserContext.is_active == True
        ).order_by(desc(UserContext.relevance_score)).limit(10).all()
        
        result = []
        for context in project_contexts:
            # Get related envelope and card count
            card_count = 0
            envelope_name = context.name
            
            if context.related_envelope_id:
                envelope = session.query(Envelope).get(context.related_envelope_id)
                if envelope:
                    envelope_name = envelope.name
                    card_count = session.query(Card).filter(
                        Card.envelope_id == envelope.id,
                        Card.created_at >= recent_threshold
                    ).count()
            
            result.append({
                "name": envelope_name.title(),
                "relevance_score": context.relevance_score,
                "recent_activity": card_count,
                "last_referenced": context.last_referenced
            })
        
        return result
    
    def _analyze_context_evolution(self, session: Session) -> Dict[str, Any]:
        """Analyze how context has evolved over time"""
        # This is a simplified analysis - could be expanded significantly
        now = datetime.utcnow()
        week_ago = now - timedelta(days=7)
        month_ago = now - timedelta(days=30)
        
        # Count contexts created in different periods
        recent_contexts = session.query(UserContext).filter(
            UserContext.created_at >= week_ago
        ).count()
        
        monthly_contexts = session.query(UserContext).filter(
            UserContext.created_at >= month_ago
        ).count()
        
        total_contexts = session.query(UserContext).count()
        
        return {
            "total_contexts": total_contexts,
            "monthly_new": monthly_contexts,
            "weekly_new": recent_contexts,
            "growth_rate": (monthly_contexts / max(total_contexts - monthly_contexts, 1)) * 100
        }
    
    def _analyze_collaboration_patterns(self, session: Session) -> Dict[str, Any]:
        """Analyze collaboration patterns between people"""
        recent_threshold = datetime.utcnow() - timedelta(days=30)
        
        # Get cards with assignees from recent period
        cards_with_people = session.query(Card).filter(
            Card.assignee.isnot(None),
            Card.created_at >= recent_threshold
        ).all()
        
        # Count collaborations (simplified - people mentioned together)
        collaborations = Counter()
        for card in cards_with_people:
            if card.assignee:
                collaborations[card.assignee] += 1
        
        most_collaborative = collaborations.most_common(5)
        
        return {
            "most_mentioned_people": [{"name": name.title(), "mentions": count} for name, count in most_collaborative],
            "total_people_mentioned": len(collaborations),
            "average_mentions_per_person": sum(collaborations.values()) / max(len(collaborations), 1)
        }
    
    def _convert_context_to_response(self, context: UserContext) -> UserContextResponse:
        """Convert database context to response model"""
        return UserContextResponse(
            id=context.id,
            context_type=ContextType(context.context_type),
            name=context.name,
            description=context.description,
            relevance_score=context.relevance_score,
            metadata=context.get_context_data(),
            related_envelope_id=context.related_envelope_id,
            created_at=context.created_at,
            updated_at=context.updated_at,
            last_referenced=context.last_referenced,
            is_active=context.is_active
        )