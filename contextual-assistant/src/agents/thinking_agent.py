"""
Thinking Agent for proactive analysis and intelligent suggestions
"""

from typing import List, Dict, Any, Optional, Tuple, Set
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
from sqlalchemy import func, desc, and_, or_
import logging
from collections import defaultdict, Counter
from dataclasses import dataclass
import json

from ..storage.database import (
    DatabaseManager, Card, Envelope, UserContext, 
    ThinkingInsight, Keyword
)
from ..models.schemas import (
    ThinkingInsightCreate, ThinkingInsightResponse, 
    InsightType, Priority, CardType, Status
)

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
    
    def __init__(self, database_url: str = None, config: AnalysisConfig = None):
        self.db_manager = DatabaseManager(database_url or "sqlite:///./data/assistant.db")
        self.config = config or AnalysisConfig()
    
    def run_analysis(self) -> Dict[str, Any]:
        """
        Run complete analysis and generate insights
        """
        logger.info("Starting thinking agent analysis...")
        start_time = datetime.now()
        
        session = self.db_manager.get_session()
        try:
            analysis_results = {
                "timestamp": start_time.isoformat(),
                "insights_generated": 0,
                "analysis_duration_ms": 0,
                "categories": {
                    "next_steps": 0,
                    "recommendations": 0,
                    "conflicts": 0,
                    "optimizations": 0
                }
            }
            
            # Clear old insights that have expired
            self._cleanup_expired_insights(session)
            
            # Generate different types of insights
            next_step_insights = self._generate_next_step_insights(session)
            recommendation_insights = self._generate_recommendation_insights(session)
            conflict_insights = self._generate_conflict_insights(session)
            optimization_insights = self._generate_optimization_insights(session)
            
            # Combine all insights
            all_insights = (
                next_step_insights + 
                recommendation_insights + 
                conflict_insights + 
                optimization_insights
            )
            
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
                    priority=insight_create.priority.value,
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
            
            logger.info(f"Generated {len(limited_insights)} insights in {analysis_results['analysis_duration_ms']}ms")
            return analysis_results
            
        except Exception as e:
            session.rollback()
            logger.error(f"Error in thinking agent analysis: {e}")
            raise
        finally:
            session.close()
    
    def get_active_insights(self, limit: int = 10) -> List[ThinkingInsightResponse]:
        """
        Get currently active insights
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
                desc(ThinkingInsight.priority),
                desc(ThinkingInsight.confidence_score),
                desc(ThinkingInsight.created_at)
            ).limit(limit).all()
            
            return [self._convert_insight_to_response(insight) for insight in insights]
            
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
        Generate next step suggestions based on completed tasks and patterns
        """
        insights = []
        
        # Find recently completed tasks
        recent_threshold = datetime.utcnow() - timedelta(days=7)
        completed_tasks = session.query(Card).filter(
            Card.card_type == CardType.TASK.value,
            Card.status == Status.COMPLETED.value,
            Card.updated_at >= recent_threshold
        ).all()
        
        for completed_task in completed_tasks:
            # Look for related pending tasks in the same envelope
            if completed_task.envelope_id:
                related_pending = session.query(Card).filter(
                    Card.envelope_id == completed_task.envelope_id,
                    Card.status == Status.PENDING.value,
                    Card.id != completed_task.id
                ).order_by(Card.created_at).first()
                
                if related_pending:
                    insight = ThinkingInsightCreate(
                        insight_type=InsightType.NEXT_STEP,
                        title=f"Next step after completing '{completed_task.description[:30]}...'",
                        description=f"You completed '{completed_task.description}'. Consider working on '{related_pending.description}' next, as they're both in the same project/area.",
                        confidence_score=0.8,
                        related_card_ids=[completed_task.id, related_pending.id],
                        related_envelope_ids=[completed_task.envelope_id],
                        is_actionable=True,
                        suggested_action=f"Start working on: {related_pending.description}",
                        priority=self._determine_insight_priority(related_pending.priority),
                        expires_at=datetime.utcnow() + timedelta(days=7)
                    )
                    insights.append(insight)
        
        # Find tasks with approaching deadlines that need preparation
        upcoming_threshold = datetime.utcnow() + timedelta(days=3)
        upcoming_tasks = session.query(Card).filter(
            Card.card_type == CardType.TASK.value,
            Card.status == Status.PENDING.value,
            Card.due_date.isnot(None),
            Card.due_date <= upcoming_threshold,
            Card.due_date > datetime.utcnow()
        ).all()
        
        for task in upcoming_tasks:
            days_until_due = (task.due_date - datetime.utcnow()).days
            insight = ThinkingInsightCreate(
                insight_type=InsightType.NEXT_STEP,
                title=f"Upcoming deadline: {task.description[:30]}...",
                description=f"Task '{task.description}' is due in {days_until_due} days. Consider prioritizing this task.",
                confidence_score=0.9,
                related_card_ids=[task.id],
                related_envelope_ids=[task.envelope_id] if task.envelope_id else [],
                is_actionable=True,
                suggested_action=f"Prioritize: {task.description}",
                priority=Priority.HIGH,
                expires_at=task.due_date
            )
            insights.append(insight)
        
        return insights[:5]  # Limit next step insights
    
    def _generate_recommendation_insights(self, session: Session) -> List[ThinkingInsightCreate]:
        """
        Generate recommendations based on patterns and optimization opportunities
        """
        insights = []
        
        # Find unrelated ideas that could be grouped together
        ideas_by_keywords = self._group_ideas_by_similarity(session)
        
        for keyword_group, ideas in ideas_by_keywords.items():
            if len(ideas) >= 3:  # At least 3 related ideas
                insight = ThinkingInsightCreate(
                    insight_type=InsightType.RECOMMENDATION,
                    title=f"Group related ideas about '{keyword_group}'",
                    description=f"You have {len(ideas)} ideas related to '{keyword_group}'. Consider creating a dedicated project or envelope for this theme.",
                    confidence_score=0.7,
                    related_card_ids=[idea.id for idea in ideas],
                    related_envelope_ids=[],
                    is_actionable=True,
                    suggested_action=f"Create a new envelope for '{keyword_group}' theme",
                    priority=Priority.MEDIUM,
                    expires_at=datetime.utcnow() + timedelta(days=14)
                )
                insights.append(insight)
        
        # Find people with multiple pending tasks
        people_task_counts = self._analyze_assignee_workload(session)
        
        for person, task_count in people_task_counts.items():
            if task_count >= 4:  # Person has many pending tasks
                insight = ThinkingInsightCreate(
                    insight_type=InsightType.RECOMMENDATION,
                    title=f"High workload for {person.title()}",
                    description=f"{person.title()} has {task_count} pending tasks. Consider redistributing workload or setting priorities.",
                    confidence_score=0.8,
                    related_card_ids=[],
                    related_envelope_ids=[],
                    is_actionable=True,
                    suggested_action=f"Review and prioritize tasks for {person.title()}",
                    priority=Priority.HIGH,
                    expires_at=datetime.utcnow() + timedelta(days=7)
                )
                insights.append(insight)
        
        # Find envelopes with too many cards
        overcrowded_envelopes = self._find_overcrowded_envelopes(session)
        
        for envelope in overcrowded_envelopes:
            insight = ThinkingInsightCreate(
                insight_type=InsightType.RECOMMENDATION,
                title=f"Consider splitting '{envelope.name}' envelope",
                description=f"The '{envelope.name}' envelope has {envelope.card_count} cards. Consider breaking it into smaller, more focused envelopes.",
                confidence_score=0.6,
                related_card_ids=[],
                related_envelope_ids=[envelope.id],
                is_actionable=True,
                suggested_action=f"Review and split '{envelope.name}' envelope",
                priority=Priority.LOW,
                expires_at=datetime.utcnow() + timedelta(days=30)
            )
            insights.append(insight)
        
        return insights[:5]  # Limit recommendation insights
    
    def _generate_conflict_insights(self, session: Session) -> List[ThinkingInsightCreate]:
        """
        Generate insights about conflicts and overlaps
        """
        insights = []
        
        # Find scheduling conflicts (same person, same day)
        conflicts = self._find_scheduling_conflicts(session)
        
        for conflict_group in conflicts:
            tasks = conflict_group["tasks"]
            date = conflict_group["date"]
            person = conflict_group["person"]
            
            insight = ThinkingInsightCreate(
                insight_type=InsightType.CONFLICT,
                title=f"Scheduling conflict for {person.title()}",
                description=f"{person.title()} has {len(tasks)} tasks scheduled for {date.strftime('%Y-%m-%d')}. This may be too much for one day.",
                confidence_score=0.9,
                related_card_ids=[task.id for task in tasks],
                related_envelope_ids=[],
                is_actionable=True,
                suggested_action=f"Reschedule or redistribute tasks for {person.title()} on {date.strftime('%Y-%m-%d')}",
                priority=Priority.HIGH,
                expires_at=date
            )
            insights.append(insight)
        
        # Find duplicate or very similar tasks
        duplicates = self._find_duplicate_tasks(session)
        
        for duplicate_group in duplicates:
            if len(duplicate_group) >= 2:
                insight = ThinkingInsightCreate(
                    insight_type=InsightType.CONFLICT,
                    title="Potential duplicate tasks found",
                    description=f"Found {len(duplicate_group)} similar tasks: {', '.join([task.description[:20] + '...' for task in duplicate_group[:2]])}",
                    confidence_score=0.7,
                    related_card_ids=[task.id for task in duplicate_group],
                    related_envelope_ids=[],
                    is_actionable=True,
                    suggested_action="Review and merge or clarify duplicate tasks",
                    priority=Priority.MEDIUM,
                    expires_at=datetime.utcnow() + timedelta(days=14)
                )
                insights.append(insight)
        
        return insights[:3]  # Limit conflict insights
    
    def _generate_optimization_insights(self, session: Session) -> List[ThinkingInsightCreate]:
        """
        Generate optimization suggestions
        """
        insights = []
        
        # Find old pending tasks that might need attention
        old_threshold = datetime.utcnow() - timedelta(days=14)
        old_tasks = session.query(Card).filter(
            Card.card_type == CardType.TASK.value,
            Card.status == Status.PENDING.value,
            Card.created_at < old_threshold
        ).order_by(Card.created_at).limit(5).all()
        
        if old_tasks:
            insight = ThinkingInsightCreate(
                insight_type=InsightType.OPTIMIZATION,
                title=f"Review {len(old_tasks)} old pending tasks",
                description=f"You have {len(old_tasks)} tasks that have been pending for more than 2 weeks. Consider reviewing their relevance or breaking them down.",
                confidence_score=0.8,
                related_card_ids=[task.id for task in old_tasks],
                related_envelope_ids=[],
                is_actionable=True,
                suggested_action="Review old pending tasks and update or remove as needed",
                priority=Priority.MEDIUM,
                expires_at=datetime.utcnow() + timedelta(days=7)
            )
            insights.append(insight)
        
        # Find envelopes without recent activity
        inactive_envelopes = self._find_inactive_envelopes(session)
        
        for envelope in inactive_envelopes:
            insight = ThinkingInsightCreate(
                insight_type=InsightType.OPTIMIZATION,
                title=f"Inactive envelope: '{envelope.name}'",
                description=f"The '{envelope.name}' envelope hasn't had new activity recently. Consider archiving if no longer relevant.",
                confidence_score=0.6,
                related_card_ids=[],
                related_envelope_ids=[envelope.id],
                is_actionable=True,
                suggested_action=f"Review and possibly archive '{envelope.name}' envelope",
                priority=Priority.LOW,
                expires_at=datetime.utcnow() + timedelta(days=30)
            )
            insights.append(insight)
        
        return insights[:3]  # Limit optimization insights
    
    def _group_ideas_by_similarity(self, session: Session) -> Dict[str, List[Card]]:
        """Group ideas by similar keywords"""
        ideas = session.query(Card).filter(
            Card.card_type == CardType.IDEA.value
        ).all()
        
        # Group by common keywords
        keyword_groups = defaultdict(list)
        
        for idea in ideas:
            for keyword in idea.keywords:
                if len(keyword.word) > 3:  # Only significant keywords
                    keyword_groups[keyword.word].append(idea)
        
        # Filter groups with multiple ideas
        return {k: v for k, v in keyword_groups.items() if len(v) >= 3}
    
    def _analyze_assignee_workload(self, session: Session) -> Dict[str, int]:
        """Analyze workload by assignee"""
        pending_tasks = session.query(Card).filter(
            Card.card_type == CardType.TASK.value,
            Card.status == Status.PENDING.value,
            Card.assignee.isnot(None)
        ).all()
        
        workload = Counter()
        for task in pending_tasks:
            workload[task.assignee.lower()] += 1
        
        return dict(workload)
    
    def _find_overcrowded_envelopes(self, session: Session) -> List[Envelope]:
        """Find envelopes with too many cards"""
        return session.query(Envelope).filter(
            Envelope.card_count > 15,  # Threshold for "overcrowded"
            Envelope.is_active == True
        ).all()
    
    def _find_scheduling_conflicts(self, session: Session) -> List[Dict[str, Any]]:
        """Find scheduling conflicts"""
        conflict_threshold = datetime.utcnow() + timedelta(days=self.config.conflict_detection_days)
        
        tasks_with_dates = session.query(Card).filter(
            Card.card_type == CardType.TASK.value,
            Card.status.in_([Status.PENDING.value, Status.IN_PROGRESS.value]),
            Card.assignee.isnot(None),
            Card.due_date.isnot(None),
            Card.due_date <= conflict_threshold
        ).all()
        
        # Group by person and date
        conflicts = defaultdict(lambda: defaultdict(list))
        for task in tasks_with_dates:
            date = task.due_date.date()
            person = task.assignee.lower()
            conflicts[person][date].append(task)
        
        # Find conflicts (more than 2 tasks per person per day)
        conflict_groups = []
        for person, dates in conflicts.items():
            for date, tasks in dates.items():
                if len(tasks) > 2:
                    conflict_groups.append({
                        "person": person,
                        "date": datetime.combine(date, datetime.min.time()),
                        "tasks": tasks
                    })
        
        return conflict_groups
    
    def _find_duplicate_tasks(self, session: Session) -> List[List[Card]]:
        """Find potentially duplicate tasks"""
        pending_tasks = session.query(Card).filter(
            Card.card_type == CardType.TASK.value,
            Card.status == Status.PENDING.value
        ).all()
        
        # Simple similarity check based on description words
        duplicates = []
        processed = set()
        
        for i, task1 in enumerate(pending_tasks):
            if task1.id in processed:
                continue
                
            similar_tasks = [task1]
            task1_words = set(task1.description.lower().split())
            
            for j, task2 in enumerate(pending_tasks[i+1:], i+1):
                if task2.id in processed:
                    continue
                    
                task2_words = set(task2.description.lower().split())
                
                # Calculate word overlap
                if len(task1_words) > 0 and len(task2_words) > 0:
                    overlap = len(task1_words.intersection(task2_words))
                    similarity = overlap / min(len(task1_words), len(task2_words))
                    
                    if similarity > 0.6:  # 60% word overlap threshold
                        similar_tasks.append(task2)
                        processed.add(task2.id)
            
            if len(similar_tasks) > 1:
                duplicates.append(similar_tasks)
                for task in similar_tasks:
                    processed.add(task.id)
        
        return duplicates
    
    def _find_inactive_envelopes(self, session: Session) -> List[Envelope]:
        """Find envelopes without recent activity"""
        inactive_threshold = datetime.utcnow() - timedelta(days=30)
        
        # Find envelopes where the most recent card is older than threshold
        inactive_envelopes = []
        envelopes = session.query(Envelope).filter(Envelope.is_active == True).all()
        
        for envelope in envelopes:
            most_recent_card = session.query(Card).filter(
                Card.envelope_id == envelope.id
            ).order_by(desc(Card.created_at)).first()
            
            if not most_recent_card or most_recent_card.created_at < inactive_threshold:
                inactive_envelopes.append(envelope)
        
        return inactive_envelopes
    
    def _determine_insight_priority(self, card_priority: str) -> Priority:
        """Map card priority to insight priority"""
        priority_map = {
            Priority.URGENT.value: Priority.HIGH,
            Priority.HIGH.value: Priority.HIGH,
            Priority.MEDIUM.value: Priority.MEDIUM,
            Priority.LOW.value: Priority.LOW
        }
        return priority_map.get(card_priority, Priority.MEDIUM)
    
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
            priority=Priority(insight.priority),
            is_dismissed=insight.is_dismissed,
            is_acted_upon=insight.is_acted_upon,
            created_at=insight.created_at,
            expires_at=insight.expires_at
        )