"""
RL Optimizer - Learns and adapts agent relations based on task performance.

Implements a Hebbian-like learning mechanism:
- "Agents that work together, wire together"
- Updates connection strengths based on successful plans
- Adjusts individual agent performance scores
"""

import math
from typing import List, Dict, Any
from datetime import datetime

from ..database import db


class RLOptimizer:
    """
    Reinforcement Learning style optimizer for the Agent Swarm.
    """
    
    def __init__(self, learning_rate: float = 0.1, decay_rate: float = 0.01):
        self.lr = learning_rate
        self.decay = decay_rate
    
    def process_feedback(
        self,
        plan: Dict[str, Any],
        success: bool,
        user_rating: float = None  # 0.0 to 1.0
    ) -> Dict[str, Any]:
        """
        Update system based on execution feedback.
        
        Args:
            plan: The executed plan containing activated agents
            success: Whether the task was successful
            user_rating: Optional granular rating
            
        Returns:
            Stats about updates performed
        """
        reward = 1.0 if success else -0.5
        if user_rating is not None:
            # Blend binary success with granular rating
            reward = (reward + (user_rating * 2 - 1)) / 2
        
        activated_agents = plan.get("activated_agents", [])
        if not activated_agents:
            return {"status": "no_agents_to_update"}
        
        updates = 0
        
        # 1. Update Individual Performance Scores
        for agent_name in activated_agents:
            self._update_agent_score(agent_name, reward)
            updates += 1
            
        # 2. Update Inter-Agent Relations (Hebbian Learning)
        # Connect every pair of agents that were activated together
        if len(activated_agents) > 1:
            pairs = self._get_pairs(activated_agents)
            for agent_a, agent_b in pairs:
                self._update_relation(agent_a, agent_b, reward)
                self._update_relation(agent_b, agent_a, reward) # Symmetric for now
        
        return {
            "status": "success",
            "agents_updated": len(activated_agents),
            "relations_updated": len(activated_agents) * (len(activated_agents) - 1)
        }
        
    def _get_pairs(self, items: List[str]):
        """Generate all unique pairs from list."""
        pairs = []
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                pairs.append((items[i], items[j]))
        return pairs
    
    def _update_agent_score(self, agent_name: str, reward: float):
        """Update scalar performance score for an agent."""
        agent = db.find_agent_by_name(agent_name)
        if not agent:
            return
            
        current = agent.get("performance_score", 0.5)
        
        # Simple gradient update
        new_score = current + (self.lr * reward)
        new_score = max(0.0, min(1.0, new_score)) # Clamp 0-1
        
        db.update_agent_by_name(agent_name, {"performance_score": new_score})
        
    def _update_relation(self, source: str, target: str, reward: float):
        """
        Update connection strength from source to target.
        Acts as update to Transition Probability P(Question -> Agent_B | Agent_A).
        """
        agent = db.find_agent_by_name(source)
        if not agent:
            return
            
        relations = agent.get("relations", {})
        # Initialize if missing
        if target not in relations:
            relations[target] = 0.1 # Small initial probability
            
        current_strength = relations.get(target, 0.1)
        
        # RL Update Rule
        # Increase prob if good, decrease if bad
        delta = self.lr * reward
        if reward < 0:
            delta *= 2.0 # Punish mistakes harder to prune bad paths
            
        new_strength = current_strength + delta
        new_strength = max(0.01, min(1.0, new_strength)) # Clamp
        
        key = f"relations.{target}"
        db.update_agent_by_name(source, {key: new_strength})


# Singleton
optimizer = RLOptimizer()
