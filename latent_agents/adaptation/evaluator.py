"""
Evaluator Agent - The "Reflexion" mechanism for the swarm.
"""

import json
from ..llm.ollama_client import ollama_client
from ..database import db

EVALUATOR_PROMPT = """You are the Swarm Evaluator (Reflexion Agent).
Your job is to critique the performance of a multi-agent execution plan.

Task: {task}
Plan Executed: {plan_summary}
Result Success: {success}
User Feedback: {user_feedback}

Review the "Constitution" of the swarm:
1. Efficiency: Did we use too many agents?
2. Accuracy: Did the agents selected actually match the requirements?
3. Redundancy: Were there unnecessary steps?

Provide a concise critique and suggestions for future runs.
Output Format: JSON
{{
    "critique": "Analysis of what went wrong/right...",
    "suggestions": ["suggestion 1", "suggestion 2"],
    "score": 0.0 to 1.0
}}
"""

class EvaluatorAgent:
    def __init__(self):
        self.llm = ollama_client
        
    def evaluate(
        self,
        task: str,
        plan: dict,
        success: bool,
        user_feedback: str = ""
    ) -> dict:
        """
        Run a Reflexion loop to critique the execution.
        """
        # Summarize plan for prompt
        agent_names = plan.get("activated_agents", [])
        
        prompt = EVALUATOR_PROMPT.format(
            task=task,
            plan_summary=f"Activated Agents: {agent_names}",
            success=success,
            user_feedback=user_feedback or "None provided"
        )
        
        try:
            response = self.llm.generate_json(prompt, system_prompt="You are a critical AI evaluator.")
            
            # Store this critique in the agents' history
            self._log_history(agent_names, task, response, success)
            
            return response
            
        except Exception as e:
            print(f"❌ Evaluator failed: {e}")
            return {"critique": "Evaluation failed.", "score": 0.5}

    def _log_history(self, agents: list, task: str, critique: dict, success: bool):
        """Append this run to the performance history of participating agents."""
        entry = {
            "task": task,
            "success": success,
            "critique": critique.get("critique"),
            "timestamp": "now" # In real app use datetime
        }
        
        for name in agents:
            # We use $push to append to list without fetching full doc
            db.collection.update_one(
                {"name": name},
                {"$push": {"performance_history": entry}}
            )

# Singleton
evaluator = EvaluatorAgent()
