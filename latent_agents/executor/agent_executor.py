"""
Agent Executor - The core runtime that brings latent agents to life.

When an agent is "activated" from the latent space, this executor:
1. Retrieves the agent's configuration (model_id, system_prompt, tools)
2. Invokes the appropriate LLM (Fireworks API) with the agent's persona
3. Passes any registered tools to the agent
4. Returns the agent's response
"""

from typing import Dict, List, Any, Optional
from datetime import datetime

from ..llm.fireworks_client import fireworks_client
from ..database import db


class AgentExecutor:
    """
    Executes activated agents using their configured LLM and tools.
    """
    
    def __init__(self):
        self.execution_log = []
    
    def execute_agent(
        self,
        agent: Dict,
        task: str,
        context: str = "",
        tools: List[Dict] = None
    ) -> Dict[str, Any]:
        """
        Execute a single agent on a given task.
        
        Args:
            agent: Agent document from MongoDB
            task: The specific task for this agent
            context: Additional context (memory, previous agent outputs)
            tools: Available tools for this agent
            
        Returns:
            Agent's response and metadata
        """
        agent_name = agent.get("name", "Unknown")
        model_id = agent.get("model_id", "accounts/fireworks/models/llama-v3p1-8b-instruct")
        system_prompt = agent.get("system_prompt", "You are a helpful AI assistant.")
        
        # Build the full prompt
        full_prompt = f"""
TASK: {task}

CONTEXT:
{context if context else "No additional context provided."}

Please complete this task according to your capabilities.
"""
        
        print(f"🚀 Executing Agent: {agent_name} (Model: {model_id})")
        print(f"   Task: {task[:80]}...")
        
        try:
            # Invoke Fireworks with agent's specific model
            print(f"   Calling Fireworks API...")
            response = fireworks_client.generate(
                prompt=full_prompt,
                system_prompt=system_prompt,
                model=model_id,
                temperature=0.7
            )
            print(f"   ✅ Fireworks responded ({len(response)} chars)")
            
            # Log execution
            log_entry = {
                "agent": agent_name,
                "model": model_id,
                "task": task[:100],
                "timestamp": datetime.utcnow().isoformat(),
                "success": True
            }
            self.execution_log.append(log_entry)
            
            # Update agent stats in DB
            db.collection.update_one(
                {"name": agent_name},
                {"$inc": {"activation_count": 1, "success_count": 1}}
            )
            
            return {
                "agent": agent_name,
                "output": response,
                "model_used": model_id,
                "success": True
            }
            
        except Exception as e:
            print(f"❌ Agent {agent_name} failed: {e}")
            return {
                "agent": agent_name,
                "output": f"Error: {e}",
                "success": False
            }
    
    def execute_plan(
        self,
        plan: Dict,
        original_task: str
    ) -> Dict[str, Any]:
        """
        Execute a full plan by running each subtask's agent sequentially.
        
        Args:
            plan: The plan from MetaPlanner
            original_task: The user's original request
            
        Returns:
            Combined results from all agents
        """
        results = []
        context_accumulator = f"Original User Request: {original_task}\n\n"
        
        subtasks = plan.get("subtasks", [])
        
        # Sort by priority (high first) and dependencies
        # Simple: just execute in order for now
        
        for subtask in subtasks:
            agent = subtask.get("matched_agent")
            if not agent:
                results.append({
                    "subtask_id": subtask.get("id"),
                    "status": "skipped",
                    "reason": "No agent matched"
                })
                continue
            
            task_desc = subtask.get("description", "Complete this task")
            
            # Execute
            result = self.execute_agent(
                agent=agent,
                task=task_desc,
                context=context_accumulator
            )
            
            # Accumulate context for next agent
            if result["success"]:
                context_accumulator += f"\n--- Output from {result['agent']} ---\n"
                context_accumulator += result["output"][:500] + "\n"
            
            results.append({
                "subtask_id": subtask.get("id"),
                "agent": result["agent"],
                "output": result["output"],
                "success": result["success"]
            })
        
        return {
            "plan_id": plan.get("_id"),
            "total_subtasks": len(subtasks),
            "results": results,
            "final_context": context_accumulator
        }
    
    def get_execution_log(self) -> List[Dict]:
        """Return recent execution history."""
        return self.execution_log[-20:]  # Last 20


# Singleton
executor = AgentExecutor()
