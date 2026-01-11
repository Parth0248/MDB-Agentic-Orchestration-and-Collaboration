"""
Meta-Planner - System 2 Reasoning for Task Decomposition.

Features:
- Meta-prompting for structured JSON output
- Agent retrieval via vector search + reranking
- Dynamic agent spawning when no match found
- Memory-aware planning
"""

import json
from datetime import datetime
from typing import Optional, List, Dict, Any

from ..database import db
from ..embeddings import embedding_service
from ..memory import memory
from ..llm.ollama_client import ollama_client


# Meta-prompt for task decomposition
PLANNER_SYSTEM_PROMPT = """You are a Meta-Planner AI that decomposes complex user tasks into structured execution plans.

You have access to a swarm of specialized AI agents. Your job is to:
1. Analyze the user's request
2. Think through what needs to be done (System 2 reasoning)
3. Identify which specialist agents should handle each subtask
4. If no existing agent is perfect, INVENT a new agent role/name that describes exactly what is needed
5. Output a structured JSON plan

Available Agent Types (Use these if they fit well, otherwise invent new ones):
{agent_descriptions}

Recent Context from Memory:
{memory_context}

You MUST respond with a valid JSON object in this exact format:
{{
    "thought": "Your reasoning about the task...",
    "plan": "High-level approach summary...",
    "subtasks": [
        {{
            "id": 1,
            "description": "What needs to be done",
            "required_agent": "Agent Name (Existing or New Ideal Agent)",
            "dependencies": [],
            "priority": "high/medium/low"
        }}
    ],
    "activated_agents": ["Agent Name 1", "Agent Name 2"],
    "needs_human_handoff": false,
    "handoff_reason": null
}}
"""


class MetaPlanner:
    """
    Meta-Planner for task decomposition and agent orchestration.
    
    Uses System 2 reasoning to break down complex tasks
    and assign them to specialized agents.
    """
    
    def __init__(self, llm_client=None):
        self.llm = llm_client or ollama_client
        self._agents_cache = None
        self._cache_time = None
    
    def _get_agents(self, force_refresh: bool = False) -> List[Dict]:
        """Get all available agents from the swarm."""
        # Cache for 5 minutes
        if (not force_refresh and 
            self._agents_cache and 
            self._cache_time and 
            (datetime.utcnow() - self._cache_time).seconds < 300):
            return self._agents_cache
        
        self._agents_cache = db.get_all_agents()
        self._cache_time = datetime.utcnow()
        return self._agents_cache
    
    def _get_agent_descriptions(self) -> str:
        """Format agent descriptions for the prompt."""
        agents = self._get_agents()
        descriptions = []
        for a in agents:
            desc = f"- **{a['name']}** ({a['role']}): {a.get('description', 'No description')}"
            descriptions.append(desc)
        return "\n".join(descriptions)
    
    def _get_memory_context(self, query: str, max_items: int = 5) -> str:
        """Retrieve relevant memory context for the query."""
        try:
            results = memory.query(query, top_k=max_items)
            if not results:
                return "No relevant context found."
            
            context_items = []
            for r in results:
                content = r.get("content", "")[:200]
                tier = r.get("memory_tier", "unknown")
                context_items.append(f"[{tier}] {content}")
            
            return "\n".join(context_items)
        except Exception as e:
            return f"Memory unavailable: {e}"
    
    def plan(
        self,
        user_request: str,
        include_memory: bool = True
    ) -> Dict:
        """
        Create an execution plan for a user request.
        
        Args:
            user_request: The user's task/request
            include_memory: Whether to include memory context
            
        Returns:
            Structured plan with subtasks and agents
        """
        # Build system prompt
        agent_descriptions = self._get_agent_descriptions()
        memory_context = self._get_memory_context(user_request) if include_memory else "Not used."
        
        system_prompt = PLANNER_SYSTEM_PROMPT.format(
            agent_descriptions=agent_descriptions,
            memory_context=memory_context
        )
        
        # Generate plan using LLM
        plan = self.llm.generate_json(
            prompt=f"User Request: {user_request}",
            system_prompt=system_prompt
        )
        
        # Validate and enrich the plan
        plan = self._validate_plan(plan, user_request)
        
        # Find best matching agents for each subtask
        plan = self._match_agents(plan)
        
        # Store the plan in memory for context
        if include_memory:
            memory.store(
                content=f"Plan created for: {user_request}",
                modality="text",
                metadata={"type": "plan", "subtask_count": len(plan.get("subtasks", []))}
            )
        
        return plan
    
    def _validate_plan(self, plan: Dict, original_request: str) -> Dict:
        """Validate and fix the plan structure."""
        if "error" in plan:
            # LLM failed to produce valid JSON, create fallback
            return {
                "thought": "Failed to parse structured plan, using fallback.",
                "plan": f"Process the request: {original_request}",
                "subtasks": [
                    {
                        "id": 1,
                        "description": original_request,
                        "required_agent": "Task Decomposer",
                        "dependencies": [],
                        "priority": "high"
                    }
                ],
                "activated_agents": ["Task Decomposer"],
                "needs_human_handoff": False,
                "handoff_reason": None,
                "raw_response": plan.get("raw_response")
            }
        
        # Ensure required fields exist
        plan.setdefault("thought", "")
        plan.setdefault("plan", "")
        plan.setdefault("subtasks", [])
        plan.setdefault("activated_agents", [])
        plan.setdefault("needs_human_handoff", False)
        
        # --- SMART SPAWN MODE ---
        # Only spawn new agents if no suitable match exists (score < threshold)
        # This prevents agent proliferation while allowing evolution
        SPAWN_THRESHOLD = 0.85  # Aggressive spawning for demo (was 0.65)
        
        for subtask in plan.get("subtasks", []):
            match_score = subtask.get("match_score", 0)
            
            if match_score < SPAWN_THRESHOLD:
                print(f"🔍 Low match ({match_score:.2f}) for: {subtask.get('description', '')[:40]}...")
                subtask["needs_spawn"] = True
                subtask["novelty_reason"] = f"Match score below threshold ({match_score:.2f})"
            else:
                print(f"✅ Good match ({match_score:.2f}) - reusing existing agent")
        
        return plan

    def _check_topic_novelty(self, query: str) -> float:
        """
        Check if we've handled this topic before by querying memory.
        Returns a novelty score (0.0 = seen before, 1.0 = completely new).
        """
        try:
            # Query memory for similar past requests
            results = memory.query(query, top_k=3)
            if not results:
                return 1.0  # Completely new
            
            # Check similarity of best match
            best_score = results[0].get("score", 0)
            return 1.0 - best_score
            
        except Exception as e:
            print(f"Topic novelty check failed: {e}")
            return 0.0 # Default to conservative behavior
    
    def _match_agents(self, plan: Dict) -> Dict:
        """Match subtasks to the best available agents using vector search."""
        agents = self._get_agents()
        agent_map = {a["name"]: a for a in agents}
        
        for subtask in plan.get("subtasks", []):
            required = subtask.get("required_agent", "")
            
            # DISABLE EXACT MATCH - force novelty check for everything
            # The LLM keeps selecting existing agent names instead of describing needed capabilities
            # if required in agent_map:
            #     subtask["matched_agent"] = agent_map[required]
            #     subtask["match_type"] = "exact"
            #     continue
            
            # Find best match via vector search
            query = f"{required}: {subtask.get('description', '')}"
            query_embedding = embedding_service.embed_query(query)
            
            results = db.vector_search(query_embedding, top_k=1)
            
            if results:
                best_match = results[0]
                match_score = best_match.get("score", 0)
                
                # --- SPAWN THRESHOLD ---
                # If score is below threshold, the match isn't good enough
                SPAWN_THRESHOLD = 0.60  # Lowered for more aggressive spawning
                
                if match_score >= SPAWN_THRESHOLD:
                    subtask["matched_agent"] = best_match
                    subtask["match_type"] = "semantic"
                    subtask["match_score"] = match_score
                else:
                    # Score too low - check if this is truly a novel domain
                    is_novel = self._detect_novelty(subtask, best_match)
                    
                    if is_novel:
                        subtask["matched_agent"] = None
                        subtask["match_type"] = "none"
                        subtask["needs_spawn"] = True
                        subtask["novelty_reason"] = "Domain expertise mismatch"
                    else:
                        # Use the match anyway (close enough)
                        subtask["matched_agent"] = best_match
                        subtask["match_type"] = "semantic_low"
                        subtask["match_score"] = match_score
            else:
                # No match found at all - definitely spawn
                subtask["matched_agent"] = None
                subtask["match_type"] = "none"
                subtask["needs_spawn"] = True
        
        # Trigger Auto-Spawning for missing capabilities
        plan = self._handle_spawning(plan)

        # Update activated_agents list with actual matched names (including newly spawned)
        matched_names = []
        for st in plan.get("subtasks", []):
            if st.get("matched_agent"):
                matched_names.append(st["matched_agent"]["name"])
        plan["activated_agents"] = list(set(matched_names))
        
        return plan
    
    def _detect_novelty(self, subtask: Dict, best_match: Dict) -> bool:
        """
        Use LLM to determine if the task requires truly novel domain expertise.
        
        Returns True if we should spawn a new specialist agent.
        """
        task_desc = subtask.get("description", "")
        agent_name = best_match.get("name", "")
        agent_role = best_match.get("role", "")
        agent_desc = best_match.get("description", "")
        
        prompt = f"""Decide if this task requires a SPECIALIST that doesn't exist yet.

TASK: {task_desc}

BEST AVAILABLE AGENT:
- Name: {agent_name}
- Role: {agent_role}
- Description: {agent_desc}

Question: Does this agent have the domain expertise to handle this task?
If the task is about a specific domain (chess, medicine, law, etc.) and the agent is generic, answer NO.
If the agent's role reasonably covers the task, answer YES.

Respond with ONLY "YES" or "NO"."""

        try:
            response = self.llm.generate(prompt, temperature=0.1)
            answer = response.strip().upper()
            
            # If NO, the domain is novel
            return "NO" in answer
            
        except Exception as e:
            print(f"Novelty detection error: {e}")
            return False  # Default to using existing agent

    def _handle_spawning(self, plan: Dict) -> Dict:
        """Check for unassigned tasks and spawn new agents if needed."""
        for subtask in plan.get("subtasks", []):
            if subtask.get("needs_spawn", False):
                # GENERATE NEW AGENT with descriptive name
                task_desc = subtask.get('description', 'General Task')
                print(f"🆕 Spawning new agent for: {task_desc[:50]}...")
                
                # Generate descriptive name from task (first 3-4 significant words)
                words = [w for w in task_desc.split() if len(w) > 3][:4]
                name_base = "_".join([w.capitalize() for w in words]) if words else "Specialist"
                name = f"{name_base}_{subtask['id']}"
                
                # Determine role from task keywords
                task_lower = task_desc.lower()
                if any(k in task_lower for k in ["research", "find", "search"]):
                    role = "Researcher"
                elif any(k in task_lower for k in ["write", "document", "create"]):
                    role = "Writer"
                elif any(k in task_lower for k in ["code", "develop", "build"]):
                    role = "Developer"
                elif any(k in task_lower for k in ["analyze", "review", "assess"]):
                    role = "Analyst"
                else:
                    role = "Specialist"
                
                prompt = f"""You are a {role} agent specialized in: {task_desc}

Your primary responsibility is to complete this specific task with expertise and precision.
Think step by step, provide actionable insights, and deliver high-quality results."""
                
                # 2. Spawn
                try:
                    new_id = self.spawn_agent(name, role, desc, prompt)
                    
                    # 3. Assign to subtask
                    new_agent = db.find_agent_by_name(name) # Re-fetch full doc by name
                    subtask["matched_agent"] = new_agent
                    subtask["match_type"] = "spawned"
                    subtask["needs_spawn"] = False
                    
                    # Add notification for UI
                    plan.setdefault("notes", []).append(f"🆕 Automatically spawned agent '{name}' for task: {desc}")
                    
                except Exception as e:
                    print(f"❌ Failed to spawn agent: {e}")
                    
        return plan
    
    def spawn_agent(
        self,
        name: str,
        role: str,
        description: str,
        system_prompt: str,
        tools: List[str] = None
    ) -> str:
        """
        Dynamically spawn a new agent when no existing match is found.
        
        Args:
            name: New agent name
            role: Agent role category
            description: What the agent does
            system_prompt: The agent's instructions
            tools: Available tools
            
        Returns:
            New agent ID
        """
        from ..agents.schema import create_agent_document
        
        # Generate embedding
        embedding = embedding_service.embed_text(system_prompt)
        coord = embedding_service.get_single_3d_coordinate(embedding)
        
        agent_doc = create_agent_document(
            name=name,
            role=role,
            description=description,
            system_prompt=system_prompt,
            tools=tools or [],
            cluster_id="dynamic",
            embedding=embedding,

            coordinates=coord,
            model_id="accounts/fireworks/models/llama-v3p1-70b-instruct"  # Default to 70B
        )
        
        agent_id = db.insert_agent(agent_doc)
        
        # Clear cache to include new agent
        self._agents_cache = None
        
        print(f"🆕 Spawned new agent: {name} (ID: {agent_id})")
        return agent_id


# Singleton instance
planner = MetaPlanner()
