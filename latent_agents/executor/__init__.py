"""
Executor Package - Agent Runtime

Uses LangGraph for proper agentic execution with tools and delegation.
"""

from .langgraph_executor import LangGraphExecutor, langgraph_executor, execute_plan

# Expose the main executor
executor = langgraph_executor

__all__ = ["LangGraphExecutor", "langgraph_executor", "executor", "execute_plan"]
