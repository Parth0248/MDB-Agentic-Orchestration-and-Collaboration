"""
Ollama Client - Local LLM inference via Ollama.

Features:
- Gemma model for fast local reasoning
- JSON structured output
- Streaming support
"""

import json
import re
from typing import Optional, Dict, Any, Generator
import ollama

from ..config import config


class OllamaClient:
    """
    Ollama client for local LLM inference using Gemma.
    
    Provides:
    - Fast local inference
    - Structured JSON output
    - Memory-aware prompting
    """
    
    def __init__(
        self,
        model: str = None,
        base_url: str = None
    ):
        self.base_url = base_url or config.OLLAMA_BASE_URL
        self._client = ollama.Client(host=self.base_url)
        
        # Determine model to use
        requested_model = model or config.OLLAMA_MODEL
        self.model = self._resolve_model(requested_model)
        
    def _resolve_model(self, requested: str) -> str:
        """Find best available model, fallback to auto-discovery if needed."""
        try:
            available = [m['model'] for m in self._client.list().get('models', [])]
            
            # 1. Exact match
            if requested in available:
                print(f"✅ Using configured model: {requested}")
                return requested
            
            # 2. Match without tag (e.g. 'gemma' matches 'gemma:2b')
            base_name = requested.split(':')[0]
            for m in available:
                if m.startswith(base_name):
                    print(f"⚠️ Model '{requested}' not found. Using '{m}' instead.")
                    return m
            
            # 3. Preference list fallback
            preferences = ['gemma', 'llama3', 'mistral', 'llama2']
            for pref in preferences:
                for m in available:
                    if pref in m:
                        print(f"⚠️ configured '{requested}' missing. Auto-selected: '{m}'")
                        return m
            
            # 4. Last resort: first available
            if available:
                print(f"⚠️ First available model selected: {available[0]}")
                return available[0]
                
            raise ValueError("No models found in Ollama. Run `ollama pull gemma2`")
            
        except Exception as e:
            print(f"❌ Model discovery failed: {e}. Defaulting to {requested}")
            return requested
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024
    ) -> str:
        """
        Generate text using Gemma via Ollama.
        
        Args:
            prompt: User prompt
            system_prompt: Optional system prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            
        Returns:
            Generated text
        """
        messages = []
        
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        messages.append({"role": "user", "content": prompt})
        
        response = self._client.chat(
            model=self.model,
            messages=messages,
            options={
                "temperature": temperature,
                "num_predict": max_tokens
            }
        )
        
        return response["message"]["content"]
    
    def generate_json(
        self,
        prompt: str,
        schema_description: str = "",
        system_prompt: Optional[str] = None,
        temperature: float = 0.3
    ) -> Dict:
        """
        Generate structured JSON output.
        
        Args:
            prompt: User prompt
            schema_description: Description of expected JSON structure
            system_prompt: Optional system prompt
            temperature: Lower for more deterministic output
            
        Returns:
            Parsed JSON dict
        """
        json_system = system_prompt or ""
        json_system += f"""

You MUST respond with valid JSON only. No other text.
{schema_description}
"""
        
        response = self.generate(
            prompt=prompt,
            system_prompt=json_system,
            temperature=temperature
        )
        
        # Extract JSON from response
        return self._extract_json(response)
    
    def _extract_json(self, text: str) -> Dict:
        """Extract JSON from text, handling markdown code blocks."""
        # Try to find JSON in code blocks
        json_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', text)
        if json_match:
            text = json_match.group(1)
        
        # Try to find raw JSON
        json_match = re.search(r'\{[\s\S]*\}', text)
        if json_match:
            text = json_match.group(0)
        
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"raw_response": text, "error": "Failed to parse JSON"}
    
    def stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None
    ) -> Generator[str, None, None]:
        """
        Stream generated text token by token.
        
        Yields:
            Generated text chunks
        """
        messages = []
        
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        messages.append({"role": "user", "content": prompt})
        
        stream = self._client.chat(
            model=self.model,
            messages=messages,
            stream=True
        )
        
        for chunk in stream:
            if "message" in chunk and "content" in chunk["message"]:
                yield chunk["message"]["content"]
    
    def check_available(self) -> bool:
        """Check if Ollama and the model are available."""
        try:
            models = self._client.list()
            model_names = [m["name"] for m in models.get("models", [])]
            
            # Check if our model is available
            if any(self.model in name for name in model_names):
                return True
            
            print(f"⚠️ Model '{self.model}' not found. Available: {model_names}")
            return False
        except Exception as e:
            print(f"❌ Ollama not available: {e}")
            return False
    
    def pull_model(self) -> bool:
        """Pull the model if not available."""
        try:
            print(f"📥 Pulling model '{self.model}'...")
            self._client.pull(self.model)
            print(f"✅ Model '{self.model}' ready")
            return True
        except Exception as e:
            print(f"❌ Failed to pull model: {e}")
            return False


# Singleton instance
ollama_client = OllamaClient()
