"""
Fireworks AI Client - Using raw requests for reliability.
"""

import os
import json
import requests
from ..config import config


class FireworksClient:
    def __init__(self, api_key: str = None):
        self.api_key = api_key or config.FIREWORKS_API_KEY
        self.base_url = "https://api.fireworks.ai/inference/v1/chat/completions"
        
        if not self.api_key:
            print("⚠️ FIREWORKS_API_KEY not found.")

    def generate(
        self,
        prompt: str,
        system_prompt: str = "You are a helpful AI assistant.",
        model: str = "accounts/fireworks/models/deepseek-v3p2",
        temperature: float = 0.6,
        max_tokens: int = 2048
    ) -> str:
        """
        Generate text using Fireworks API with requests.
        """
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        
        payload = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ]
        }
        
        try:
            response = requests.post(
                self.base_url,
                headers=headers,
                data=json.dumps(payload),
                timeout=60
            )
            
            if response.status_code == 200:
                data = response.json()
                return data["choices"][0]["message"]["content"]
            else:
                print(f"❌ Fireworks Error {response.status_code}: {response.text[:200]}")
                return f"Error: {response.status_code}"
                
        except Exception as e:
            print(f"❌ Fireworks Request Error: {e}")
            return f"Error: {e}"


    def generate_vision(
        self,
        prompt: str,
        image_base64: str,
        system_prompt: str = "You are a helpful AI assistant with vision capabilities.",
        model: str = "accounts/fireworks/models/llama-v3p2-11b-vision-instruct",
        temperature: float = 0.6,
        max_tokens: int = 1024
    ) -> str:
        """
        Generate text from image+text using Fireworks Vision API.
        """
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        
        payload = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"{system_prompt}\n\n{prompt}"},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_base64}"
                            }
                        }
                    ]
                }
            ]
        }
        
        try:
            response = requests.post(
                self.base_url,
                headers=headers,
                data=json.dumps(payload),
                timeout=60
            )
            
            if response.status_code == 200:
                data = response.json()
                return data["choices"][0]["message"]["content"]
            else:
                print(f"❌ Fireworks Vision Error {response.status_code}: {response.text[:200]}")
                return f"Error: {response.status_code} - {response.text[:100]}"
                
        except Exception as e:
            print(f"❌ Fireworks Request Error: {e}")
            return f"Error: {e}"


# Singleton instance
fireworks_client = FireworksClient()
