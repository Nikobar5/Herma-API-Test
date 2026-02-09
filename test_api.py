"""
Herma API Test Suite

Tests the Herma API endpoint in three configurations:
1. OpenAI SDK (non-streaming)
2. OpenAI SDK (streaming)
3. Raw HTTP via requests

Setup:
  1. Copy .env.example to .env
  2. Add your Herma API key (starts with hk-)
  3. pip install -r requirements.txt
  4. python test_api.py
"""

import os
import sys
import json
import time

import requests
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

API_KEY = os.getenv("HERMA_API_KEY")
BASE_URL = "https://herma.up.railway.app/v1"

if not API_KEY or API_KEY == "hk-your-api-key-here":
    print("ERROR: Set your HERMA_API_KEY in .env")
    print("  cp .env.example .env")
    print("  Then edit .env with your real API key")
    sys.exit(1)

TEST_PROMPTS = [
    "What is 2 + 2? Answer in one sentence.",
    "Write a haiku about programming.",
    "Explain what an API is in two sentences.",
]

SEPARATOR = "=" * 60


def test_openai_sdk():
    """Test using the OpenAI Python SDK (non-streaming)."""
    print(f"\n{SEPARATOR}")
    print("TEST 1: OpenAI SDK (non-streaming)")
    print(SEPARATOR)

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    prompt = TEST_PROMPTS[0]
    print(f"\nPrompt: {prompt}")

    start = time.time()
    response = client.chat.completions.create(
        model="herma-auto",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=150,
    )
    elapsed = time.time() - start

    content = response.choices[0].message.content
    model = response.model
    usage = response.usage

    print(f"Response: {content}")
    print(f"\nModel: {model}")
    print(f"Tokens: {usage.prompt_tokens} in / {usage.completion_tokens} out")
    print(f"Latency: {elapsed:.2f}s")
    print("PASSED")


def test_openai_sdk_streaming():
    """Test using the OpenAI Python SDK (streaming)."""
    print(f"\n{SEPARATOR}")
    print("TEST 2: OpenAI SDK (streaming)")
    print(SEPARATOR)

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    prompt = TEST_PROMPTS[1]
    print(f"\nPrompt: {prompt}")
    print("Response: ", end="", flush=True)

    start = time.time()
    stream = client.chat.completions.create(
        model="herma-auto",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=150,
        stream=True,
    )

    chunks = 0
    for chunk in stream:
        if chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="", flush=True)
            chunks += 1
    elapsed = time.time() - start

    print(f"\n\nChunks received: {chunks}")
    print(f"Latency: {elapsed:.2f}s")
    print("PASSED")


def test_raw_http():
    """Test using raw HTTP requests."""
    print(f"\n{SEPARATOR}")
    print("TEST 3: Raw HTTP (requests library)")
    print(SEPARATOR)

    prompt = TEST_PROMPTS[2]
    print(f"\nPrompt: {prompt}")

    start = time.time()
    resp = requests.post(
        f"{BASE_URL}/chat/completions",
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": "herma-auto",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 150,
        },
    )
    elapsed = time.time() - start

    print(f"Status: {resp.status_code}")

    if resp.status_code == 200:
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        model = data.get("model", "unknown")
        usage = data.get("usage", {})

        print(f"Response: {content}")
        print(f"\nModel: {model}")
        print(f"Tokens: {usage.get('prompt_tokens', '?')} in / {usage.get('completion_tokens', '?')} out")
        print(f"Latency: {elapsed:.2f}s")
        print("PASSED")
    else:
        print(f"Error: {resp.text}")
        print("FAILED")


if __name__ == "__main__":
    print("Herma API Test Suite")
    print(f"Endpoint: {BASE_URL}")
    print(f"API Key: {API_KEY[:6]}...{API_KEY[-4:]}")

    passed = 0
    failed = 0

    for test_fn in [test_openai_sdk, test_openai_sdk_streaming, test_raw_http]:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"\nFAILED: {e}")
            failed += 1

    print(f"\n{SEPARATOR}")
    print(f"Results: {passed} passed, {failed} failed")
    print(SEPARATOR)
