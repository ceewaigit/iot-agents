# Cerebras Setup Guide

## Getting API Keys

1. Visit [Cerebras Cloud](https://cloud.cerebras.ai/)
2. Create an account or sign in
3. Navigate to API Keys section
4. Generate a new API key (starts with `csk-`)

## Available Models

The system automatically cycles through these models when rate limited:

| Model | Precision | Description |
|-------|-----------|-------------|
| `llama-3.3-70b` | FP16 | Latest Llama 3.3 70B - recommended starting model |
| `qwen-3-32b` | FP16 | Qwen 3 32B - good balance of speed and quality |
| `llama3.1-8b` | FP16 | Llama 3.1 8B - faster, lower cost |
| `gpt-oss-120b` | FP16/FP8 | GPT OSS 120B - large model |
| `qwen-3-235b-a22b-instruct-2507` | FP16/FP8 | Qwen 3 235B - very large |
| `zai-glm-4.7` | - | Alternative model |

## Configuration

Set these environment variables in your `.env` file:

```bash
LLM_PROVIDER=cerebras
LLM_MODEL=llama-3.3-70b
CEREBRAS_API_KEY=csk-your-api-key-here
```

## Smart Rate Limit Handling

The system uses a two-level rotation strategy to maximize availability:

### 1. API Key Rotation (Inner Loop)
Configure multiple API keys to rotate through when rate limited:

```bash
CEREBRAS_API_KEY=csk-first-key
CEREBRAS_API_KEY_2=csk-second-key
CEREBRAS_API_KEY_3=csk-third-key
CEREBRAS_API_KEY_4=csk-fourth-key
```

Keys are used in round-robin order. When a key hits rate limit, it's marked as exhausted for 60 seconds and the next key is tried.

### 2. Model Rotation (Outer Loop)
When ALL keys are exhausted for the current model, the system automatically switches to the next model:

```
llama-3.3-70b → qwen-3-32b → llama3.1-8b → gpt-oss-120b → qwen-3-235b → zai-glm-4.7
```

Each model gets a fresh attempt with all API keys before moving to the next.

### 3. Fallback Providers
If all Cerebras models are exhausted, the system falls back to other configured providers (e.g., Gemini):

```bash
GEMINI_API_KEY=your-gemini-key  # Used as fallback when Cerebras exhausted
```

## How It Works

1. Request comes in → Try current model with API key 1
2. Rate limited? → Mark key 1 exhausted, try key 2
3. All keys exhausted? → Mark model exhausted, switch to next model
4. All models exhausted? → Try Gemini fallback
5. After 60 seconds, exhausted keys/models recover and can be used again

This ensures maximum utilization of all available Cerebras models and API keys.
