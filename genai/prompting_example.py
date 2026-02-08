def run_prompting_basics():
    """Minimal demo of prompting basics without requiring an LLM API."""
    prompt = "Summarize the benefits of machine learning in 2 sentences"
    # For demonstration: return a deterministic response
    response = {
        'prompt': prompt,
        'response': 'Machine learning enables systems to learn from data and improve over time. It powers recommendation systems, image recognition, and many modern AI applications.'
    }
    return response


if __name__ == '__main__':
    result = run_prompting_basics()
    print('Prompt:', result['prompt'])
    print('Response:', result['response'])
