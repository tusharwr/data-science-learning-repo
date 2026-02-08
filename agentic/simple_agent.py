def run_simple_agent():
    """Minimal demo of an agent-like flow for recruiters to run quickly.

    This script is intentionally simple: it shows prompt construction and a
    deterministic 'response' to demonstrate orchestration logic without
    requiring external LLM APIs.
    """
    prompt = "Extract intents from the following transcript: 'User: My app crashes when I click Export.'"
    # naive rule-based extraction (learning example)
    if 'crash' in prompt or 'crashes' in prompt:
        intents = ['bug_report']
    else:
        intents = ['unknown']
    return {'prompt': prompt, 'intents': intents}


if __name__ == '__main__':
    out = run_simple_agent()
    print('Prompt:', out['prompt'])
    print('Extracted intents:', out['intents'])
