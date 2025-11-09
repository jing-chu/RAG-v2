import re

def clean_json_output(text: str) -> str:
    """Strip Markdown fences and extract the first valid {...} JSON block."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.MULTILINE)
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise ValueError("No JSON object found in model output.")
    return match.group(0)