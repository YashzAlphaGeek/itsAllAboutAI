# client.py
from mcp.client.http import HTTPMCPClient

# Connect to MCP server
client = HTTPMCPClient("http://127.0.0.1:8000")

# -------------------- Call Tool --------------------
tool_name = "reverse_text"
result = client.tools.call(tool_name, text="Hello MCP")
print("Reversed:", result)

# -------------------- Call Prompt --------------------
prompt_name = "reverse_prompt"
prompt_text = client.prompts.call(prompt_name, text="Hello MCP")
print("Prompt text:", prompt_text)

# -------------------- Save result to Markdown --------------------
md_content = f"# Reverse String Result\n\n**Prompt:**\n```\n{prompt_text}\n```\n\n**Result:**\n```\n{result}\n```"

with open("reverse_result.md", "w", encoding="utf-8") as f:
    f.write(md_content)

print("Markdown saved as reverse_result.md")
