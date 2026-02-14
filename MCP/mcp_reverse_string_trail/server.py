# server.py
from mcp.server.fastmcp import FastMCP

# Create FastMCP server
mcp_server = FastMCP("Reverse String Server", json_response=True)

# -------------------- Tool --------------------
@mcp_server.tool()
def reverse_text(text: str) -> str:
    """Reverse a string"""
    return text[::-1]

# -------------------- Prompt --------------------
@mcp_server.prompt()
def reverse_prompt(text: str) -> str:
    """Generate a prompt for reversing a string"""
    return f"Reverse this string: '{text}'"

# -------------------- Optional: Browser Test Route --------------------
# Access http://127.0.0.1:8000/ to check server is running
app = mcp_server.app  # FastAPI app inside FastMCP
from fastapi import FastAPI

@app.get("/")
def home():
    return {"message": "MCP server is running"}

# -------------------- Run the server --------------------
if __name__ == "__main__":
    mcp_server.run(transport="streamable-http")  # Run HTTP server automatically
