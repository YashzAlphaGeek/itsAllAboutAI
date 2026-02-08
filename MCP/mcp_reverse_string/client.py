import requests

SERVER_URL = "http://127.0.0.1:8000/reverse"

def send_text(text: str):
    response = requests.post(SERVER_URL, json={"text": text})
    data = response.json()
    print("Prompt sent:", data["prompt"])
    print("Result:", data["result"])

if __name__ == "__main__":
    send_text("Hello MCP")
