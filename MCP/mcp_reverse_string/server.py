from fastapi import FastAPI, Request
from resource import StringResource
from tool import ReverseTool
from prompt_template import ReversePromptTemplate

app = FastAPI()

tool = ReverseTool()
prompt_template = ReversePromptTemplate()

@app.post("/reverse")
async def reverse_string(request: Request):
    data = await request.json()
    text = data.get("text", "")

    # Create Resource
    resource = StringResource(text)

    # Format Prompt
    prompt = prompt_template.format(resource)

    # Reverse text
    resource.output_text = tool.reverse(resource.input_text)

    return {
        "prompt": prompt,
        "result": resource.output_text
    }
