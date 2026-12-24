import os
from dotenv import load_dotenv
from langsmith import Client

load_dotenv(override=True)

print("Endpoint:", os.getenv("LANGSMITH_ENDPOINT"))
print("Tracing:", os.getenv("LANGSMITH_TRACING"))
print("Key prefix:", os.getenv("LANGSMITH_API_KEY", "")[:9])

client = Client()

try:
    projects = list(client.list_projects(limit=3))
    print("LangSmith authentication successful!")
    print([p.name for p in projects])
except Exception as e:
    print("LangSmith error:", repr(e))