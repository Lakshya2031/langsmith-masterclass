import json
import os

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
import requests
from langchain_community.tools import DuckDuckGoSearchRun
from dotenv import load_dotenv

try:
    from langchain_classic.agents import AgentExecutor, create_react_agent
except ImportError:
    from langchain.agents import AgentExecutor, create_react_agent

load_dotenv()

search_tool = DuckDuckGoSearchRun()

@tool
def get_weather_data(city: str) -> str:
  """
  This function fetches the current weather data for a given city
  """
  api_key = os.getenv("WEATHERSTACK_API_KEY")
  if not api_key:
    raise ValueError("Set WEATHERSTACK_API_KEY in your .env file to use the weather tool.")

  response = requests.get(
      "https://api.weatherstack.com/current",
      params={"access_key": api_key, "query": city},
      timeout=30,
  )
  response.raise_for_status()

  return json.dumps(response.json())

llm = ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite')

# Step 2: Define the ReAct prompt locally instead of pulling a public Hub prompt.
prompt = PromptTemplate.from_template(
    """Answer the following questions as best you can. You have access to these tools:
{tools}

Use this format:
Question: the question to answer
Thought: what to do next
Action: one of [{tool_names}]
Action Input: the input for the action
Observation: the result of the action
... (repeat Thought/Action/Action Input/Observation as needed)
Thought: I now know the final answer
Final Answer: the answer to the original question

Begin!
Question: {input}
Thought:{agent_scratchpad}"""
)

# Step 3: Create the ReAct agent manually with the local prompt
agent = create_react_agent(
    llm=llm,
    tools=[search_tool, get_weather_data],
    prompt=prompt
)

# Step 4: Wrap it with AgentExecutor
agent_executor = AgentExecutor(
    agent=agent,
    tools=[search_tool, get_weather_data],
    verbose=True,
    max_iterations=5
)

# What is the release date of Dhadak 2?
# What is the current temp of gurgaon
# Identify the birthplace city of Kalpana Chawla (search) and give its current temperature.

# Step 5: Invoke
response = agent_executor.invoke({"input": "Identify the birthplace city of Kalpana Chawla"})
print(response)

print(response['output'])