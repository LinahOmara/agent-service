from dotenv import load_dotenv
from tools import calculator
from embedding import search_policies
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from schema import AgentAnswer

load_dotenv()

question = input("Question: ")



# local_model_small = init_chat_model(model="ollama:llama3.2", name="small_ollama_local_model")
# response_small = local_model_small.stream("Hello, how are you from our workshop?").content
# print("Response from small model:", response_small)

# local_model_big = init_chat_model(model="ollama:gpt-oss:20b", name="big_ollama_local_model")
# response_big = local_model_big.stream("Hello, how are you from our workshop?").content
# print("Response from big model:", response_big)

# remote_model = init_chat_model(model="openai:gpt-6.1-sol", name="remote_openai_model")
# response_remote = remote_model.invoke("Hello, how are you from our workshop?").content
# print("Response from remote model:", response_remote)

# just binding, but the tool output isnt used by the LLm - to do so we need a loop or agent (check next step)
# local_model_big = init_chat_model(model="ollama:gpt-oss:20b", name="big_ollama_local_model").bind_tools([calculator])
# response_big = local_model_big.invoke("What's 234 + 2?").content
# print("Response from big model:", response_big)

# Initialize the local model and bind the calculator tool Then define agent to use the tool output
local_model_big = init_chat_model(model="ollama:gpt-oss:20b", name="ollama-big")

agent = create_agent(# takes decision to use agent or not based on the input query and uses the appropriate tool if needed
    model=local_model_big,
    tools=[calculator, search_policies],
    # system_prompt=(
    #     "Answer using the search_policies tool for policy questions and the calculator tool for math. "
    #     "Call each tool with a single plain string argument."
    # ),
    response_format=AgentAnswer,
)

response_big = agent.invoke(
    {
        "messages": [
            {
                "role": "user", #system: means this is a msg to the agent
                  "content": question
            }],
        "name": "agentFlow"
    }
)

answer = response_big["structured_response"]
print("Answer:", answer.answer)
for source in answer.sources:
    print(f"Source: {source.title}" + (f" ({source.url})" if source.url else ""))
