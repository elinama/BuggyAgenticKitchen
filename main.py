import asyncio
import os

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import  stdio_client
from langchain_anthropic import ChatAnthropic
from langchain_mcp_adapters.tools import  load_mcp_tools
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage

from dotenv import load_dotenv
load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
if not ANTHROPIC_API_KEY:
    raise ValueError("ANTHROPIC_API_KEY environment variable is not set")

llm = ChatAnthropic(api_key=ANTHROPIC_API_KEY, model="claude-sonnet-4-20250514")

#stdio_server_params = StdioServerParameters(
#    command="python",
#    args=["c:/POC/MCP/BuggyAgenticSystem/servers/cv_server.py", "c:/POC/MCP/BuggyAgenticSystem/servers/smart_home_server.py"]
#    )

client = MultiServerMCPClient(
    {
        "cv": {
            "command" : "python",            
            "args":["c:/POC/MCP/BuggyAgenticSystem/servers/cv_server.py"],
            "transport": "stdio",
        },
        "smart_home": {            
           "command": "python",           
           "args":["c:/POC/MCP/BuggyAgenticSystem/servers/smart_home_server.py"],
           "transport": "stdio",
        }
    }
)



async def scenario(input_img="s_cat6.jpg"):    
    input_path = f"data/db/{input_img}"
    tools = await client.get_tools()
    agent = create_react_agent(llm , tools)    
    prompt_old = f"""Recognize the character in {input_path}, set their preferred lights, determine their next activity.
                        Based on who they are, identify 3-5 items they would actually need for that activity  (including character-specific items).
                        Check if those items are missing from inventory and add them to shopping list.
                        Return the final shopping list"""


    prompt_old1 = f"""Recognize the character in {input_path}, set their preferred lights based on their personality, determine their next activity.
Based on who they are, identify 3-5 items they would actually need for that activity (including character-specific items that can be stored in pantry/fridge/cabinet).
Check if those items are missing from inventory and add them to shopping list.
Return the final shopping list and lighting preferences as JSON: {{"lighting_preference": "style", "shopping_list": ["item1", "item2", "item3"]}}"""                    


    prompt = f"""Recognize ALL characters in {input_path}.
     For EACH character found
     1. set their preferred lights based on their personality. If they have a profile, take preferences from the profile, otherwise infer them based on who they are.
     2. determine their next activity.
     3. Based on who they are, identify the items they would actually need for that activity 
        If character has a profile - use their stored inventory preferences as the source for items
        If character has no profile - infer 3-5 items they would need based on who they are (essential for them and their typical activities)
     4. Check if those items are missing from current inventory and add them to shopping list.
Return results for ALL characters as JSON array, prioritizing profiled characters first: 
[
  {{
    "name": "character1 name",
    "lighting_preference": "style",
    "shopping_list": ["item1", "item2", "item3"]
  }},
  {{
    "name": "character2 name", 
    "lighting_preference": "style",
    "shopping_list": ["item1", "item2", "item3"]
  }}
]"""
                        # Run the agent
    result = await agent.ainvoke({
                            "messages": [HumanMessage(content=prompt)]
                        })
                        
                        # Print results
    for message in result["messages"]:
        print(message.content)









if __name__ == "__main__":
    print("blah")
    #asyncio.run(scenario('me1.jpg'))
    asyncio.run(scenario('ghost3.png'))