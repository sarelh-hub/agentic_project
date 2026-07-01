from dotenv import load_dotenv

load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable

MAX_ITERATIONS = 10
MODEL = "granite4.1:3b"


@traceable(run_type='tool')
def get_product_price(product: str) -> float:
     """
        Look for the product price in the catalog
     """
     print(f">> Executing get_product_price(product='{product}')")
     
     prices = {
     "laptop":1299.99,
     "headphones":149.95,
     "keyboard": 89.50    
     }
     return prices.get(product, 0)
     
@traceable(run_type='tool')
def apply_discount(price: float, discount_tier:str) -> float:
    """
     Apply discount tier to a price and return the final price.
     Available tiers: bronze, silver, gold
    """
    
    print(f">> Executing apply_discount(price='{price}', discount_tier'{discount_tier}')")
    discount_prencentages = {"bronze":5, "silver":12, "gold": 23}
    discount = discount_prencentages.get(discount_tier, 0)
    return round(price*(1-discount / 100), 2)


# Without @tool, we must MANUALLY define the json schema for each function.
# This is exactly what LangChain's @tool decorator generates automatically
# from the function's type hints and docstring

# -- agent loop --

@traceable(name="LangChain Agent Loop")
def run_agent(question:str ):
    tools = [get_product_price, apply_discount]
    tools_dict = {t.name: t for t in tools}
    
    llm = init_chat_model(f"ollama:{MODEL}", temprature=0)
    llm_with_tools = llm.bind_tools(tools)
    
    messages = [
        SystemMessage(
            content = (
                "You are a helpful shopping assistant"
                "You have access to a product catalog"
                "and a discount tool.\n\n"
                "STRICT RULES - you must follow these exactly:\n\n"
                "1. NEVER guess or assume any product price."
                "You MUST call get_product_price first to get the real price.\n"
                "2. Only call apply_discount AFTER you have received"
                " a price from get_product_price. Pass the exact price "
                "returned by get_product_price - do NOT pass a made-up number. \n"
                "3. NEVER calculate discounts yourself using math. "
                "Always use the apply_discount tool.\n"
                "4. If the user does not specify a discount tier, "
                "ask them which tier to use  do NOT assume one."
            )
        ),
        HumanMessage(content=question),
    ]
    
    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n --- Iteration {iteration} ---")
        
        ai_message = llm_with_tools.invoke(messages)
        messages.append(ai_message)
        tool_calls = ai_message.tool_calls
        
        if not tool_calls:
            print(f"\nFinal Answer: {ai_message.content}")
            return ai_message.content
        
        for tool_call in tool_calls:
                
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_call_id = tool_call["id"]

            selected_tool = tools_dict[tool_name]
            if selected_tool is None:
                raise ValueError(f"Tool '{tool_name}' not found")
            tool_result = selected_tool.invoke(tool_args)

            messages.append(
                ToolMessage(
                    content=str(tool_result),
                    tool_call_id=tool_call_id,
                )
            )

    print("Max iterations reached without final answer.")

if __name__ == "__main__":
    print("Hello LangChain Agent (.bind_tools)!")
    print()
    result = run_agent("What is the price of a laptop after applying a gold discount")
    print(result)
    

