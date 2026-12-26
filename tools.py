
from langchain.tools import tool


@tool
def calculator(experssion: str) -> str:
    """
    A simple calculator function that evaluates a mathematical expression.
    """
    try:
        result = eval(experssion)
        return str(result)
    except Exception as e:
        return f"Error: {e}"