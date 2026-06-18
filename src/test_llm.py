from src.llm import call_deepseek, call_qwen_coder, call_qwen_reviewer

print(call_deepseek("Say hello in one sentence"))
print(call_qwen_coder("Write python function add a+b"))
print(call_qwen_reviewer("2+2=4? APPROVE or REJECT"))