from src.executor import executor_node

state = {
    "code": "print('Executor test:', 2 + 2)",
    "df": None,
    "attempts": 0
}

result = executor_node(state)

print("RESULT:")
print(result)