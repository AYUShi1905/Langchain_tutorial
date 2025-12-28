import os
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
# import re

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id = "HuggingFaceTB/SmolLM3-3B",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

chat_history =[]

while True:
    user_ip = input("You : ")

    chat_history.append(user_ip)

    if user_ip == 'exit':
        break

    result = model.invoke(chat_history)
    chat_history.append(result.content)
    print("AI : " ,result.content)

#   result = model.invoke(chat_history)
    
#   # Remove the thinking part (anything between <think> and </think>)
#   response = result.content
#   response = re.sub(r'<think>.*?</think>', '', response)

#   chat_history.append(response)
#   print("AI : " ,response.strip())  # `.strip()` to remove any leading/trailing spaces


print(chat_history)



# comneted code is used to remove unnecessary part of th ai response but still need to be fixed