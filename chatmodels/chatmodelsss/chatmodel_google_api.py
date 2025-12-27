import os
from langchain.chat_models import init_chat_model

os.environ["GOOGLE_API_KEY"] = "AIzaSyDlpNHcxi2LRaMaODMtAP5mvbTHxd4jOLk"

model = init_chat_model("google_genai:gemini-2.5-flash-lite")

response = model.invoke("What is capital of gujarat state?")

print(response.content)