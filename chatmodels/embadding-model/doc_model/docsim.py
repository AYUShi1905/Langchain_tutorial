from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", dimentions = 300)

document = [
    "Rahul is a professional cricket player who trains daily and plays national matches.",
    "Anita works as a software engineer and enjoys building web and mobile applications.",
    "Suresh is a fitness trainer who helps people improve strength and overall health.",
    "Priya is a graphic designer who creates logos, posters, and digital illustrations.",
    "Aman is a music enthusiast who plays the guitar and composes original songs."
]

query = "fitness trainer"

doc_embadding = embeddings.embed_documents(document)
query_embadding = embeddings.embed_query(query)

scores = cosine_similarity([query_embadding],doc_embadding)[0]

index, score = (sorted(list(enumerate(scores)),key = lambda x:x[1])[-1])

print(document[index])
print("similarity score is: ",score)