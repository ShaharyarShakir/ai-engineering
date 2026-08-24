from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI

load_dotenv()  

model = ChatMistralAI(model_name="mistral-small-2603")

result = model.invoke("What is the capital of France? ")

print(result.content)