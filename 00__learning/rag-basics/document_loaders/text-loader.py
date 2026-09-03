from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()



data = TextLoader("notes.txt")

docs = data.load()

template = ChatPromptTemplate.from_messages(
    [("system", "You are an AI that summarizes text docs."), ("user", "{input}")]
)

model = ChatMistralAI(model_name="mistral-small-2603")

prompt = template.format_prompt(input=docs[0].page_content)
result = model.invoke(prompt)

print(result.content)

# print(docs[0])