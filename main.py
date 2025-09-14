from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

# Load the LLM
model = OllamaLLM(model="gemma3:1b")

# Better prompt
template = """
You are an expert in answering questions about student attendance.

Here are some relevant records:
{context}

Here is the question to answer:
{question}
"""
prompt = ChatPromptTemplate.from_template(template)

# Build the chain
chain = prompt | model

# Interactive Q&A loop
while True:
    print("\n\n-------------------------------")
    question = input("Ask your question (q to quit): ")
    print("\n\n")
    if question.lower() == "q":
        break

    # Retrieve docs
    docs = retriever.invoke(question)

    # Join their text into one context string
    context = "\n".join([doc.page_content for doc in docs])

    # Run the chain
    result = chain.invoke({"context": context, "question": question})
    print(result)
