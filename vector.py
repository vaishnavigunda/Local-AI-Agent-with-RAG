from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd

# Load your CSV
df = pd.read_csv("attendance (1).csv")

embeddings = OllamaEmbeddings(model="mxbai-embed-large")

db_location = "./chrome_langchain_db"
add_documents = not os.path.exists(db_location)

if add_documents:
    documents = []
    ids = []

    for i, row in df.iterrows():
        # Construct meaningful text for embeddings
        page_content = (
            f"Roll No: {row['Roll_no']}, "
            f"Subjects: {row['Subject1']} ({row['S1']}), "
            f"{row['Subject2']} ({row['S2']}), "
            f"{row['Subject3']} ({row['S3']}), "
            f"Attendance: {row['Attendance']}%"
        )

        document = Document(
            page_content=page_content,
            metadata={
                "Roll_no": row["Roll_no"],
                "Attendance": row["Attendance"]
            },
            id=str(i)
        )
        ids.append(str(i))
        documents.append(document)

vector_store = Chroma(
    collection_name="Attendance",
    persist_directory=db_location,
    embedding_function=embeddings
)

if add_documents:
    vector_store.add_documents(documents=documents, ids=ids)

retriever = vector_store.as_retriever(
    search_kwargs={"k": 5}
)
