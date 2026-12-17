import streamlit as st
from dotenv import load_dotenv
load_dotenv()

import os, uuid, cohere, pymupdf, hashlib, tempfile
from qdrant_client import QdrantClient, models
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_cohere import CohereEmbeddings
from langchain_openai import ChatOpenAI

QDRANT_URL = "http://localhost:6333"
COLLECTION = "hyb_RAG"
EMBED_MODEL = "embed-v4.0"
DIM = 1536
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

embeddings = CohereEmbeddings(model=EMBED_MODEL, cohere_api_key=os.getenv("COHERE_API_KEY"))
qdr = QdrantClient(url=QDRANT_URL)
llm = ChatOpenAI(
    model="deepseek/deepseek-v4.1-flash-1017-free",
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("OPENAI_API_KEY")
)


def create_collection_if_not_exists(collection_name):
    if not qdr.collection_exists(collection_name):
        qdr.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": models.VectorParams(size=DIM, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={
                "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)
            }
        )


def ingest_pdf(file_path, collection_name):
    loader = PyMuPDFLoader(file_path=file_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(docs)

    texts = []
    for chunk in chunks:
        texts.append(chunk.page_content)

    vectors = embeddings.embed_documents(texts)

    points = []
    for i, vector in enumerate(vectors):
        payload = {**chunks[i].metadata, "text": texts[i]}
        point = models.PointStruct(
            id=i,
            vector={
                "dense": vector,
                "bm25": models.Document(text=texts[i], model="Qdrant/bm25")
            },
            payload=payload
        )
        points.append(point)

    qdr.upsert(collection_name=collection_name, points=points)


create_collection_if_not_exists(COLLECTION)
if qdr.count(COLLECTION).count == 0:
    ingest_pdf("../RAG/data/hyb_Rag.pdf", COLLECTION)


def hybrid_search(query, k=5, collection_name=COLLECTION):
    q_vec = embeddings.embed_query(query)
    records = qdr.query_points(
        collection_name=collection_name,
        prefetch=[
            models.Prefetch(
                query=q_vec,
                using="dense",
                limit=20
            ),
            models.Prefetch(
                query=models.Document(text=query, model="Qdrant/bm25"),
                using="bm25",
                limit=20
            )
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=k,
        with_payload=True
    )
    return records.points


st.title("Hybrid RAG")

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
collection_name = COLLECTION

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    collection_name = f"upload_{hashlib.md5(file_bytes).hexdigest()[:8]}"

    if not qdr.collection_exists(collection_name):
        with st.spinner("Processing PDF..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(file_bytes)
                tmp_path = tmp.name
            create_collection_if_not_exists(collection_name)
            ingest_pdf(tmp_path, collection_name)
            os.remove(tmp_path)

query = st.text_input("Ask a question")

if st.button("Ask") and query:
    with st.spinner("Processing..."):
        chunks = hybrid_search(query, collection_name=collection_name)

        context = ""
        for chunk in chunks:
            context += chunk.payload.get("text") + "\n"

        prompt = f"""
    You are a helpful RAG ASSISTANT answer the given query fom the following context.
    Always answer from the context given if context is insuffiecient then say so but donot 
    answer other then the information provided by context 


    The question asked : {query},
    The Context : {context}
"""
        res = llm.invoke(prompt)
    st.write(res.content)
