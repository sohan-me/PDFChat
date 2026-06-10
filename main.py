import chromadb, uuid
from datetime import datetime
from schemas import DummyResponse
from langchain_text_splitters import RecursiveCharacterTextSplitter
from services import extract_pdf_text
from rank_bm25 import BM25Okapi


now = datetime.now()

# Initializing ChromaDB
client = chromadb.PersistentClient()
collection = client.get_or_create_collection(
		name='programming_docs',
		metadata={'description': 'programming languages collection.', 'created_at': str(now)}
	)


# Recursive Splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    separators=["\n\n", "\n", " ", ""]
)


# Load and Chunk docs
def load_and_chunk(pdf_path, skip_pages=22):
	raw_text = extract_pdf_text(pdf_path, skip_pages)
	return splitter.split_text(raw_text)



# Add chunks to collection
def add_chunks(chunks, source):
	for i, chunk in enumerate(chunks):
		collection.add(
				ids=[str(uuid.uuid4())],
				documents=[chunk],
				metadatas=[{'source': source, 'chunk': i, 'created_at': str(now)}]
			)


if collection.count() == 0:
	python_docs = load_and_chunk('datasets/python.pdf')
	javascript_docs = load_and_chunk('datasets/js.pdf')

	add_chunks(python_docs, 'python docs')
	add_chunks(javascript_docs, 'javascript_docs')


data = collection.get()
documents = data.get('documents', [])
if not documents:
	raise ValueError('No documents found in chromadb!')


tokenize_docs = [doc.split() for doc in documents]
bm25 = BM25Okapi(tokenize_docs)


def hybrid_results(prompt, n_results=3):
	vector_query = collection.query(
			query_texts=prompt,
			n_results=n_results
		)
	vector_results = vector_query['documents'][0]

	tokenize_prompt = prompt.split()
	keyword_results = bm25.get_top_n(tokenize_prompt, documents, n=n_results)

	return list(set(vector_results + keyword_results))




prompt = 'What does enumerate does in python loop?'
results = hybrid_results(prompt, n_results=3)

for i, doc in enumerate(results, 1):
	print(f'\n------- Result {i} ----------\n')
	print(doc)


