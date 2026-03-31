import logging
import mimetypes
import os
import re
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from typing import Optional, List

import fitz  # PyMuPDF for PDF reading
from PIL import Image
from langchain_chroma import Chroma
from langchain_community.vectorstores.utils import filter_complex_metadata
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from intelligence.utils import blue_bar, pdf_to_text_via_ocr, image_description_to_text, run_analyze_image, \
	run_categorize_image, DocumentCategoryResult, _convert_pdf_to_images, ocr_image, process_document, \
	remove_corrected_text_header, chunk_text, estimate_tokens
# from llama_index.embeddings.huggingface import HuggingFaceEmbedding

CHUNK_SIZE = 512
OVERLAP_SIZE = 64
# https://ollama.com/blog/embedding-models
# embedding_function = CustomOllamaEmbeddings(
# 	model='llama3.2', base_url="http://localhost:11434"
# )
# embedding_function = HuggingFaceEmbedding(
# 	model_name="BAAI/bge-large-en-v1.5",
# 	trust_remote_code=True
# )
embedding_function = OllamaEmbeddings(
	base_url="http://127.0.0.1:11434",
	model='mxbai-embed-large',
	num_ctx=CHUNK_SIZE,
)

def upload_document(doc: Document, project_id: int):
	"""Upload and index a document into the specified category."""

	# split document into chunks for indexing
	text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
		chunk_size=CHUNK_SIZE, chunk_overlap=OVERLAP_SIZE
	)
	doc_splits = filter_complex_metadata(text_splitter.split_documents([doc]))
	print(f'💬 DEBUG: Split into {len(doc_splits):,} chunks.')

	table_name = f'project_{project_id}'
	vector_store = Chroma(
		collection_name=table_name,
		embedding_function=embedding_function,
		persist_directory=".",
	)

	for doc_split in blue_bar(doc_splits, len(doc_splits), desc='Indexing Chunks'):
		# DEBUG: Generate embeddings for chunk (for testing)
		# embeddings: List[float] = embedding_function.embed_query(doc_split.page_content)
		# print(embeddings)
		# import ollama
		# response = ollama.embed(model="mxbai-embed-large", input=doc.page_content, truncate=True)
		# print(response)

		vector_store.add_documents([doc_split])

	print(f'💬 DEBUG: Indexed and stored {len(doc_splits):,} chunks into documents.db in project "{project_id}".')

	return

def delete_document(project_id: int, document_id: int) -> bool:
	"""Delete a document from the specified category."""

	table_name = f'project_{project_id}'
	vector_store = Chroma(
		collection_name=table_name,
		embedding_function=embedding_function,
		persist_directory=".",
	)

	vector_store.delete(ids=[str(document_id)])
	print(f'💬 DEBUG: Deleted document with ID "{document_id}" from project "{project_id}".')

	return True

def upload_pdf_document(file_name: str, project_id: int, document_id: int) -> bool:
	"""Upload and index a PDF document into the specified category."""
	# first try to get text layer from PDF
	text = extract_text_from_pdf_text_layer(open(file_name, 'rb').read())
	if not text.strip():
		# if no text layer, fallback to OCR extraction
		text = pdf_to_text_via_ocr(file_name)

	if not text.strip():
		print(f'⚠️ WARNING: No text extracted from PDF document "{file_name}". Skipping upload.')
		return False

	text = extract_text_from_markdown(text.encode('utf-8', errors='ignore'))

	doc: Document = Document(text, metadata={"source": file_name, 'file_type': 'pdf', }, id=document_id)

	upload_document(doc, project_id)
	print(f'💬 DEBUG: Uploaded PDF document "{file_name}" into project "{project_id}".')

	return True

def describe_and_upload_image(file_name: str, project_id: int, document_id: int) -> bool:
	"""Describe and index an image document into the specified category."""

	# analyze image via Ollama to get description
	image_description = run_analyze_image(file_name)
	if image_description is None:
		print(f'⚠️ WARNING: No description extracted from image document "{file_name}". Skipping upload.')
		return False

	print(f'💬 DEBUG: Image description for "{file_name}": {image_description}')
	text = image_description_to_text(image_description)

	if not text.strip():
		print(f'⚠️ WARNING: No text extracted from image document "{file_name}". Skipping upload.')
		return False

	text = extract_text_from_markdown(text.encode('utf-8', errors='ignore'))

	doc: Document = Document(text, metadata={"source": file_name, 'file_type': 'image', }, id=document_id)

	upload_document(doc, project_id)
	print(f'💬 DEBUG: Uploaded image description "{file_name}" into project "{project_id}".')

	return True

def extract_text_from_markdown(md_bytes: bytes) -> str:
	"""Convert Markdown bytes to plain text (basic approach by stripping MD syntax)."""
	text = md_bytes.decode("utf-8", errors="ignore")
	# Remove some common markdown formatting characters for cleaner text
	text = re.sub(r"`+", "", text)            # remove inline/backtick code markers
	text = re.sub(r"#+\s*", "", text)         # remove Markdown headers (leading #)
	text = re.sub(r"\*\*|__|\*|_", "", text)  # remove bold/italic markers
	# (Note: URLs and images will still be in text; further parsing can be added if needed)
	return text

def extract_text_from_pdf_text_layer(pdf_bytes: bytes) -> str:
	"""Extract all text from a PDF file (given as bytes) using PyMuPDF."""
	text = ""
	# Open the PDF from memory (bytes):contentReference[oaicite:8]{index=8}
	doc = fitz.open(stream=pdf_bytes, filetype="pdf")
	try:
		# Iterate through pages and extract text
		for page in doc:
			text += page.get_text("text")  # Extract plain text from each page:contentReference[oaicite:9]{index=9}
	finally:
		doc.close()
	return text

def extract_ocr_text(input_file_path: str) -> Optional[str]:
	max_test_pages = 0
	skip_first_n_pages = 0

	if not os.path.exists(input_file_path):
		logging.warning(f"Input file does not exist: {input_file_path}")
		return None

	mime_type, _ = mimetypes.guess_type(input_file_path)

	if mime_type == 'application/pdf':
		logging.info(f"Processing pdf file: {input_file_path}")
		list_of_scanned_images = _convert_pdf_to_images(input_file_path, max_test_pages, skip_first_n_pages)
	elif mime_type in ['image/jpg', 'image/jpeg', 'image/png']:
		logging.info(f"Processing image file: {input_file_path}")
		image = Image.open(input_file_path)
		list_of_scanned_images = [image]
	else:
		logging.warning(f"Unsupported input file format: {mime_type}")
		return None

	logging.info("Extracting text from converted pages...")
	with ThreadPoolExecutor() as executor:
		list_of_extracted_text_strings = list(executor.map(ocr_image, list_of_scanned_images))
	logging.info("Done extracting text from converted pages.")

	raw_ocr_output = "\n".join(list_of_extracted_text_strings)
	logging.info(f"Raw OCR output length: {len(raw_ocr_output)} characters")

	if raw_ocr_output.strip() == "":
		logging.warning(f"OCR produced: no text for file {input_file_path}")
		return None

	logging.info("Post-Processing document...")
	final_text = process_document(list_of_extracted_text_strings, True, True)

	cleaned_text = remove_corrected_text_header(final_text)

	return cleaned_text[:84000]

def document_retriever(project_id: int, results: int=5) -> VectorStoreRetriever:
	"""Create a retriever for the specified document category."""

	table_name = f'project_{project_id}'
	vector_store = Chroma(
		collection_name=table_name,
		embedding_function=embedding_function,
		persist_directory=".",
	)
	retriever = vector_store.as_retriever(search_kwargs={"k": results})
	print(f'💬 DEBUG: Created retriever for project "{project_id}" with top {results} results.')

	return retriever

class DocumentCategory(Enum):
	# 'Invoice', 'Receipt', 'Document', 'Photo', 'Other'
	RECEIPT = 'receipt'
	INVOICE = 'invoice'
	DOCUMENT = 'document'
	PHOTO = 'photo'
	OTHER = 'other'

def classify_image_document(path: str) -> DocumentCategory:
	image_category: Optional[DocumentCategoryResult] = run_categorize_image(path)

	if image_category is None:
		print(f'⚠️ WARNING: Could not classify document "{path}". Defaulting to OTHER.')
		return DocumentCategory.OTHER

	print(f'💬 DEBUG: Classified document "{path}" as category "{image_category.name}" with confidence {image_category.confidence:.2f}.')
	try:
		return DocumentCategory(image_category.name.lower())
	except ValueError:
		print(f'⚠️ WARNING: Unknown category "{image_category.name}" for document "{path}". Defaulting to OTHER.')
		return DocumentCategory.OTHER


def extract_text_from_image_and_upload(file_name: str, project_id: int, document_id: int) -> bool:
	text: Optional[str] = extract_ocr_text(file_name)

	if not text.strip():
		print(f'⚠️ WARNING: No text extracted from image document "{file_name}". Skipping upload.')
		return False

	text = extract_text_from_markdown(text.encode('utf-8', errors='ignore'))

	print(f'💬 DEBUG: Extracted text length from image document "{file_name}" is {len(text):,} characters.')

	prompt_tokens = estimate_tokens(text, model_name='llama3.2:latest')
	print(f'💬 DEBUG: Estimated prompt tokens from image document "{file_name}" is {prompt_tokens:,} tokens.')
	adjusted_max_tokens = min(100, 512 - prompt_tokens - 30)

	if adjusted_max_tokens <= 0:
		print(f'💬 DEBUG: Extracted text length from image document "{file_name}" is {len(text):,} characters {prompt_tokens:,} - chunking.')
		chunks = chunk_text(text, 512 - 300, 'llama3.2:latest')

		for chunk in chunks:
			doc: Document = Document(chunk, metadata={"source": file_name, 'file_type': 'image', 'document_id': document_id, })
			upload_document(doc, project_id)
			print(f'💬 DEBUG: Uploaded image text "{file_name}" into project "{project_id}".')
	else:
		doc: Document = Document(text, metadata={"source": file_name, 'file_type': 'image', }, id=document_id)
		upload_document(doc, project_id)
		print(f'💬 DEBUG: Uploaded image text "{file_name}" into project "{project_id}".')

	return True