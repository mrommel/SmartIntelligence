import base64
import json
import logging
import os
import re
import sys
import traceback
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import List, Tuple, Optional, Union, Literal

import PIL
import cv2
import numpy as np
import pytesseract
from PIL import ExifTags
from PIL.Image import Image
from langchain_ollama import ChatOllama
from ollama import ResponseError, chat
from pdf2image import convert_from_path
from pdf2image.exceptions import PDFPopplerTimeoutError, PDFPageCountError
from pydantic import ValidationError, BaseModel
from tqdm import tqdm
from transformers import AutoTokenizer

from setup.settings import BASE_DIR

# some constants
DEFAULT_LOCAL_MODEL_NAME = 'llama3.2:latest'
LOCAL_LLM_CONTEXT_SIZE_IN_TOKENS = 2048
TOKEN_BUFFER = 500  # Buffer to account for token estimation inaccuracies
TOKEN_CUSHION = 300 # Don't use the full max tokens to avoid hitting the limit

os.environ["TOKENIZERS_PARALLELISM"] = "false"
PIL.Image.MAX_IMAGE_PIXELS = 200 * 1024 * 1024  # 200 MB

warnings.filterwarnings("ignore", category=FutureWarning)
logger = logging.getLogger(__name__)
logging.basicConfig(filename='out.log', encoding='utf-8', format="%(levelname)s [%(asctime)s] %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S", level=logging.DEBUG)
logging.getLogger("requests").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)


def blue_bar(qs, total: int, desc: str):
	tqdm.format_sizeof = lambda x, divisor=None: f"{x:,}" if divisor else f"{x:5.2f}"
	return tqdm(qs, total=total, desc=desc, ncols=120, unit_scale=True, colour='blue', file=sys.stdout)


# Model Loading
def load_model(llm_model_name: str, raise_exception: bool = True):
	"""Load the local LLM model using ChatOllama."""
	try:
		llm = ChatOllama(
			model=llm_model_name,
			temperature=0.1
		)
		return llm
	except Exception as e:
		logger.error(f"Exception occurred while loading the model: {e}")
		traceback.print_exc()
		if raise_exception:
			raise
		return None

def approximate_tokens(text: str) -> int:
	"""Approximate token count for a given text."""
	# Normalize whitespace
	text = re.sub(r'\s+', ' ', text.strip())
	# Split on whitespace and punctuation, keeping punctuation
	tokens = re.findall(r'\b\w+\b|\S', text)
	count = 0
	for token in tokens:
		if token.isdigit():
			count += max(1, len(token) // 2)  # Numbers often tokenize to multiple tokens
		elif re.match(r'^[A-Z]{2,}$', token):  # Acronyms
			count += len(token)
		elif re.search(r'[^\w\s]', token):  # Punctuation and special characters
			count += 1
		elif len(token) > 10:  # Long words often split into multiple tokens
			count += len(token) // 4 + 1
		else:
			count += 1
	# Add a 10% buffer for potential underestimation
	return int(count * 1.1)


def get_tokenizer(model_name: str):
	"""Get the tokenizer for the specified model."""
	cache_dir = os.path.join(BASE_DIR, 'models')
	if not os.path.exists(cache_dir):
		os.makedirs(cache_dir, exist_ok=True)

	tokenizer = AutoTokenizer.from_pretrained(
		"huggyllama/llama-7b",
		clean_up_tokenization_spaces=False,
		cache_dir=cache_dir,
		legacy=False
	)

	if not os.path.exists(os.path.join(cache_dir, 'tokenizer.json')):
		logger.debug(f'DEBUG: Tokenizer not cached yet, storing it in {os.path.join(cache_dir, 'tokenizer.json')}')
		tokenizer.save_pretrained(cache_dir)

	return tokenizer


def estimate_tokens(text: str, model_name: str) -> int:
	"""Estimate the number of tokens in the given text for the specified model."""
	try:
		tokenizer = get_tokenizer(model_name)
		return len(tokenizer(text, truncation=True, max_length=LOCAL_LLM_CONTEXT_SIZE_IN_TOKENS))
	except Exception as e:
		logger.error(f"Error using tokenizer for {model_name}: {e}. Falling back to approximation.")
		return approximate_tokens(text)

def adjust_overlaps(chunks: List[str], tokenizer, max_chunk_tokens: int, overlap_size: int = 50) -> List[str]:
	"""Adjust chunks to ensure overlaps do not exceed max token limit."""
	adjusted_chunks = []
	for i in range(len(chunks)):
		if i == 0:
			adjusted_chunks.append(chunks[i])
		else:
			overlap_tokens = len(tokenizer.encode(' '.join(chunks[i-1].split()[-overlap_size:])))
			current_tokens = len(tokenizer.encode(chunks[i]))
			if overlap_tokens + current_tokens > max_chunk_tokens:
				overlap_adjusted = chunks[i].split()[:-overlap_size]
				adjusted_chunks.append(' '.join(overlap_adjusted))
			else:
				adjusted_chunks.append(' '.join(chunks[i-1].split()[-overlap_size:] + chunks[i].split()))

	return adjusted_chunks

def chunk_text(text: str, max_chunk_tokens: int, model_name: str) -> List[str]:
	"""Chunk text into smaller parts based on token limits."""
	chunks = []
	tokenizer = get_tokenizer(model_name)
	sentences = re.split(r'(?<=[.!?])\s+', text)
	current_chunk = []
	current_chunk_tokens = 0

	for sentence in sentences:
		sentence_tokens = len(tokenizer.encode(sentence))
		if current_chunk_tokens + sentence_tokens > max_chunk_tokens:
			chunks.append(' '.join(current_chunk))
			current_chunk = [sentence]
			current_chunk_tokens = sentence_tokens
		else:
			current_chunk.append(sentence)
			current_chunk_tokens += sentence_tokens

	if current_chunk:
		chunks.append(' '.join(current_chunk))

	adjusted_chunks = adjust_overlaps(chunks, tokenizer, max_chunk_tokens)
	return adjusted_chunks

def generate_completion_from_local_llm(llm_model_name: str, input_prompt: str, number_of_tokens_to_generate: int = 100, temperature: float = 0.7, grammar_file_string: str = None) -> Union[Optional[str], dict]:
	"""Generate text completion using a local LLM model."""
	logger.debug(f"Starting text completion using model: '{llm_model_name}' for input prompt: '{input_prompt[:100]} ...'")
	llm = load_model(llm_model_name)
	prompt_tokens = estimate_tokens(input_prompt, llm_model_name)
	adjusted_max_tokens = min(number_of_tokens_to_generate, LOCAL_LLM_CONTEXT_SIZE_IN_TOKENS - prompt_tokens - TOKEN_BUFFER)
	if adjusted_max_tokens <= 0:
		logger.debug("Prompt is too long for LLM. Chunking the input.")
		chunks = chunk_text(input_prompt, LOCAL_LLM_CONTEXT_SIZE_IN_TOKENS - TOKEN_CUSHION, llm_model_name)
		results = []
		for chunk in chunks:
			try:
				llm.temperature = temperature
				output = llm.invoke(
					input=chunk
				)
				results.append(output.content)
				logger.debug(f"Chunk processed. Output tokens: {output.usage_metadata['output_tokens']}")
			except Exception as e:
				logger.error(f"An error occurred while processing a chunk: {e}")
		return " ".join(results)
	else:
		try:
			llm.temperature = temperature
			output = llm.invoke(
				input=input_prompt
			)
			generated_text = output.content
			if grammar_file_string == 'json':
				generated_text = generated_text.encode('unicode_escape').decode()

			# print(f"output: {output}")
			finish_reason = output.response_metadata['done_reason'] if 'done_reason' in output.response_metadata else ''
			llm_model_usage_json = json.dumps(output.usage_metadata)
			duration_ms = output.response_metadata['total_duration'] if 'total_duration' in output.response_metadata else 0
			duration_ms = duration_ms / 1000000.0
			logger.debug(f"Completed text completion in {duration_ms:.2f} milliseconds. Beginning of generated text: \n'{generated_text[:150]}'...")
			return {
				"generated_text": generated_text,
				"finish_reason": finish_reason,
				"llm_model_usage_json": llm_model_usage_json
			}
		except Exception as e:
			logger.error(f"An error occurred while processing a chunk: {e}")
			return None


def generate_completion(prompt: str, max_tokens: int = 5000) -> Union[Optional[str], dict]:
	"""Generate text completion using the default local LLM model."""
	return generate_completion_from_local_llm(DEFAULT_LOCAL_MODEL_NAME, prompt, max_tokens)


def process_chunk(chunk: str, prev_context: str, chunk_index: int, total_chunks: int, reformat_as_markdown: bool,
                  suppress_headers_and_page_numbers: bool) -> Tuple[str, str]:
	"""Process a single chunk of text: OCR correction and optional markdown formatting."""
	logger.debug(f"Processing chunk {chunk_index + 1}/{total_chunks} (length: {len(chunk):,} characters)")

	# Step 1: OCR Correction
	ocr_correction_prompt = f"""Correct OCR-induced errors in the text, ensuring it flows coherently with the previous context. Follow these guidelines:

		1. Fix OCR-induced typos and errors:
		   - Correct words split across line breaks
		   - Fix common OCR errors (e.g., 'rn' misread as 'm')
		   - Use context and common sense to correct errors
		   - Only fix clear errors, don't alter the content unnecessarily
		   - Do not add extra periods or any unnecessary punctuation

		2. Maintain original structure:
		   - Keep all headings and subheadings intact

		3. Preserve original content:
		   - Keep all important information from the original text
		   - Do not add any new information not present in the original text
		   - Remove unnecessary line breaks within sentences or paragraphs
		   - Maintain paragraph breaks

		4. Maintain coherence:
		   - Ensure the content connects smoothly with the previous context
		   - Handle text that starts or ends mid-sentence appropriately

		IMPORTANT: Respond ONLY with the corrected text. Preserve all original formatting, including line breaks. Do not include any introduction, explanation, or metadata.

		Previous context:
		{prev_context[-500:]}

		Current chunk to process:
		{chunk}

		Corrected text:
		"""

	ocr_corrected_chunk = generate_completion(ocr_correction_prompt, max_tokens=len(chunk) + 500)

	if isinstance(ocr_corrected_chunk, str):
		pass
	elif isinstance(ocr_corrected_chunk, dict) and 'generated_text' in ocr_corrected_chunk:
		ocr_corrected_chunk = ocr_corrected_chunk['generated_text']
	else:
		raise Exception(f'ERROR: got wrong chunk type {type(ocr_corrected_chunk)}')

	# print('#' * 60)
	# print(ocr_corrected_chunk)
	# print('#' * 60)

	processed_chunk = ocr_corrected_chunk

	# Step 2: Markdown Formatting (if requested)
	if reformat_as_markdown:
		markdown_prompt = f"""Reformat the following text as markdown, improving readability while preserving the original structure. Follow these guidelines:
			1. Preserve all original headings, converting them to appropriate markdown heading levels (# for main titles, ## for subtitles, etc.)
			   - Ensure each heading is on its own line
			   - Add a blank line before and after each heading
			2. Maintain the original paragraph structure. Remove all breaks within a word that should be a single word (for example, "cor- rect" should be "correct")
			3. Format lists properly (unordered or ordered) if they exist in the original text
			4. Use emphasis (*italic*) and strong emphasis (**bold**) where appropriate, based on the original formatting
			5. Preserve all original content and meaning
			6. Do not add any extra punctuation or modify the existing punctuation
			7. Remove any spuriously inserted introductory text such as "Here is the corrected text:" that may have been added by the LLM and which is obviously not part of the original text.
			8. Remove any obviously duplicated content that appears to have been accidentally included twice. Follow these strict guidelines:
			   - Remove only exact or near-exact repeated paragraphs or sections within the main chunk.
			   - Consider the context (before and after the main chunk) to identify duplicates that span chunk boundaries.
			   - Do not remove content that is simply similar but conveys different information.
			   - Preserve all unique content, even if it seems redundant.
			   - Ensure the text flows smoothly after removal.
			   - Do not add any new content or explanations.
			   - If no obvious duplicates are found, return the main chunk unchanged.
			9. {"Identify but do not remove headers, footers, or page numbers. Instead, format them distinctly, e.g., as blockquotes." if not suppress_headers_and_page_numbers else "Carefully remove headers, footers, and page numbers while preserving all other content."}

			Text to reformat:

			{ocr_corrected_chunk}

			Reformatted markdown:
			"""
		processed_chunk = generate_completion(markdown_prompt, max_tokens=len(ocr_corrected_chunk) + 500)

		if isinstance(processed_chunk, str):
			pass
		elif isinstance(processed_chunk, dict) and 'generated_text' in processed_chunk:
			processed_chunk = processed_chunk['generated_text']
		else:
			raise Exception(f'ERROR: got wrong chunk type {type(processed_chunk)}')

	# print('--- Processed Chunk Start ---')
	# print(processed_chunk)
	# print('--- Processed Chunk End ---')

	if isinstance(ocr_corrected_chunk, str):
		new_context = processed_chunk[-1000:]
	elif isinstance(ocr_corrected_chunk, dict) and 'generated_text' in ocr_corrected_chunk:
		new_context = processed_chunk['generated_text'][
			-1000:]  # Use the last 1000 characters as context for the next chunk
	else:
		raise ValueError("Unexpected type for ocr_corrected_chunk: {}".format(type(ocr_corrected_chunk)))

	logger.debug(f"Chunk {chunk_index + 1}/{total_chunks} processed. Output length: {len(processed_chunk):,} characters")
	return processed_chunk, new_context


def process_chunks(chunks: List[str], reformat_as_markdown: bool, suppress_headers_and_page_numbers: bool) -> List[str]:
	"""Process multiple chunks of text sequentially using local LLM."""
	total_chunks = len(chunks)
	logger.debug("Using local LLM. Processing chunks sequentially...")
	context = ""
	processed_chunks = []
	for i, chunk in enumerate(chunks):
		processed_chunk, context = process_chunk(chunk, context, i, total_chunks, reformat_as_markdown, suppress_headers_and_page_numbers)

		# print('-' * 60)
		# print(processed_chunk)
		# print('-' * 60)

		if isinstance(processed_chunk, str):
			processed_chunks.append(processed_chunk)
		elif isinstance(processed_chunk, dict) and 'generated_text' in processed_chunk:
			processed_chunks.append(processed_chunk['generated_text'])
		else:
			raise ValueError("Unexpected type for processed_chunk: {}".format(type(processed_chunk)))

	logger.debug(f"All {total_chunks} chunks processed successfully")
	return processed_chunks

def process_document(list_of_extracted_text_strings: List[str], reformat_as_markdown: bool = True, suppress_headers_and_page_numbers: bool = True) -> str:
	"""Process the entire document by chunking and using local LLM for OCR correction and formatting."""
	logger.debug(f"Starting document processing. Total pages: {len(list_of_extracted_text_strings):,}")
	full_text = "\n\n".join(list_of_extracted_text_strings)
	logger.debug(f"Size of full text before processing: {len(full_text):,} characters")
	chunk_size, overlap = 8000, 100
	# Improved chunking logic
	paragraphs = re.split(r'\n\s*\n', full_text)
	chunks = []
	current_chunk = []
	current_chunk_length = 0
	for paragraph in paragraphs:
		paragraph_length = len(paragraph)
		if current_chunk_length + paragraph_length <= chunk_size:
			current_chunk.append(paragraph)
			current_chunk_length += paragraph_length
		else:
			# If adding the whole paragraph exceeds the chunk size,
			# we need to split the paragraph into sentences
			if current_chunk:
				chunks.append("\n\n".join(current_chunk))
			sentences = re.split(r'(?<=[.!?])\s+', paragraph)
			current_chunk = []
			current_chunk_length = 0
			for sentence in sentences:
				sentence_length = len(sentence)
				if current_chunk_length + sentence_length <= chunk_size:
					current_chunk.append(sentence)
					current_chunk_length += sentence_length
				else:
					if current_chunk:
						chunks.append(" ".join(current_chunk))
					current_chunk = [sentence]
					current_chunk_length = sentence_length

	# Add any remaining content as the last chunk
	if current_chunk:
		chunks.append("\n\n".join(current_chunk) if len(current_chunk) > 1 else current_chunk[0])

	# Add overlap between chunks
	for i in range(1, len(chunks)):
		overlap_text = chunks[i-1].split()[-overlap:]
		chunks[i] = " ".join(overlap_text) + " " + chunks[i]

	logger.debug(f"Document split into {len(chunks):,} chunks. Chunk size: {chunk_size:,}, Overlap: {overlap:,}")
	processed_chunks = process_chunks(chunks, reformat_as_markdown, suppress_headers_and_page_numbers)
	final_text = "".join(processed_chunks)
	logger.debug(f"Size of text after combining chunks: {len(final_text):,} characters")
	logger.debug(f"Document processing complete. Final text length: {len(final_text):,} characters")
	return final_text


def remove_corrected_text_header(text):
	"""Remove any leading 'Corrected text' headers from the text."""
	return text.replace("# Corrected text\n", "").replace("# Corrected text:", "").replace("\nCorrected text", "").replace("Corrected text:", "")


def _extracted_text(list_of_images: list) -> str:
	logger.debug("Extracting text from converted pages...")
	with ThreadPoolExecutor() as executor:
		list_of_extracted_text_strings = list(executor.map(ocr_image, list_of_images))
	logger.debug("Done extracting text from converted pages.")

	raw_ocr_output = "\n".join(list_of_extracted_text_strings)
	logger.debug(f"Raw OCR output length: {len(raw_ocr_output)} characters")

	if raw_ocr_output.strip() == "":
		logger.warning("Warning: No text extracted from images.")
		return ''

	logger.debug("Post-Processing document...")
	final_text = process_document(list_of_extracted_text_strings, True, True)

	cleaned_text = remove_corrected_text_header(final_text)
	return cleaned_text

def _convert_pdf_to_images(input_pdf_file_path: str, max_pages: int = 0, skip_first_n_pages: int = 0) -> List[Image]:
	if max_pages == 0:
		last_page = None
		logger.debug("Converting all pages to images...")
	else:
		last_page = skip_first_n_pages + max_pages
		logger.debug(f"Converting pages {skip_first_n_pages + 1} to {last_page}")

	first_page = skip_first_n_pages + 1  # pdf2image uses 1-based indexing

	try:
		images = convert_from_path(input_pdf_file_path, dpi=300, first_page=first_page, last_page=last_page, timeout=15)  # , poppler_path='/opt/local/bin/'
		logger.debug(f"Converted {len(images)} pages from PDF file to images.")
		return images
	except PDFPopplerTimeoutError as e:
		logger.error(f"Error converting PDF to images: {e}")
		return []
	except PDFPageCountError as e:
		logger.error(f"Error converting PDF to images: {e}")
		return []


def pdf_to_text_via_ocr(pdf_path: str) -> str:
	max_test_pages = 0
	skip_first_n_pages = 0
	list_of_scanned_images: List[Image] = _convert_pdf_to_images(pdf_path, max_test_pages, skip_first_n_pages)
	return _extracted_text(list_of_scanned_images)

def rotate_exif(image: Image) -> Image:
	try:
		for orientation in ExifTags.TAGS.keys():
			if ExifTags.TAGS[orientation] == 'Orientation':
				break

		exif = image._getexif()

		if exif[orientation] == 3:
			image = image.rotate(180, expand=True)
		elif exif[orientation] == 6:
			image = image.rotate(270, expand=True)
		elif exif[orientation] == 8:
			image = image.rotate(90, expand=True)
	except (AttributeError, KeyError, IndexError):
		# cases: image don't have getexif
		pass

	return image

def apply_threshold(img, method):
	switcher = {
		1: cv2.threshold(cv2.GaussianBlur(img, (9, 9), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
		2: cv2.threshold(cv2.GaussianBlur(img, (7, 7), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
		3: cv2.threshold(cv2.GaussianBlur(img, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
		4: cv2.threshold(cv2.medianBlur(img, 5), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
		5: cv2.threshold(cv2.medianBlur(img, 3), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
		6: cv2.adaptiveThreshold(cv2.GaussianBlur(img, (5, 5), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
		                         cv2.THRESH_BINARY, 21, 7),
		7: cv2.adaptiveThreshold(cv2.medianBlur(img, 3), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 2),
		8: cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
		9: cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 21, 7)
	}
	return switcher.get(method, "Invalid method")


def preprocess_image(image):
	"""Preprocess the image for better OCR results."""
	if not isinstance(image, Image):
		raise ValueError(f"Input must be a PIL Image: {type(image)}")

	width, height = image.size

	if width > 2048 or height > 2048:
		scale_factor = 2048 / max(width, height)
		new_width = int(width * scale_factor)
		new_height = int(height * scale_factor)
		image_array = cv2.resize(np.array(image), (new_width, new_height), interpolation=cv2.INTER_AREA)
		logger.info(f"Resized image to {new_width}x{new_height} for OCR processing.")
		image = PIL.Image.fromarray(image_array)

	# Apply threshold to get image with only black and white
	if image.mode == 'RGB' or image.mode == 'RGBA':
		gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
		gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
		kernel = np.ones((1, 1), np.uint8)
		gray = cv2.dilate(gray, kernel, iterations=1)
		return PIL.Image.fromarray(gray)
	elif image.mode == 'P':
		rgb_image = image.convert('RGB')
		gray = cv2.cvtColor(np.array(rgb_image), cv2.COLOR_RGB2GRAY)
		gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
		kernel = np.ones((1, 1), np.uint8)
		gray = cv2.dilate(gray, kernel, iterations=1)
		return PIL.Image.fromarray(gray)
	elif image.mode == 'L':
		return apply_threshold(np.array(image), method=6)  # 9
	else:
		raise ValueError(f"Input must be a PIL Image: {type(image)} with wrong mode {image.mode}")

def ocr_image(image) -> str:
	"""Extract text from an image using Tesseract OCR."""
	try:
		rotated_image = rotate_exif(image)
		# rotated_image.show('Rotated Image for OCR')
		preprocessed_image = preprocess_image(rotated_image)
		# preprocessed_image.show('Preprocessed Image for OCR')
		return pytesseract.image_to_string(preprocessed_image, timeout=30)  # 30 seconds timeout
	except RuntimeError as e:
		print(f"OCR failed for an image: {e}")
		return ""

class ImageObject(BaseModel):
	"""Detected object in the image."""
	name: str
	confidence: float
	attributes: str


class ImageDescription(BaseModel):
	"""Detailed description of the image content."""

	summary: str
	objects: List[ImageObject]
	scene: str
	colors: List[str]
	time_of_day: Literal['Morning', 'Afternoon', 'Evening', 'Night']
	setting: Literal['Indoor', 'Outdoor', 'Unknown']
	text_content: Optional[str] = None


class DocumentCategoryResult(BaseModel):
	"""Classification of the image into predefined categories."""

	name: Literal['Invoice', 'Receipt', 'Document', 'Photo', 'Other']
	confidence: float


def image_description_to_text(image_description: ImageDescription) -> str:
	text = f"Image Summary: {image_description.summary}\n"
	text += f"Scene: {image_description.scene}\n"
	text += f"Setting: {image_description.setting}\n"
	text += f"Time of Day: {image_description.time_of_day}\n"
	text += f"Colors: {', '.join(image_description.colors)}\n"
	text += "Objects Detected:\n"
	for obj in image_description.objects:
		text += f"  - Name: {obj.name}, Confidence: {obj.confidence:.2f}, Attributes: {obj.attributes}\n"
	if image_description.text_content:
		text += f"Detected Text Content: {image_description.text_content}\n"
	return text

def run_analyze_image(image_path: str) -> Optional[ImageDescription]:
	# https://ollama.com/blog/structured-outputs
	# https://ollama.com/blog/vision-models
	# https://www.reddit.com/r/ollama/comments/1hxcykz/passing_images_to_the_ollama_api/
	try:
		# Read the image file as binary data
		with open(image_path, 'rb') as img_file:
			img_data = img_file.read()

		# Convert image to base64 for Ollama
		img_base64 = base64.b64encode(img_data).decode('utf-8')

		response = chat(
			model='gemma3:4b',
			# model='llava:13b',
			format=ImageDescription.model_json_schema(),  # Pass in the schema for the response
			messages=[
				{
					'role': 'user',
					'content': 'Analyze this image and describe what you see, including any objects, the scene, '
							   'colors and any text you can detect.',
					'images': [img_base64],  # Pass base64 encoded image data at top level
				}
			],
			options={'temperature': 0.01},  # Set temperature to 0 for more deterministic output
			keep_alive=0,
		)
	# 'images': [image_path],
	except ResponseError:
		print(f'ERROR: Could not get a Ollama response')
		return None

	responseContent = response.message.content
	responseContent = responseContent.replace('<0x7B>', '{')

	try:
		invoice_description: ImageDescription = ImageDescription.model_validate_json(responseContent)
		return invoice_description
	except ValidationError:
		print(f'ERROR: Could not parse response for Image: {response.message.content[:200]}')
		return None


def run_categorize_image(image_path: str) -> Optional[DocumentCategoryResult]:
	try:
		# Read the image file as binary data
		with open(image_path, 'rb') as img_file:
			img_data = img_file.read()

		# Convert image to base64 for Ollama
		img_base64 = base64.b64encode(img_data).decode('utf-8')

		response = chat(
			model='gemma3:4b',
			# model='llava:13b',
			format=DocumentCategoryResult.model_json_schema(),  # Pass in the schema for the response
			messages=[
				{
					'role': 'user',
					'content': 'Analyze this image and categorize it as Invoice, Receipt, Document, Photo, or Other. Provide the category name and confidence score between 0 and 1.',
					'images': [img_base64],  # Pass base64 encoded image data at top level
				}
			],
			options={'temperature': 0.01},  # Set temperature to 0 for more deterministic output
			keep_alive=0,
		)
	# 'images': [image_path],
	except ResponseError:
		print(f'ERROR: Could not get a Ollama response')
		return None

	responseContent = response.message.content
	responseContent = responseContent.replace('<0x7B>', '{')

	try:
		image_category: DocumentCategoryResult = DocumentCategoryResult.model_validate_json(responseContent)
		return image_category
	except ValidationError:
		print(f'ERROR: Could not parse response for Image: {response.message.content[:200]}')
		return None

def run_categorize_text(text: str) -> Optional[DocumentCategoryResult]:
	try:
		response = chat(
			model='gemma3:4b',
			# model='llava:13b',
			format=DocumentCategoryResult.model_json_schema(),  # Pass in the schema for the response
			messages=[
				{
					'role': 'user',
					'content': f"""
						Analyze this text and categorize it as Invoice, Receipt, Document, Photo, or Other. 
						Provide the category name and confidence score between 0 and 1.
						
						Text:
						'''{text}'''
					"""

				}
			],
			options={'temperature': 0.01},  # Set temperature to 0 for more deterministic output
			keep_alive=0,
		)
	# 'images': [image_path],
	except ResponseError:
		print(f'ERROR: Could not get a Ollama response')
		return None

	responseContent = response.message.content
	responseContent = responseContent.replace('<0x7B>', '{')

	try:
		image_category: DocumentCategoryResult = DocumentCategoryResult.model_validate_json(responseContent)
		return image_category
	except ValidationError:
		print(f'ERROR: Could not parse response for Image: {response.message.content[:200]}')
		return None
