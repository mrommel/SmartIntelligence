import datetime
import uuid
from typing import List, Optional, Literal, TypedDict

from langchain_core.exceptions import OutputParserException
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig
from langchain_ollama import ChatOllama
from langgraph.constants import START
from langgraph.graph import StateGraph
from pydantic import BaseModel, Field


def extract_document_date(document_text: str) -> Optional[datetime.date]:
	"""
	Extract document date from the given document text using llm.

	Args:
		document_text (str): The raw text content of the document.
	Returns:
		Optional[datetime.date]: The extracted document date, or None if not found.
	"""

	class DocumentDate(BaseModel):
		"""Date found on the document"""

		document_date: datetime.date = Field(description="Document date")
		certainty: float = Field(description="Certainty score between 0 and 1 indicating confidence in the extraction")

	class DocumentDateExtractionResult(BaseModel):
		"""Result of document date extraction"""

		dates: List[DocumentDate] = Field(description="List of extracted document dates")

	class DocumentDateState(TypedDict):
		"""Result of document date extraction"""

		raw_text: str
		date: Optional[datetime.date]

	def extract_date(state: DocumentDateState):
		"""
		method to extract document dates from raw text using LLM
		Args:
			state (DocumentState): current state of the workflow
		"""
		# print('DEBUG: extract_document_dates called with state: ', state_summary(state))
		if state['raw_text'] is not None:
			template = """You are an expert at extracting dates from documents.
			Given the following document text, extract all the dates mentioned in the text.
			For each date, provide the certainty score between 0 and 1 indicating your confidence in the extraction.
			Return the results as a list of dictionaries with keys 'document_date' (in YYYY-MM-DD format) and 'certainty'.

			Document Text:
			{raw_text}
			"""

			prompt = ChatPromptTemplate.from_template(template)
			messages = prompt.format_messages(raw_text=state['raw_text'])

			llm_with_structured_output = llm.with_structured_output(DocumentDateExtractionResult)

			try:
				# print('DEBUG: Invoking LLM to extract dates...')
				response = llm_with_structured_output.invoke(messages)
				# print(f'DEBUG: Document dates extracted: {state_summary(response)}')
				# print('LLM Response:', response)

				dates_response: List[DocumentDate] = response.dates if response.dates is not None else []

				dates_verified = []
				for date in dates_response:
					if date.certainty < 0.0 or date.certainty > 1.0:
						# print(f'WARNING: Invalid certainty {date.certainty} for date {date.document_date}, skipping')
						continue
					if date.document_date > (datetime.date.today() + datetime.timedelta(days=30)):
						# print(f'WARNING: Extracted future date {date.document_date}, skipping')
						continue
					if date.document_date < datetime.date(2022, 1, 1):
						# print(f'WARNING: Extracted too old date {date.document_date}, skipping')
						continue
					if date.document_date.day == 1 and date.document_date.month == 1:
						# print(f'WARNING: Extracted likely default date {date.document_date}, skipping - no bike purchases on New Year\'s Day')
						continue

					dates_verified.append(date)

				if not dates_verified:
					# print('INFO: No dates found in the response')
					return {'date': None}

				best_date = max(dates_verified, key=lambda date_val: date_val.certainty)
				# print(f'INFO: found {len(dates_response)} dates')
				return {'date': best_date.document_date if best_date.certainty >= 0.5 else None}
			except OutputParserException as e:
				print(f'ERROR: Exception during LLM invocation: {str(e)}')
				return {'date': None}

		print('ERROR: No raw_text found in state')
		return {'date': None}

	llm = ChatOllama(
		model='llama3.2:latest',
		temperature=0.1
	)

	# Build workflow graph
	workflow = StateGraph(DocumentDateState)

	# Add nodes
	workflow.add_node('extract_date', extract_date)

	# Add edges to connect nodes
	workflow.add_edge(START, 'extract_date')

	# Compile
	graph = workflow.compile()

	workflow_state: DocumentDateState = DocumentDateState(
		raw_text=document_text,
		# output
		date=None
	)

	# Define a config with a thread ID.
	config = RunnableConfig()
	config['configurable'] = {"thread_id": uuid.uuid4()}

	# Stream the output
	for chunk in graph.stream(input=workflow_state, config=config, stream_mode="updates"):
		# print(f'DEBUG: extract_document_date - chunk: {chunk}')
		if 'extract_date' in chunk:
			workflow_state['date'] = chunk['extract_date'].get('date', None)
		else:
			raise Exception(f'WARNING: Unhandled response {chunk}')

	return workflow_state['date']  # might be None


class DocumentLocation(BaseModel):
	location: str = Field(description="Location name")
	location_type: Literal['City', 'Country', 'Continent', 'Region'] = Field(description="Type of location")
	description: str = Field(description="Location description")


def extract_document_location(document_text: str) -> Optional[DocumentLocation]:
	"""
	Extract document location from the given document text using llm.

	Args:
		document_text (str): The raw text content of the document.
	Returns:
		Optional[DocumentLocation]: The extracted document location, or None if not found.
	"""

	class DocumentLocationState(TypedDict):
		"""Result of document location extraction"""

		raw_text: str
		location: Optional[DocumentLocation]

	class DocumentLocationExtractionResult(BaseModel):
		"""Result of document date extraction"""

		location: str = Field(description="Location name")
		location_type: Literal['City', 'Country', 'Continent', 'Region'] = Field(description="Type of location")
		description: str = Field(description="Location description")
		certainty: float = Field(description="Certainty of the location extraction between 0 and 1")

	def extract_location(state: DocumentLocationState):
		"""
		method to extract document locations from raw text using LLM
		Args:
			state (DocumentState): current state of the workflow
		"""
		# print('DEBUG: extract_document_locations called with state: ', state_summary(state))
		if state['raw_text'] is not None:
			template = """You are an expert at extracting locations from documents.
			Given the following document text, extract the most relevant location mentioned in the text.
			Provide the location name, type (City, Country, Continent, Region), a brief description and a certainty score between 0 and 1 indicating your confidence in the extraction.
			Return the result as a dictionary with keys 'location', 'location_type', 'description', and 'certainty'.

			Document Text:
			{raw_text}
			"""

			prompt = ChatPromptTemplate.from_template(template)
			messages = prompt.format_messages(raw_text=state['raw_text'])

			llm_with_structured_output = llm.with_structured_output(DocumentLocationExtractionResult)

			try:
				# print('DEBUG: Invoking LLM to extract locations...')
				response: DocumentLocationExtractionResult =llm_with_structured_output.invoke(messages)
				# print('LLM Response:', response)

				if response.certainty < 0.5:
					# print(f'INFO: Low certainty {response.certainty} for location extraction, returning None')
					return {'location': None}

				location_response = DocumentLocation(
					location=response.location,
					location_type=response.location_type,
					description=response.description
				)

				return {'location': location_response}
			except OutputParserException as e:
				print(f'ERROR: Exception during LLM invocation: {str(e)}')
				return {'location': None}

		print('ERROR: No raw_text found in state')
		return {'location': None}

	llm = ChatOllama(
		model='llama3.2:latest',
		temperature=0.1
	)

	# Build workflow graph
	workflow = StateGraph(DocumentLocationState)

	# Add nodes
	workflow.add_node('extract_location', extract_location)

	# Add edges to connect nodes
	workflow.add_edge(START, 'extract_location')

	# Compile
	graph = workflow.compile()

	workflow_state: DocumentLocationState = DocumentLocationState(
		raw_text=document_text,
		# output
		location=None
	)

	# Define a config with a thread ID.
	config = RunnableConfig()
	config['configurable'] = {"thread_id": uuid.uuid4()}

	# Stream the output
	for chunk in graph.stream(input=workflow_state, config=config, stream_mode="updates"):
		# print(f'DEBUG: extract_document_date - chunk: {chunk}')
		if 'extract_location' in chunk:
			workflow_state['location'] = chunk['extract_location'].get('location', None)
		else:
			raise Exception(f'WARNING: Unhandled response {chunk}')

	return workflow_state['location']  # might be None
