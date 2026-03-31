import logging
import os
from datetime import datetime, timezone
from typing import TypedDict, List

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import Tool
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch
from langgraph.constants import END
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from .agents import AgentHelper

logger = logging.getLogger(__name__)
logging.basicConfig(filename='out.log', encoding='utf-8', format="%(levelname)s [%(asctime)s] %(name)s - %(message)s",
	datefmt="%Y-%m-%d %H:%M:%S", level=logging.DEBUG)
logging.getLogger("requests").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)


class GraphState(TypedDict):
		"""
		Represents the state of our graph.

		Attributes:
			question: question
			generation: LLM generation
			web_search: whether to add search
			documents: list of documents
			count: # of time generate step executed
		"""

		question: str
		generation: str
		web_search: str
		documents: List[Document]
		count: int
		retries: int


def current_utc_datetime():
	now_utc = datetime.now(timezone.utc)
	current_time_utc = now_utc.strftime("%Y-%m-%d %H:%M:%S %Z")
	return current_time_utc


class Workflow:
	def __init__(self, retriever: VectorStoreRetriever):
		self.agents = AgentHelper()

		### Search Tool
		os.environ["TAVILY_API_KEY"] = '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'
		search = TavilySearch(max_results=3)

		web_search_tool = Tool(
			name="google_search",
			description="Search Google for recent results.",
			func=search.run,
		)
		self.web_search_tool = web_search_tool

		self.retriever = retriever

	def build(self) -> CompiledStateGraph:
		"""
		Builds a state graph representing the workflow for processing information retrieval tasks.

		Returns:
			StateGraph: A compiled state graph object.
		"""
		workflow = StateGraph(GraphState)
		workflow.add_node("websearch", self.web_search)
		workflow.add_node("retrieve", self.retrieve)
		workflow.add_node("grade_documents", self.grade_documents)
		workflow.add_node("generate", self.generate)
		workflow.add_node("summary", self.generate_summary)
		workflow.add_edge("summary", END)
		workflow.add_node("rag", self.init_rag)
		workflow.add_edge("rag", "retrieve")
		workflow.add_edge("retrieve", "grade_documents")
		workflow.add_conditional_edges(
			"grade_documents",
			self.decide_to_generate,
			{
				"websearch": "websearch",
				"nowebsearch": "generate",
				"generate": "generate",
			},
		)
		workflow.add_edge("websearch", "generate")
		workflow.add_conditional_edges(
			"generate",
			self.grade_generation_v_documents_and_question,
			{
				"not supported": "generate",
				"useful": END,
				"not useful": "websearch",
			},
		)
		workflow.set_conditional_entry_point(
			self.route_chain,
			{
				"summary": "summary",
				"rag": "rag",
			},
		)

		return workflow.compile()

	def init_rag(self, state: GraphState):
		"""
		Initialize the RAG chain

		Args:
			state (dict): The current graph state

		Returns:
			state (dict): Initialized elements to state
		"""
		return state

	def generate(self, state: GraphState):
		"""
		Generate answer using RAG on retrieved documents

		Args:
			state (dict): The current graph state

		Returns:
			state (dict): New key added to state, generation, that contains LLM generation
		"""
		logger.info("---GENERATE---")
		question = state["question"]
		documents = state["documents"]
		count = 0 if state["count"] is None else (state["count"] + 1)

		document_str = '\n---\n'.join([doc.page_content[:2000] for doc in documents])
		document_str = document_str[:6000]  # limit to first 6000 chars

		# RAG generation
		# "question", "documents", "datetime"
		generation = self.agents.rag_grader().invoke({"documents": document_str, "question": question, "datetime": current_utc_datetime()})
		return {
			"documents": documents,
			"question": question,
			"generation": generation,
			"count": count,
			"retries": state["retries"],
		}

	def retrieve(self, state: GraphState):
		"""
		Retrieve documents from vectorstore

		Args:
			state (dict): The current graph state

		Returns:
			state (dict): New key added to state, documents, that contains retrieved documents
		"""
		logger.info("---RETRIEVE---")
		question = state["question"]

		# Retrieval
		documents = self.retriever.invoke(question)
		logger.debug(f'---RETRIEVED DOCUMENTS: {len(documents)}---')
		return {
			"documents": documents,
			"question": question,
			"retries": state["retries"],
			"count": state["count"],
		}

	def grade_documents(self, state: GraphState):
		"""
		Determines whether the retrieved documents are relevant to the question
		If any document is not relevant, we will set a flag to run web search

		Args:
			state (dict): The current graph state

		Returns:
			state (dict): Filtered out irrelevant documents and updated web_search state
		"""

		class ScoringResponse(BaseModel):
			"""
			Structured response for scoring document relevance
			"""

			score: float = Field(description="Relevance score between 0 and 1 indicating relevance of document to question")
			explanation: str = Field(description="Brief explanation of the score")

		logger.info("---CHECK DOCUMENT RELEVANCE TO QUESTION---")
		question = state["question"]
		documents = state["documents"]

		# print('- ' * 40)
		# print(f'DEBUG: no documents="{len(documents)}"')
		# prepare LLM with structured output
		llm = ChatOllama(model='llama3.2:latest', temperature=0.1)
		llm_with_structured_output = llm.with_structured_output(ScoringResponse)

		# Score each doc
		filtered_docs = []
		web_search = "Yes"
		for d in documents:
			# Grade document vs question
			# print()
			# print('- ' * 40)
			# print(f'DEBUG: Grading document vs question...')
			# print(f'DEBUG: question="{question}"')
			# print(f'DEBUG: document="{len(d.page_content)} chars"')

			prompt = PromptTemplate(
				input_variables=["question", "document"],
				template="""
					You are a grader assessing relevance of a retrieved document to a user question. 
					If the document contains keywords related to the user question, 
					grade it as relevant. It does not need to be a stringent test. The goal is to filter out erroneous retrievals.
					
					Give a score from 0 to 1 to indicate whether the document is relevant to the question.
					Provide the score in JSON format as 'score': "0.0 .. 1.0" and no preamble or explanation.
					Provide a second field 'explanation' with a brief explanation of your score.

					Question:
					```
					{question}
					```
					
					Document:
					```
					{document}
					```
				"""
			)

			response: ScoringResponse = llm_with_structured_output.invoke(prompt.format(question=question, document=d.page_content))

			grade = response.score
			logger.debug(f'DEBUG: score="{grade}"')
			explanation = response.explanation
			logger.debug(f'DEBUG: explanation="{explanation}"')

			if grade > 0.5:
				# the Document is relevant
				logger.info("---GRADE: DOCUMENT RELEVANT---")
				# We set a flag to indicate that we have at least one relevant document
				web_search = "No"
				filtered_docs.append(d)
			else:
				# the Document is relevant
				logger.info("---GRADE: DOCUMENT NOT RELEVANT---")
				# We do not include the document in filtered_docs
				continue
		return {
			"documents": filtered_docs,
			"question": question,
			"web_search": web_search,
			"retries": state["retries"],
		}

	def web_search(self, state: GraphState):
		"""
		Web search based on the question

		Args:
			state (dict): The current graph state

		Returns:
			state (dict): Appended web results to documents
		"""

		logger.info("---WEB SEARCH---")
		question = state["question"]
		documents = state["documents"]

		# Web search
		search_result: dict = self.web_search_tool.invoke({"query": question})
		# print(f'DEBUG: query="{search_result["query"]}"')
		results = search_result["results"]
		web_docs: List[Document] = []
		for result in results:
			# print(f'DEBUG: title="{result["title"]}" url="{result["url"]}"')
			web_docs.append(Document(page_content=result["content"], metadata={"source": result["url"]}))

		if documents is not None:
			for d in web_docs:
				documents.append(d)
		else:
			documents = web_docs

		logger.info(f'---APPENDED WEB SEARCH {len(documents)} RESULTS TO DOCUMENTS---')

		return {
			"documents": documents,
			"question": question,
			"retries": state["retries"],
			"count": state["count"],
		}

	def need_websearch(self, state: GraphState) -> bool:
		"""
		Determines whether a web search is needed based on the current graph state.

		Args:
			state (GraphState): The current state of the workflow.
		Returns:
			bool: True if a web search is needed, False otherwise.
		"""
		logger.info("---DETERMINE, IF WEB SEARCH IS NEEDED---")
		question = state["question"]
		analyzer_result: dict = self.agents.query_analyzer().invoke(
			{"question": question, "datetime": current_utc_datetime()})
		score = analyzer_result["score"]
		if score == 'no':
			logger.info("---DECISION: NO WEB SEARCH NEEDED---")
			return False
		elif score == 'yes':
			logger.info("---DECISION: WEB SEARCH NEEDED---")
			return True

		raise Exception(f'Unrecognized score from query analyzer: {score}')

	def decide_to_generate(self, state: GraphState) -> str:
		"""
		Determines whether to generate an answer, or add web search

		Args:
			state (dict): The current graph state

		Returns:
			str: Binary decision for next node to call
		"""

		logger.info("---ASSESS GRADED DOCUMENTS---")
		web_search = state["web_search"]

		if web_search == "Yes":
			# All documents have been filtered check_relevance
			# We will re-generate a new query
			logger.info("---DECISION: ALL DOCUMENTS ARE NOT RELEVANT TO QUESTION---")

			question = state["question"]
			logger.info("---ASSESS GRADED QUESTION: DO WE NEED A WEB SEARCH?---")

			if self.need_websearch(state):
				return "websearch"
			else:
				return "nowebsearch"
		elif web_search == "No":
			# We have relevant documents, so generate answer
			logger.info("---DECISION: GENERATE---")
			return "generate"
		else:
			raise Exception(f"Unrecognized web search: {web_search}")

	def route_chain(self, state: GraphState) -> str:
		"""
		Routes the workflow execution based on the current question in the state.

		This method checks the question in the state and determines the appropriate entry
		point for the workflow.
		If the question is "summary", the workflow execution starts at the "summary"
		node. Otherwise,
		it starts at the "rag" node.

		Args:
			state (GraphState): The current state of the workflow.

		Returns:
			str: The name of the node to start execution at ("summary" or "rag").
		"""
		logger.info("---ROUTE CHAIN---")
		question = state["question"]
		if question == "summary":
			logger.info("---ROUTE QUESTION TO SUMMARY---")
			return "summary"
		else:
			logger.info("---ROUTE QUESTION TO RAG---")
			return "rag"

	def grade_generation_v_documents_and_question(self, state: GraphState) -> str:
		"""
		Determines whether the generation is grounded in the document and answers question.

		Args:
			state (dict): The current graph state

		Returns:
			str: Decision for next node to call
		"""

		logger.info("---CHECK HALLUCINATIONS---")
		question = state["question"]
		documents = state["documents"]
		generation = state["generation"]
		generation_count = state["count"]

		if generation_count > state["retries"]:
			logger.info("---DECISION: GENERATION ADDRESSES QUESTION---")
			return "useful"

		score = self.agents.hallucination_grader().invoke(
			{"documents": documents, "generation": generation}
		)
		grade = score["score"]

		# Check hallucination
		if grade == "yes":
			logger.info("---DECISION: GENERATION IS GROUNDED IN DOCUMENTS---")
			# Check question-answering
			logger.info("---GRADE GENERATION vs QUESTION---")
			score = self.agents.answer_grader().invoke(
				{"question": question, "generation": generation, "datetime": current_utc_datetime()}
			)
			grade = score["score"]
			if grade == "yes":
				logger.info("---DECISION: GENERATION ADDRESSES QUESTION---")
				return "useful"
			else:
				logger.info("---DECISION: GENERATION DOES NOT ADDRESS QUESTION, try WEB SEARCH---")
				if self.need_websearch(state):
					return "not useful"
				else:
					return "not supported"
		elif grade == "no":
			if generation_count == state["retries"]:
				logger.info("---DECISION: GENERATION IS NOT GROUNDED IN DOCUMENTS, try WEB SEARCH---")
				if self.need_websearch(state):
					return "not useful"
				else:
					return "not supported"

			logger.info("---DECISION: GENERATION IS NOT GROUNDED IN DOCUMENTS, RE-TRY---")
			return "not supported"
		else:
			raise Exception(f"Unrecognized grade: {grade}")

	def generate_summary(self, state: GraphState):
		"""
		Generate summary of all documents using RAG on retrieved documents

		Args:
			state (dict): The current graph state

		Returns:
			state (dict): generation, that contains LLM generation
		"""
		logger.info("---SUMMARY---")
		documents = state["documents"]
		return {"generation": self.agents.summary_chainer().run(documents)}