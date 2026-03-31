from typing import Union

from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence, RunnableSerializable
from langchain_ollama import ChatOllama
from langchain_cohere.chains.summarize import summarize_chain


class AgentHelper:
	def __init__(self):
		self.ollama_url = "http://localhost:11434"
		self.model = "llama3.2"

	def _get_llm(
			self,
			model,
			output_format="json",
			temperature=0.1,
	):
		"""
		Gets a ChatOllama instance for the specified model.

		Args:
			model (str): Name of the large language model.
			output_format (str, optional): Output format for the Ollama. Defaults to "json".
			temperature (float, optional): Temperature to control randomness
			of the generation. Defaults to 0.

		Returns:
			ChatOllama: A ChatOllama instance.
		"""
		return ChatOllama(
			base_url=self.ollama_url,
			model=model,
			format=output_format,
			temperature=temperature,
			timeout=5000,
		)

	def _create_agent(self, prompt_template: PromptTemplate, output_parser: Union[JsonOutputParser, StrOutputParser]) -> RunnableSequence:
		"""
		Creates an agent by chaining a prompt template, large language model, and output parser.

		Args:
			prompt_template (PromptTemplate): The prompt template to be used.
			output_parser (OutputParser): The output parser to be used.

		Returns:
			Agent: A Langchain agent.
		"""
		llm = self._get_llm(
			self.model,
			output_format="json" if isinstance(output_parser, JsonOutputParser) else None,
		)

		return RunnableSequence(prompt_template, llm, output_parser)

	def _format_docs(self, docs) -> str:
		"""
		Formats a list of documents into a single string with each document separated by newlines.

		Args:
			docs (list): A list of documents.

		Returns:
			str: A string with formatted documents.
		"""
		return "\n\n".join(doc.page_content for doc in docs)

	# def retrieval_grader(self) -> RunnableSequence:
	# 	# Retrieval Grader
	# 	return self._create_agent(
	# 		PromptTemplate(
	# 			template='''You are a grader assessing relevance of a retrieved document to a user question.
	# 			If the document contains keywords related to the user question,
    #             grade it as relevant. It does not need to be a stringent test. The goal is to filter out erroneous retrievals.
    #
    #             Give a score from 0 to 1 to indicate whether the document is relevant to the question.
    #             Provide the score in JSON format as 'score': "0.0 .. 1.0" and no preamble or explanation.
    #             Provide a second field 'explanation' with a brief explanation of your score.
	#
    #             Here is the retrieved document: """{document}"""
    #
    #             Here is the user question: """{question}"""''',
	# 			input_variables=["question", "document"],
	# 		),
	# 		JsonOutputParser(),
	# 	)

	def rag_grader(self) -> RunnableSequence:
		"""
		Creates a RAG (Retrieval-Augmented Generation) grader agent to answer questions based on provided context.
		:return:
		"""
		return self._create_agent(
            PromptTemplate(
                template='''
                    You are an assistant for question-answering tasks. 
				    Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. 
				    Use three sentences maximum and keep the answer concise.
				    
				    Question: `{question}`
				    You should be aware of today's date to help you answer questions that require current information.
					Here is today's date and time (Timezone: UTC): `{datetime}` 
					
				    Context: `{documents}`
				    Answer: 
				''',
                input_variables=["question", "documents", "datetime"],
            ),
            StrOutputParser(),
        )

	def summary_chainer(self) -> RunnableSerializable:
		"""
		Creates a summary chain using map-reduce strategy.
		:return:
		"""
		return summarize_chain.load_summarize_chain(
            self._get_llm(self.model, self.ollama_url),
            chain_type="map_reduce",
            verbose=False,
        )

	def hallucination_grader(self) -> RunnableSequence:
		"""
		Creates a hallucination grader agent to assess if an answer is grounded in provided facts.
		:return:
		"""
		return self._create_agent(
            PromptTemplate(
                template=''' <|begin_of_text|><|start_header_id|>system<|end_header_id|> You are a grader assessing whether 
    an answer is grounded in / supported by a set of facts. Give a binary 'yes' or 'no' score to indicate 
    whether the answer is grounded in / supported by a set of facts. Provide the binary score in JSON format as 'score': "<yes/no>"
    and no preamble or explanation. <|eot_id|><|start_header_id|>user<|end_header_id|>
    Here are the facts:
    \n ------- \n
    {documents} 
    \n ------- \n
    Here is the answer: {generation}  <|eot_id|><|start_header_id|>assistant<|end_header_id|>''',
                input_variables=["generation", "documents"],
            ),
            JsonOutputParser(),
        )

	def query_analyzer(self) -> RunnableSequence:
		"""
		Creates a query analyzer agent to determine if a web search is needed.
		:return:
		"""
		return self._create_agent(
			PromptTemplate(
				template='''
                    You are an assistant for analyzing user questions. 
				    Your task is to determine if a web search is needed to answer the question.
				    If the question requires current information or specific details that may not be in your training data,
				    respond with 'yes', otherwise respond with 'no'. Provide the binary score in JSON format as 'score': "<yes/no>"
				    
				    Question: """{question}""" 
				    
				    You should be aware of today's date to help you answer questions that require current information.
					Here is today's date and time (Timezone: UTC): `{datetime}`
				    Answer: 
				''',
				input_variables=["question", "datetime"],
			),
			JsonOutputParser(),
		)

	def answer_grader(self) -> RunnableSequence:
		return self._create_agent(
            PromptTemplate(
                template='''
                    You are a grader assessing whether an 
				    answer is useful to resolve a question. Give a binary score 'yes' or 'no' to indicate whether the answer is 
				    useful to resolve a question. Provide the binary score in JSON format as 'score': "<yes/no>" and no preamble or explanation.
					Here is the answer:
				    ```
				    {generation} 
				    ```
				    Here is the question: 
				    ```
				    {question}
				    ```
				    You should be aware of today's date to help you answer questions that require current information.
					Here is today's date and time (Timezone: UTC): `{datetime}`
				''',
                input_variables=["generation", "question", "datetime"],
            ),
            JsonOutputParser(),
        )