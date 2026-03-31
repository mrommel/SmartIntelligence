import datetime
import mimetypes
import os
from typing import Optional

from django.core.files.storage import FileSystemStorage
from django.http import JsonResponse
from langgraph.graph.state import CompiledStateGraph
from rest_framework import generics, status
from rest_framework.parsers import JSONParser
from rest_framework.response import Response
from rest_framework.views import APIView

from intelligence.analyzing import extract_document_date, DocumentLocation as AnalyzingDocumentLocation, extract_document_location
from intelligence.models import Document, Project, FileType, DocumentType, LocationType
from intelligence.models import DocumentDate as DocumentDateModel, DocumentLocation as DocumentLocationModel
from intelligence.rag import upload_pdf_document, describe_and_upload_image, document_retriever, delete_document, \
	classify_image_document, DocumentCategory, extract_text_from_image_and_upload, extract_ocr_text
from intelligence.serializers import DocumentSerializer, QueryDocumentsSerializer
from intelligence.utils import blue_bar, run_categorize_text, DocumentCategoryResult
from intelligence.workflow import Workflow, GraphState


class HealthCheckView(APIView):
	def get(self, request):
		return JsonResponse({"status": "ok"})

class DocumentView(APIView):
	queryset = Document.objects.all()
	serializer_class = DocumentSerializer
	parser_classes = (JSONParser,)

	def delete(self, request, *args, **kwargs):
		# print(request.data)
		serializer = self.serializer_class(data=request.data)
		if not serializer.is_valid():
			return Response(serializer.errors, status=400)

		document_id = serializer.validated_data['document_id']

		try:
			document = Document.objects.get(id=document_id)

			delete_document(document.project.pk, document_id)

			document.delete()
			return Response({
				'answer': 'deleted',
				'document_id': document_id
			}, status=status.HTTP_200_OK)
		except Document.DoesNotExist:
			return Response({
				'error': 'Document not found',
				'document_id': document_id
			}, status=status.HTTP_404_NOT_FOUND)


class DocumentIndexView(generics.CreateAPIView):
	queryset = Document.objects.all()
	serializer_class = DocumentSerializer
	parser_classes = (JSONParser, )

	def post(self, request, *args, **kwargs):
		serializer = self.serializer_class(data=request.data)
		if not serializer.is_valid():
			return Response(serializer.errors, status=400)

		document_id = serializer.validated_data['document_id']

		try:
			document = Document.objects.get(id=document_id)
			print('Indexing document: ', document.id)

			fs = FileSystemStorage()
			filename = fs.save(document.document.name, document.document.file)
			uploaded_file_path = fs.path(filename)
			mime_type, _ = mimetypes.guess_type(uploaded_file_path)

			if mime_type == 'image/png' or mime_type == 'image/jpeg':
				category: DocumentCategory = classify_image_document(uploaded_file_path)
				if category == DocumentCategory.DOCUMENT or category == DocumentCategory.INVOICE or category == DocumentCategory.RECEIPT:
					print(f'DEBUG: Extracting text from image document: {uploaded_file_path}')
					extract_text_from_image_and_upload(uploaded_file_path, document.project_id, document.pk)
				elif category == DocumentCategory.PHOTO:
					print(f'DEBUG: Describe and upload image document: {uploaded_file_path}')
					describe_and_upload_image(uploaded_file_path, document.project_id, document.pk)
				else:
					print(f'WARNING: Unsupported image category "{category}" of "{uploaded_file_path}". Skipping upload.')

					# delete file after processing
					fs.delete(filename)

					return JsonResponse({'status': 'error', 'message': f'Unsupported image category "{category}".'}, status=400)
			elif mime_type == 'application/pdf':
				print(f'DEBUG: Upload pdf document: {uploaded_file_path}')
				upload_pdf_document(uploaded_file_path, document.project_id, document.pk)
			else:
				print(
					f'WARNING: Unsupported file type "{mime_type}" of "{uploaded_file_path}". Skipping upload.')

				# delete file after processing
				fs.delete(filename)

				return JsonResponse(
					{'status': 'error', 'message': f'Unsupported file type "{mime_type}".'}, status=400)

			# delete file after processing
			fs.delete(filename)

			print('Document indexed: ', document.id)
			document.indexed = True
			document.save()

			return Response({
				'answer': 'indexed',
				'document_id': document_id
			}, status=status.HTTP_200_OK)
		except Document.DoesNotExist:
			return Response({
				'error': 'Document not found',
				'document_id': document_id
			}, status=status.HTTP_404_NOT_FOUND)

class DocumentAnalyzingView(generics.CreateAPIView):
	queryset = Document.objects.all()
	serializer_class = DocumentSerializer
	parser_classes = (JSONParser, )

	def post(self, request, *args, **kwargs):
		serializer = self.serializer_class(data=request.data)
		if not serializer.is_valid():
			return Response(serializer.errors, status=400)

		document_id = serializer.validated_data['document_id']

		try:
			document = Document.objects.get(id=document_id)
			print('Analyzing document: ', document.id)

			fs = FileSystemStorage()
			filename = fs.save(document.document.name, document.document.file)
			uploaded_file_path = fs.path(filename)
			mime_type, _ = mimetypes.guess_type(uploaded_file_path)
			category: DocumentCategory = DocumentCategory.OTHER

			if mime_type == 'image/png':
				document.file_type = FileType.PNG
				category = classify_image_document(uploaded_file_path)
			elif mime_type == 'image/jpeg':
				document.file_type = FileType.JPG
				category = classify_image_document(uploaded_file_path)
			elif mime_type == 'application/pdf':
				document.file_type = FileType.PDF

				text: Optional[str] = extract_ocr_text(uploaded_file_path)

				if text:
					document_category_result: Optional[DocumentCategoryResult] = run_categorize_text(text)
					if document_category_result:
						category = DocumentCategory(document_category_result.name.lower())
					else:
						print(f'WARNING: Could not categorize text extracted from PDF document "{uploaded_file_path}". Setting category to OTHER.')
						category = DocumentCategory.OTHER

					# find knowledge date and location
					document_date: Optional[datetime.date] = extract_document_date(text)
					# Clear previous date extractions for this document (supports re-analysis)
					DocumentDateModel.objects.filter(document=document).delete()
					if document_date:
						print(f'DEBUG: Extracted document date: {document_date} for document id {document.id}')
						DocumentDateModel.objects.create(
							document=document,
							date=document_date,
							description='Extracted via LLM analysis',
						)
					else:
						print(f'WARNING: No document date extracted for document id {document.id}')

					document_location: Optional[AnalyzingDocumentLocation] = extract_document_location(text)
					# Clear previous location extractions for this document (supports re-analysis)
					DocumentLocationModel.objects.filter(document=document).delete()
					if document_location:
						print(f'DEBUG: Extracted document location: {document_location} for document id {document.id}')

						# Map analyzing.py location_type string to Django LocationType code
						location_type_map = {
							'City': LocationType.CITY,
							'Country': LocationType.COUNTRY,
							'Continent': LocationType.CONTINENT,
							'Region': LocationType.REGION,
						}
						db_location_type = location_type_map.get(document_location.location_type, LocationType.CITY)

						DocumentLocationModel.objects.create(
							document=document,
							location=document_location.location,
							location_type=db_location_type,
							description=document_location.description,
						)
					else:
						print(f'WARNING: No document location extracted for document id {document.id}')
				else:
					print(f'WARNING: No text extracted from PDF document "{uploaded_file_path}". Setting category to OTHER.')
					category = DocumentCategory.OTHER
			else:
				print(f'WARNING: Unsupported file type "{mime_type}". Setting document file type to UNKNOWN.')
				document.file_type = FileType.UNKNOWN

			document.file_size = os.path.getsize(uploaded_file_path)

			if category == DocumentCategory.DOCUMENT:
				document.document_type = DocumentType.DOCUMENT
			elif category == DocumentCategory.INVOICE:
				document.document_type = DocumentType.INVOICE
			elif category == DocumentCategory.RECEIPT:
				document.document_type = DocumentType.RECEIPT
			elif category == DocumentCategory.PHOTO:
				document.document_type = DocumentType.PHOTO
			else:
				print(f'WARNING: Unsupported image category "{category}". Setting document type to UNKNOWN.')
				document.document_type = DocumentType.UNKNOWN

			# delete file after processing
			fs.delete(filename)

			print('Document analyzed: ', document.id)
			document.save()

			return Response({
				'answer': 'analyzed',
				'document_id': document_id
			}, status=status.HTTP_200_OK)
		except Document.DoesNotExist:
			return Response({
				'error': 'Document not found',
				'document_id': document_id
			}, status=status.HTTP_404_NOT_FOUND)


class ProjectQueryView(APIView):
	serializer_class = QueryDocumentsSerializer
	parser_classes = (JSONParser, )

	def post(self, request, *args, **kwargs):
		serializer = self.serializer_class(data=request.data)
		if not serializer.is_valid():
			return Response(serializer.errors, status=400)

		project_id = serializer.validated_data['project_id']
		query = serializer.validated_data['query']

		if not project_id or not query:
			return Response({'error': 'project_id and query are required.'}, status=400)

		try:
			Project.objects.get(id=project_id)
		except Project.DoesNotExist:
			return Response({'error': 'Project not found.'}, status=404)

		retriever = document_retriever(project_id)

		workflow = Workflow(retriever)
		graph: CompiledStateGraph = workflow.build()

		answer = ''
		retries = 5

		state = GraphState(
			question=query,
			generation='',
			web_search='',
			documents=[],
			count=0,
			retries=retries
		)

		print(f'DEBUG: Starting query processing for project_id={project_id} with query="{query}"')
		for chunk in blue_bar(graph.stream(state), 9, 'Processing Query'):
			if 'generate' in chunk:
				generate_response = chunk['generate']
				if 'generation' in generate_response:
					answer = generate_response['generation']
		print(f'DEBUG: Final answer: {answer}')

		return Response({
			'project_id': project_id,
			'query': query,
			'answer': answer
		}, status=status.HTTP_200_OK)