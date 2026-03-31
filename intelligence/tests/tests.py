import datetime
from unittest.mock import patch, MagicMock

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
from rest_framework import status
from rest_framework.test import APIClient

from intelligence.analyzing import DocumentLocation as AnalyzingDocumentLocation
from intelligence.models import (
	Project, Document, DocumentDate, DocumentLocation,
	DocumentType, FileType, LocationType,
)
from intelligence.rag import DocumentCategory
from intelligence.utils import DocumentCategoryResult


# ---------------------------------------------------------------------------
# Helper factory
# ---------------------------------------------------------------------------

def _make_pdf_bytes() -> bytes:
	"""Return minimal valid PDF bytes."""
	return b'%PDF-1.4 fake content'


def _create_project(name: str = 'Test Project', description: str = '') -> Project:
	return Project.objects.create(name=name, description=description)


def _create_document(project: Project, title: str = 'test.pdf', filename: str = 'test.pdf') -> Document:
	file = SimpleUploadedFile(filename, _make_pdf_bytes(), content_type='application/pdf')
	return Document.objects.create(project=project, title=title, document=file)


# ===========================================================================
# HealthCheckView
# ===========================================================================

class HealthCheckViewTests(TestCase):

	def setUp(self):
		self.client = APIClient()

	def test_health_check_returns_ok(self):
		response = self.client.get('/intelligence/health/')
		self.assertEqual(response.status_code, status.HTTP_200_OK)
		self.assertEqual(response.json(), {'status': 'ok'})

	def test_health_check_post_not_allowed(self):
		response = self.client.post('/intelligence/health/')
		self.assertEqual(response.status_code, status.HTTP_405_METHOD_NOT_ALLOWED)


# ===========================================================================
# DocumentView – DELETE
# ===========================================================================

class DocumentViewDeleteTests(TestCase):

	def setUp(self):
		self.client = APIClient()
		self.project = _create_project()
		self.document = _create_document(self.project)

	# --- validation ----------------------------------------------------------

	def test_delete_missing_document_id_returns_400(self):
		response = self.client.delete(
			f'/intelligence/document/{self.document.id}',
			data={},
			format='json',
		)
		self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

	def test_delete_invalid_document_id_type_returns_400(self):
		response = self.client.delete(
			f'/intelligence/document/{self.document.id}',
			data={'document_id': 'abc'},
			format='json',
		)
		self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

	# --- not found -----------------------------------------------------------

	@patch('intelligence.api.delete_document')
	def test_delete_nonexistent_document_returns_404(self, mock_delete_doc):
		response = self.client.delete(
			'/intelligence/document/99999',
			data={'document_id': 99999},
			format='json',
		)
		self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)
		self.assertIn('error', response.data)
		mock_delete_doc.assert_not_called()

	# --- happy path ----------------------------------------------------------

	@patch('intelligence.api.delete_document')
	def test_delete_document_success(self, mock_delete_doc):
		doc_id = self.document.id
		response = self.client.delete(
			f'/intelligence/document/{doc_id}',
			data={'document_id': doc_id},
			format='json',
		)
		self.assertEqual(response.status_code, status.HTTP_200_OK)
		self.assertEqual(response.data['answer'], 'deleted')
		self.assertEqual(response.data['document_id'], doc_id)
		self.assertFalse(Document.objects.filter(id=doc_id).exists())
		mock_delete_doc.assert_called_once_with(self.project.pk, doc_id)

	@patch('intelligence.api.delete_document')
	def test_delete_removes_related_date_and_location(self, mock_delete_doc):
		"""Deleting a document cascades to related DocumentDate / DocumentLocation."""
		DocumentDate.objects.create(document=self.document, date=datetime.date(2025, 6, 1))
		DocumentLocation.objects.create(document=self.document, location='Berlin', location_type=LocationType.CITY)
		doc_id = self.document.id

		self.client.delete(
			f'/intelligence/document/{doc_id}',
			data={'document_id': doc_id},
			format='json',
		)

		self.assertEqual(DocumentDate.objects.filter(document_id=doc_id).count(), 0)
		self.assertEqual(DocumentLocation.objects.filter(document_id=doc_id).count(), 0)


# ===========================================================================
# DocumentIndexView – POST
# ===========================================================================

class DocumentIndexViewTests(TestCase):

	def setUp(self):
		self.client = APIClient()
		self.project = _create_project()
		self.document = _create_document(self.project)

	# --- validation ----------------------------------------------------------

	def test_index_missing_document_id_returns_400(self):
		response = self.client.post('/intelligence/document/index', data={}, format='json')
		self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

	# --- not found -----------------------------------------------------------

	def test_index_nonexistent_document_returns_404(self):
		response = self.client.post(
			'/intelligence/document/index',
			data={'document_id': 99999},
			format='json',
		)
		self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)

	# --- PDF happy path ------------------------------------------------------

	@patch('intelligence.api.upload_pdf_document')
	def test_index_pdf_document_success(self, mock_upload_pdf):
		doc_id = self.document.id
		response = self.client.post(
			'/intelligence/document/index',
			data={'document_id': doc_id},
			format='json',
		)
		self.assertEqual(response.status_code, status.HTTP_200_OK)
		self.assertEqual(response.data['answer'], 'indexed')
		self.assertEqual(response.data['document_id'], doc_id)
		mock_upload_pdf.assert_called_once()

		self.document.refresh_from_db()
		self.assertTrue(self.document.indexed)

	# --- image document (invoice) --------------------------------------------

	@patch('intelligence.api.extract_text_from_image_and_upload')
	@patch('intelligence.api.classify_image_document', return_value=DocumentCategory.INVOICE)
	def test_index_image_invoice_extracts_text(self, mock_classify, mock_extract):
		png_file = SimpleUploadedFile('receipt.png', b'\x89PNG\r\n\x1a\n', content_type='image/png')
		doc = Document.objects.create(project=self.project, title='receipt', document=png_file)

		response = self.client.post(
			'/intelligence/document/index',
			data={'document_id': doc.id},
			format='json',
		)
		self.assertEqual(response.status_code, status.HTTP_200_OK)
		mock_classify.assert_called_once()
		mock_extract.assert_called_once()

		doc.refresh_from_db()
		self.assertTrue(doc.indexed)

	# --- image photo ---------------------------------------------------------

	@patch('intelligence.api.describe_and_upload_image')
	@patch('intelligence.api.classify_image_document', return_value=DocumentCategory.PHOTO)
	def test_index_image_photo_describes_and_uploads(self, mock_classify, mock_describe):
		jpg_file = SimpleUploadedFile('photo.jpg', b'\xff\xd8\xff\xe0', content_type='image/jpeg')
		doc = Document.objects.create(project=self.project, title='photo', document=jpg_file)

		response = self.client.post(
			'/intelligence/document/index',
			data={'document_id': doc.id},
			format='json',
		)
		self.assertEqual(response.status_code, status.HTTP_200_OK)
		mock_describe.assert_called_once()

	# --- unsupported image category ------------------------------------------

	@patch('intelligence.api.classify_image_document', return_value=DocumentCategory.OTHER)
	def test_index_image_unsupported_category_returns_400(self, mock_classify):
		png_file = SimpleUploadedFile('weird.png', b'\x89PNG\r\n\x1a\n', content_type='image/png')
		doc = Document.objects.create(project=self.project, title='weird', document=png_file)

		response = self.client.post(
			'/intelligence/document/index',
			data={'document_id': doc.id},
			format='json',
		)
		self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

		doc.refresh_from_db()
		self.assertFalse(doc.indexed)

	# --- unsupported file type -----------------------------------------------

	def test_index_unsupported_file_type_returns_400(self):
		txt_file = SimpleUploadedFile('readme.txt', b'hello world', content_type='text/plain')
		doc = Document.objects.create(project=self.project, title='readme', document=txt_file)

		response = self.client.post(
			'/intelligence/document/index',
			data={'document_id': doc.id},
			format='json',
		)
		self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

		doc.refresh_from_db()
		self.assertFalse(doc.indexed)


# ===========================================================================
# DocumentAnalyzingView – POST
# ===========================================================================

class DocumentAnalyzingViewTests(TestCase):

	def setUp(self):
		self.client = APIClient()
		self.project = _create_project()
		self.document = _create_document(self.project)

	# --- validation ----------------------------------------------------------

	def test_analyze_missing_document_id_returns_400(self):
		response = self.client.post('/intelligence/document/analyze', data={}, format='json')
		self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

	# --- not found -----------------------------------------------------------

	def test_analyze_nonexistent_document_returns_404(self):
		response = self.client.post(
			'/intelligence/document/analyze',
			data={'document_id': 99999},
			format='json',
		)
		self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)

	# --- PDF with text, category, date, and location -------------------------

	@patch('intelligence.api.extract_document_location')
	@patch('intelligence.api.extract_document_date')
	@patch('intelligence.api.run_categorize_text')
	@patch('intelligence.api.extract_ocr_text')
	def test_analyze_pdf_full_extraction(
		self, mock_ocr, mock_categorize, mock_date, mock_location,
	):
		mock_ocr.return_value = 'Invoice from Berlin dated 2025-06-15'
		mock_categorize.return_value = DocumentCategoryResult(name='Invoice', confidence=0.95)
		mock_date.return_value = datetime.date(2025, 6, 15)
		mock_location.return_value = AnalyzingDocumentLocation(
			location='Berlin', location_type='City', description='Capital of Germany',
		)

		response = self.client.post(
			'/intelligence/document/analyze',
			data={'document_id': self.document.id},
			format='json',
		)

		self.assertEqual(response.status_code, status.HTTP_200_OK)
		self.assertEqual(response.data['answer'], 'analyzed')

		self.document.refresh_from_db()
		self.assertEqual(self.document.file_type, FileType.PDF)
		self.assertEqual(self.document.document_type, DocumentType.INVOICE)
		self.assertGreater(self.document.file_size, 0)

		# Date persisted
		date_obj = DocumentDate.objects.filter(document=self.document).first()
		self.assertIsNotNone(date_obj)
		self.assertEqual(date_obj.date, datetime.date(2025, 6, 15))
		self.assertEqual(date_obj.description, 'Extracted via LLM analysis')

		# Location persisted
		loc_obj = DocumentLocation.objects.filter(document=self.document).first()
		self.assertIsNotNone(loc_obj)
		self.assertEqual(loc_obj.location, 'Berlin')
		self.assertEqual(loc_obj.location_type, LocationType.CITY)
		self.assertEqual(loc_obj.description, 'Capital of Germany')

	# --- PDF re-analysis clears old data -------------------------------------

	@patch('intelligence.api.extract_document_location')
	@patch('intelligence.api.extract_document_date')
	@patch('intelligence.api.run_categorize_text')
	@patch('intelligence.api.extract_ocr_text')
	def test_analyze_pdf_re_analysis_replaces_old_data(
		self, mock_ocr, mock_categorize, mock_date, mock_location,
	):
		# Pre-populate old extracted data
		DocumentDate.objects.create(
			document=self.document, date=datetime.date(2024, 1, 1), description='Old',
		)
		DocumentLocation.objects.create(
			document=self.document, location='Munich', location_type=LocationType.CITY,
		)

		mock_ocr.return_value = 'Receipt from Hamburg dated 2025-12-01'
		mock_categorize.return_value = DocumentCategoryResult(name='Receipt', confidence=0.9)
		mock_date.return_value = datetime.date(2025, 12, 1)
		mock_location.return_value = AnalyzingDocumentLocation(
			location='Hamburg', location_type='City', description='Port city',
		)

		response = self.client.post(
			'/intelligence/document/analyze',
			data={'document_id': self.document.id},
			format='json',
		)
		self.assertEqual(response.status_code, status.HTTP_200_OK)

		# Only one date — old one replaced
		dates = DocumentDate.objects.filter(document=self.document)
		self.assertEqual(dates.count(), 1)
		self.assertEqual(dates.first().date, datetime.date(2025, 12, 1))

		# Only one location — old one replaced
		locations = DocumentLocation.objects.filter(document=self.document)
		self.assertEqual(locations.count(), 1)
		self.assertEqual(locations.first().location, 'Hamburg')

	# --- PDF with no date / no location extracted ----------------------------

	@patch('intelligence.api.extract_document_location', return_value=None)
	@patch('intelligence.api.extract_document_date', return_value=None)
	@patch('intelligence.api.run_categorize_text')
	@patch('intelligence.api.extract_ocr_text')
	def test_analyze_pdf_no_date_no_location(
		self, mock_ocr, mock_categorize, mock_date, mock_location,
	):
		mock_ocr.return_value = 'Some generic text'
		mock_categorize.return_value = DocumentCategoryResult(name='Document', confidence=0.8)

		response = self.client.post(
			'/intelligence/document/analyze',
			data={'document_id': self.document.id},
			format='json',
		)
		self.assertEqual(response.status_code, status.HTTP_200_OK)
		self.assertEqual(DocumentDate.objects.filter(document=self.document).count(), 0)
		self.assertEqual(DocumentLocation.objects.filter(document=self.document).count(), 0)

		self.document.refresh_from_db()
		self.assertEqual(self.document.document_type, DocumentType.DOCUMENT)

	# --- PDF with no OCR text ------------------------------------------------

	@patch('intelligence.api.extract_ocr_text', return_value=None)
	def test_analyze_pdf_no_text_sets_category_other(self, mock_ocr):
		response = self.client.post(
			'/intelligence/document/analyze',
			data={'document_id': self.document.id},
			format='json',
		)
		self.assertEqual(response.status_code, status.HTTP_200_OK)

		self.document.refresh_from_db()
		self.assertEqual(self.document.file_type, FileType.PDF)
		self.assertEqual(self.document.document_type, DocumentType.UNKNOWN)

	# --- PDF with text but categorize returns None ---------------------------

	@patch('intelligence.api.extract_document_location', return_value=None)
	@patch('intelligence.api.extract_document_date', return_value=None)
	@patch('intelligence.api.run_categorize_text', return_value=None)
	@patch('intelligence.api.extract_ocr_text', return_value='some text')
	def test_analyze_pdf_categorize_returns_none(
		self, mock_ocr, mock_categorize, mock_date, mock_location,
	):
		response = self.client.post(
			'/intelligence/document/analyze',
			data={'document_id': self.document.id},
			format='json',
		)
		self.assertEqual(response.status_code, status.HTTP_200_OK)

		self.document.refresh_from_db()
		self.assertEqual(self.document.document_type, DocumentType.UNKNOWN)

	# --- Image analysis (PNG) ------------------------------------------------

	@patch('intelligence.api.classify_image_document', return_value=DocumentCategory.RECEIPT)
	def test_analyze_png_image_sets_file_type_and_category(self, mock_classify):
		png_file = SimpleUploadedFile('scan.png', b'\x89PNG\r\n\x1a\n', content_type='image/png')
		doc = Document.objects.create(project=self.project, title='scan', document=png_file)

		response = self.client.post(
			'/intelligence/document/analyze',
			data={'document_id': doc.id},
			format='json',
		)
		self.assertEqual(response.status_code, status.HTTP_200_OK)

		doc.refresh_from_db()
		self.assertEqual(doc.file_type, FileType.PNG)
		self.assertEqual(doc.document_type, DocumentType.RECEIPT)

	# --- Image analysis (JPEG) -----------------------------------------------

	@patch('intelligence.api.classify_image_document', return_value=DocumentCategory.PHOTO)
	def test_analyze_jpeg_image_sets_file_type_and_category(self, mock_classify):
		jpg_file = SimpleUploadedFile('photo.jpg', b'\xff\xd8\xff\xe0', content_type='image/jpeg')
		doc = Document.objects.create(project=self.project, title='photo', document=jpg_file)

		response = self.client.post(
			'/intelligence/document/analyze',
			data={'document_id': doc.id},
			format='json',
		)
		self.assertEqual(response.status_code, status.HTTP_200_OK)

		doc.refresh_from_db()
		self.assertEqual(doc.file_type, FileType.JPG)
		self.assertEqual(doc.document_type, DocumentType.PHOTO)

	# --- Unsupported file type -----------------------------------------------

	def test_analyze_unsupported_file_type(self):
		txt_file = SimpleUploadedFile('notes.txt', b'hello', content_type='text/plain')
		doc = Document.objects.create(project=self.project, title='notes', document=txt_file)

		response = self.client.post(
			'/intelligence/document/analyze',
			data={'document_id': doc.id},
			format='json',
		)
		self.assertEqual(response.status_code, status.HTTP_200_OK)

		doc.refresh_from_db()
		self.assertEqual(doc.file_type, FileType.UNKNOWN)
		self.assertEqual(doc.document_type, DocumentType.UNKNOWN)

	# --- Location type mapping -----------------------------------------------

	@patch('intelligence.api.extract_document_location')
	@patch('intelligence.api.extract_document_date', return_value=None)
	@patch('intelligence.api.run_categorize_text')
	@patch('intelligence.api.extract_ocr_text')
	def test_analyze_maps_all_location_types(
		self, mock_ocr, mock_categorize, mock_date, mock_location,
	):
		"""Verify that every Pydantic location_type string maps correctly to the Django LocationType code."""
		type_pairs = [
			('City', LocationType.CITY),
			('Country', LocationType.COUNTRY),
			('Continent', LocationType.CONTINENT),
			('Region', LocationType.REGION),
		]
		for pydantic_type, django_type in type_pairs:
			with self.subTest(location_type=pydantic_type):
				mock_ocr.return_value = 'text'
				mock_categorize.return_value = DocumentCategoryResult(name='Document', confidence=0.8)
				mock_location.return_value = AnalyzingDocumentLocation(
					location='Somewhere', location_type=pydantic_type, description='desc',
				)

				self.client.post(
					'/intelligence/document/analyze',
					data={'document_id': self.document.id},
					format='json',
				)

				loc = DocumentLocation.objects.filter(document=self.document).first()
				self.assertIsNotNone(loc)
				self.assertEqual(loc.location_type, django_type)

	# --- All document categories mapped correctly ----------------------------

	@patch('intelligence.api.extract_document_location', return_value=None)
	@patch('intelligence.api.extract_document_date', return_value=None)
	@patch('intelligence.api.extract_ocr_text')
	@patch('intelligence.api.run_categorize_text')
	def test_analyze_pdf_document_type_mapping(
		self, mock_categorize, mock_ocr, mock_date, mock_location,
	):
		"""Each DocumentCategoryResult.name maps to the correct DocumentType."""
		mappings = [
			('Invoice', DocumentType.INVOICE),
			('Receipt', DocumentType.RECEIPT),
			('Document', DocumentType.DOCUMENT),
			('Photo', DocumentType.PHOTO),
		]
		for category_name, expected_type in mappings:
			with self.subTest(category=category_name):
				mock_ocr.return_value = 'text'
				mock_categorize.return_value = DocumentCategoryResult(
					name=category_name, confidence=0.9,
				)

				self.client.post(
					'/intelligence/document/analyze',
					data={'document_id': self.document.id},
					format='json',
				)

				self.document.refresh_from_db()
				self.assertEqual(self.document.document_type, expected_type)


# ===========================================================================
# ProjectQueryView – POST
# ===========================================================================

class ProjectQueryViewTests(TestCase):

	def setUp(self):
		self.client = APIClient()
		self.project = _create_project()

	# --- validation ----------------------------------------------------------

	def test_query_missing_fields_returns_400(self):
		response = self.client.post('/intelligence/project/query', data={}, format='json')
		self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

	def test_query_missing_query_field_returns_400(self):
		response = self.client.post(
			'/intelligence/project/query',
			data={'project_id': self.project.id},
			format='json',
		)
		self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

	def test_query_missing_project_id_returns_400(self):
		response = self.client.post(
			'/intelligence/project/query',
			data={'query': 'What is this?'},
			format='json',
		)
		self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

	# --- not found -----------------------------------------------------------

	@patch('intelligence.api.document_retriever')
	def test_query_nonexistent_project_returns_404(self, mock_retriever):
		response = self.client.post(
			'/intelligence/project/query',
			data={'project_id': 99999, 'query': 'hello'},
			format='json',
		)
		self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)
		self.assertIn('error', response.data)
		mock_retriever.assert_not_called()

	# --- query too long ------------------------------------------------------

	def test_query_exceeds_max_length_returns_400(self):
		response = self.client.post(
			'/intelligence/project/query',
			data={'project_id': self.project.id, 'query': 'x' * 201},
			format='json',
		)
		self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

	# --- happy path ----------------------------------------------------------

	@patch('intelligence.api.Workflow')
	@patch('intelligence.api.document_retriever')
	@patch('intelligence.api.blue_bar')
	def test_query_returns_generated_answer(self, mock_bar, mock_retriever, mock_workflow_cls):
		# Set up the mock workflow to yield a generate chunk
		mock_graph = MagicMock()
		mock_graph.stream.return_value = [
			{'generate': {'generation': 'The answer is 42.'}},
		]
		mock_workflow_instance = MagicMock()
		mock_workflow_instance.build.return_value = mock_graph
		mock_workflow_cls.return_value = mock_workflow_instance
		# blue_bar just passes through the iterable
		mock_bar.side_effect = lambda iterable, *a, **kw: iterable

		response = self.client.post(
			'/intelligence/project/query',
			data={'project_id': self.project.id, 'query': 'What is the meaning?'},
			format='json',
		)

		self.assertEqual(response.status_code, status.HTTP_200_OK)
		self.assertEqual(response.data['answer'], 'The answer is 42.')
		self.assertEqual(response.data['project_id'], self.project.id)
		self.assertEqual(response.data['query'], 'What is the meaning?')

	@patch('intelligence.api.Workflow')
	@patch('intelligence.api.document_retriever')
	@patch('intelligence.api.blue_bar')
	def test_query_empty_generation_returns_empty_answer(self, mock_bar, mock_retriever, mock_workflow_cls):
		"""If the workflow produces no 'generate' chunks the answer is empty."""
		mock_graph = MagicMock()
		mock_graph.stream.return_value = [{'retrieve': {'documents': []}}]
		mock_workflow_instance = MagicMock()
		mock_workflow_instance.build.return_value = mock_graph
		mock_workflow_cls.return_value = mock_workflow_instance
		mock_bar.side_effect = lambda iterable, *a, **kw: iterable

		response = self.client.post(
			'/intelligence/project/query',
			data={'project_id': self.project.id, 'query': 'anything'},
			format='json',
		)

		self.assertEqual(response.status_code, status.HTTP_200_OK)
		self.assertEqual(response.data['answer'], '')

	@patch('intelligence.api.Workflow')
	@patch('intelligence.api.document_retriever')
	@patch('intelligence.api.blue_bar')
	def test_query_multiple_generate_chunks_uses_last(self, mock_bar, mock_retriever, mock_workflow_cls):
		"""When several generate chunks arrive the last one wins."""
		mock_graph = MagicMock()
		mock_graph.stream.return_value = [
			{'generate': {'generation': 'first'}},
			{'generate': {'generation': 'second'}},
		]
		mock_workflow_instance = MagicMock()
		mock_workflow_instance.build.return_value = mock_graph
		mock_workflow_cls.return_value = mock_workflow_instance
		mock_bar.side_effect = lambda iterable, *a, **kw: iterable

		response = self.client.post(
			'/intelligence/project/query',
			data={'project_id': self.project.id, 'query': 'tell me'},
			format='json',
		)

		self.assertEqual(response.status_code, status.HTTP_200_OK)
		self.assertEqual(response.data['answer'], 'second')


# ===========================================================================
# Serializer edge-case tests (exercised through the API)
# ===========================================================================

class SerializerValidationTests(TestCase):

	def setUp(self):
		self.client = APIClient()

	def test_document_serializer_rejects_missing_document_id(self):
		response = self.client.post('/intelligence/document/index', data={}, format='json')
		self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
		self.assertIn('document_id', response.data)

	def test_query_serializer_rejects_empty_query(self):
		project = _create_project()
		response = self.client.post(
			'/intelligence/project/query',
			data={'project_id': project.id, 'query': ''},
			format='json',
		)
		self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
		self.assertIn('query', response.data)

	def test_document_serializer_rejects_float_id(self):
		response = self.client.post(
			'/intelligence/document/analyze',
			data={'document_id': 1.5},
			format='json',
		)
		self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
