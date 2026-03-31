from typing import Optional

from django.db import models
from django.db.models import Q
from django.db.models.constraints import CheckConstraint
from django.utils.text import slugify


class Project(models.Model):
	name = models.CharField(max_length=100)
	description = models.TextField(blank=True)

	objects = models.Manager()

	def slug(self) -> str:
		return slugify(self.name)

	def document_count(self) -> int:
		return Document.objects.filter(project=self).count()

	def knowledge(self):
		pass

	def __str__(self):
		return self.name

class FileType(models.TextChoices):
	PDF = 'PDF', 'PDF'
	DOCX = 'DOCX', 'DOCX'
	TXT = 'TXT', 'Text'
	HTML = 'HTML', 'HTML'
	PNG = 'PNG', 'Png Image'
	JPG = 'JPG', 'Jpg Image'

	UNKNOWN = 'UNK', 'Unknown'

class DocumentType(models.TextChoices):
	RECEIPT = 'REC', 'Receipt'
	INVOICE = 'INV', 'Invoice'
	DOCUMENT = 'DOC', 'Document'
	PHOTO = 'PHO', 'Photo'

	UNKNOWN = 'UNK', 'Unknown'


class DocumentTag(models.Model):
	name = models.CharField(max_length=50)

	objects = models.Manager()

	def __str__(self):
		return f"Tag '{self.name}'"


class Document(models.Model):
	project = models.ForeignKey(Project, on_delete=models.CASCADE)
	title = models.CharField(max_length=100)
	document = models.FileField(upload_to='documents/')

	file_type = models.CharField(max_length=4, choices=FileType.choices, default=FileType.UNKNOWN)
	file_size = models.IntegerField(default=0)
	document_type = models.CharField(max_length=3, choices=DocumentType.choices, default=DocumentType.UNKNOWN)

	created_at = models.DateTimeField(auto_now_add=True)
	updated_at = models.DateTimeField(auto_now=True)
	indexed = models.BooleanField(default=False)

	tags = models.ManyToManyField(DocumentTag, blank=True)

	objects = models.Manager()

	def __str__(self):
		return f"Document {self.title} for project: {self.project.name}"

	def location(self) -> Optional['DocumentLocation']:
		return DocumentLocation.objects.filter(document=self).first()

	def date(self) -> Optional['DocumentDate']:
		return DocumentDate.objects.filter(document=self).first()

	def metadata(self):
		return {
			'file_type': self.file_type,
			'file_size': self.file_size,
			'document_type': self.document_type,
			'created_at': self.created_at,
			'updated_at': self.updated_at,
			'indexed': self.indexed,
			'location': self.location(),
			'date': self.date(),
			'tags': list(self.tags.all()),
		}

	class Meta:
		constraints = [
			CheckConstraint(
				condition=Q(file_type__in=FileType.values),
				name="valid_file_type"
			),
			CheckConstraint(
				condition=Q(document_type__in=DocumentType.values),
				name="valid_document_type"
			),
		]


class LocationType(models.TextChoices):
	CITY = 'CIT', 'City'
	COUNTRY = 'COU', 'Country'
	CONTINENT = 'CON', 'Continent'
	REGION = 'REG', 'Region'


class DocumentLocation(models.Model):
	document = models.ForeignKey(Document, on_delete=models.CASCADE)
	location = models.CharField(max_length=100)
	location_type = models.CharField(max_length=3, choices=LocationType.choices, default=LocationType.CITY)
	description = models.TextField(blank=True)

	objects = models.Manager()

	def __str__(self):
		return f"Knowledge for document: {self.document.title}"

	class Meta:
		constraints = [
			CheckConstraint(
				condition=Q(location_type__in=LocationType.values),
				name="valid_location_type")
		]

class DocumentDate(models.Model):
	document = models.ForeignKey(Document, on_delete=models.CASCADE)
	date = models.DateField()
	description = models.TextField(blank=True)

	objects = models.Manager()

	def __str__(self):
		return f"Date for document: {self.document.title}"


class AnnotationType(models.TextChoices):
	COMMENT = 'COM', 'Comment'
	HIGHLIGHT = 'HIG', 'Highlight'
	NOTE = 'NOT', 'Note'
	MAIN_IDEA = 'MAI', 'Main Idea'
	CUSTOMER_FEEDBACK = 'CUS', 'Customer Feedback'
	ADDRESS = 'ADD', 'Address'


class DocumentAnnotation(models.Model):
	document = models.ForeignKey(Document, on_delete=models.CASCADE)
	annotation_type = models.CharField(max_length=3, choices=AnnotationType.choices, default=AnnotationType.COMMENT)
	content = models.TextField()

	objects = models.Manager()

	def __str__(self):
		return f"Annotation '{self.annotation_type}' for document: {self.document.title}"