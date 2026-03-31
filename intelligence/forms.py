from crispy_forms.bootstrap import StrictButton
from crispy_forms.helper import FormHelper
from crispy_forms.layout import Submit, Layout, Field, Hidden
from django import forms

class CreateProjectForm(forms.Form):
	name = forms.CharField(max_length=100)
	description = forms.CharField(widget=forms.Textarea, required=False, max_length=500)

	def __init__(self, *args, **kwargs):
		super().__init__(*args, **kwargs)
		self.helper = FormHelper()
		self.helper.form_id = 'projectForm'
		self.helper.form_class = 'blueForms'
		self.helper.form_method = 'post'
		self.helper.form_action = '/intelligence/dashboard'

		self.helper.form_class = 'form-horizontal'
		self.helper.label_class = 'col-lg-2'
		self.helper.field_class = 'col-lg-8'
		self.helper.layout = Layout(
			'name',
			Field('description', rows='3'),
			Submit('Create', 'Create', css_class='btn btn-primary'),
		)


class UpdateProjectForm(forms.Form):
	name = forms.CharField(max_length=100)
	description = forms.CharField(widget=forms.Textarea, required=False, max_length=500)

	def __init__(self, *args, **kwargs):
		super().__init__(*args, **kwargs)
		self.helper = FormHelper()
		self.helper.form_id = 'projectForm'
		self.helper.form_class = 'blueForms'
		self.helper.form_method = 'post'

		self.helper.form_class = 'form-horizontal'
		self.helper.label_class = 'col-lg-2'
		self.helper.field_class = 'col-lg-8'
		self.helper.layout = Layout(
			'name',
			Field('description', rows='3'),
			Submit('Update', 'Update', css_class='btn btn-primary'),
		)


class UploadDocumentForm(forms.Form):
	title = forms.CharField(max_length=100)
	document = forms.FileField()

	def __init__(self, *args, **kwargs):
		super().__init__(*args, **kwargs)
		self.helper = FormHelper()
		self.helper.form_id = 'uploadForm'
		self.helper.form_class = 'blueForms'
		self.helper.form_method = 'post'

		self.helper.form_class = 'form-horizontal'
		self.helper.label_class = 'col-lg-2'
		self.helper.field_class = 'col-lg-8'
		self.helper.layout = Layout(
			'title',
			'document',
			Submit('Upload', 'Upload', css_class='btn btn-primary'),
		)

class ProjectQueryForm(forms.Form):
	project_id = forms.IntegerField(widget=forms.HiddenInput())
	query = forms.CharField(max_length=200, widget=forms.TextInput(attrs={'placeholder': 'Enter your query here...'}))

	def __init__(self, *args, **kwargs):
		super().__init__(*args, **kwargs)
		self.helper = FormHelper()
		self.helper.form_id = 'queryForm'
		self.helper.form_class = 'blueForms'
		self.helper.form_method = 'post'

		self.helper.form_class = 'form-horizontal'
		self.helper.label_class = 'col-lg-2'
		self.helper.field_class = 'col-lg-8'
		self.helper.layout = Layout(
			'project_id',
			'query',
			Submit('Submit', 'Query', css_class='btn btn-primary'),
		)