from django.http import HttpResponse, HttpResponseRedirect, HttpResponseNotAllowed
from django.template import loader

from intelligence.forms import CreateProjectForm, UpdateProjectForm, UploadDocumentForm, ProjectQueryForm
from intelligence.models import Project, Document


def dashboard(request):
	if request.method not in ['POST', 'GET']:
		return HttpResponseNotAllowed(['GET', 'POST'])

	form_errors = []
	if request.method == 'POST':
		form = CreateProjectForm(request.POST)
		if form.is_valid():
			name = form.cleaned_data["name"]
			description = form.cleaned_data['description']

			Project.objects.create(name=name, description=description)
			return HttpResponseRedirect('/intelligence/dashboard')
		else:
			form_errors = form.errors
	else:
		form = CreateProjectForm()

	projects = Project.objects.all()

	template = loader.get_template('intelligence/dashboard.html')
	context = {
		'form': form,
		'form_errors': form_errors,
		#
		'projects': projects,
	}
	return HttpResponse(template.render(context, request))

def project_detail(request, project_id: int, project_slug: str):
	if request.method not in ['GET']:
		return HttpResponseNotAllowed(['GET'])

	try:
		project_obj = Project.objects.get(id=project_id)
	except Project.DoesNotExist:
		return HttpResponse("Project not found", status=404)

	query_form = ProjectQueryForm(initial={'project_id': project_id})
	query_form.helper.form_action = f'javascript:query_project({project_id});'

	documents = Document.objects.filter(project=project_obj)

	template = loader.get_template('intelligence/project_detail.html')
	context = {
		'project': project_obj,
		'query_form': query_form,
		'documents': documents,
	}
	return HttpResponse(template.render(context, request))


def project_update(request, project_id: int, project_slug: str):
	if request.method not in ['POST', 'GET']:
		return HttpResponseNotAllowed(['GET', 'POST'])

	if request.method == 'POST':
		form = UpdateProjectForm(request.POST)
		if form.is_valid():
			name = form.cleaned_data["name"]
			description = form.cleaned_data['description']

			try:
				project_obj = Project.objects.get(id=project_id)
			except Project.DoesNotExist:
				return HttpResponse("Project not found", status=404)

			project_obj.name = name
			project_obj.description = description
			project_obj.save()

			# slug may have changed, redirect to the new URL
			project_slug = project_obj.slug()

			return HttpResponseRedirect(f'/intelligence/project/detail/{project_id}/{project_slug}/')
		else:
			return HttpResponse("Invalid form data", status=400)
	else:
		try:
			project_obj = Project.objects.get(id=project_id)
		except Project.DoesNotExist:
			return HttpResponse("Project not found", status=404)

		projectdata = {'project_id': project_obj.id, 'name': project_obj.name, 'description': project_obj.description}
		project_form = UpdateProjectForm(initial=projectdata)
		project_form.helper.form_action = f'/intelligence/project/update/{project_id}/{project_slug}/'

	template = loader.get_template('intelligence/project_update.html')
	context = {
		'project': project_obj,
		'project_form': project_form,
	}
	return HttpResponse(template.render(context, request))

def document_upload(request, project_id: int):
	if request.method not in ['POST', 'GET']:
		return HttpResponseNotAllowed(['GET', 'POST'])

	if request.method == 'POST':
		form = UploadDocumentForm(request.POST, request.FILES)
		# print(form)
		if form.is_valid():
			title = form.cleaned_data['title']
			document = form.cleaned_data['document']

			try:
				project_obj = Project.objects.get(id=project_id)
			except Project.DoesNotExist:
				return HttpResponse("Project not found", status=404)

			Document.objects.create(project=project_obj, title=title, document=document)
			return HttpResponseRedirect(f'/intelligence/project/detail/{project_id}/{project_obj.slug()}/')
		else:
			# print(form.errors)
			return HttpResponse("Invalid form data", status=400)

	try:
		project_obj = Project.objects.get(id=project_id)
	except Project.DoesNotExist:
		return HttpResponse("Project not found", status=404)

	projectdata = {'title': ''}
	print(projectdata)
	upload_form = UploadDocumentForm(initial=projectdata)
	upload_form.helper.form_action = f'/intelligence/project/{project_id}/document_upload/'

	template = loader.get_template('intelligence/document_upload.html')
	context = {
		'project': project_obj,
		'form': upload_form,
	}
	return HttpResponse(template.render(context, request))

def document_detail(request, project_id: int, document_id: int):
	if request.method not in ['GET']:
		return HttpResponseNotAllowed(['GET'])

	try:
		document_obj = Document.objects.get(id=document_id)
	except Document.DoesNotExist:
		return HttpResponse("Document not found", status=404)

	if document_obj.project.id != project_id:
		return HttpResponse("Document does not belong to the specified project", status=400)

	metadata = document_obj.metadata()

	template = loader.get_template('intelligence/document_detail.html')
	context = {
		'project': document_obj.project,
		'document': document_obj,
		'metadata': metadata,
	}
	return HttpResponse(template.render(context, request))
