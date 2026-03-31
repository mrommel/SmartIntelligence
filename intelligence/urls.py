from django.urls import path

from intelligence import views
from intelligence.api import HealthCheckView, DocumentIndexView, DocumentView, ProjectQueryView, DocumentAnalyzingView

urlpatterns = [
	path('dashboard', views.dashboard, name='dashboard'),
	# Project detail and update
	path('project/detail/<int:project_id>/<str:project_slug>/', views.project_detail, name='project_detail'),
	path('project/update/<int:project_id>/<str:project_slug>/', views.project_update, name='project_update'),
	# Document upload
	path('project/<int:project_id>/document_upload/', views.document_upload, name='document_upload'),
	path('project/<int:project_id>/document/<int:document_id>', views.document_detail, name='document_detail'),
	# API endpoints
	path('health/', HealthCheckView.as_view()),
	path('document/index', DocumentIndexView.as_view(), name='document_index'),
	path('document/analyze', DocumentAnalyzingView.as_view(), name='document_analyze'),
	path('document/<int:document_id>', DocumentView.as_view()),
	path('project/query', ProjectQueryView.as_view(), name='project_query'),
]
