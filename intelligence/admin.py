from django.contrib import admin

from intelligence.models import Project, Document

class DocumentInlineAdmin(admin.TabularInline):
	model = Document
	extra = 1
	fields = ('title', 'document', 'indexed', 'created_at', 'updated_at')
	readonly_fields = ('created_at', 'updated_at')

@admin.register(Project)
class ProjectAdmin(admin.ModelAdmin):
	list_display = ('name', 'description')
	search_fields = ('name',)
	inlines = [DocumentInlineAdmin]

@admin.register(Document)
class DocumentAdmin(admin.ModelAdmin):
	fields = ('project', 'title', 'document', 'indexed', 'created_at', 'updated_at')
	readonly_fields = ('created_at', 'updated_at')
	list_display = ('title', 'project', 'indexed')
	list_filter = ('indexed',)
	search_fields = ('title', 'project__name')
