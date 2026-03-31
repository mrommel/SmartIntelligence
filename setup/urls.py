"""
URL configuration for setup project.

The `urlpatterns` list routes URLs to views. For more information please see:
    https://docs.djangoproject.com/en/6.0/topics/http/urls/
Examples:
Function views
    1. Add an import:  from my_app import views
    2. Add a URL to urlpatterns:  path('', views.home, name='home')
Class-based views
    1. Add an import:  from other_app.views import Home
    2. Add a URL to urlpatterns:  path('', Home.as_view(), name='home')
Including another URLconf
    1. Import the include() function: from django.urls import include, path
    2. Add a URL to urlpatterns:  path('blog/', include('blog.urls'))
"""
import django
from django.contrib import admin
from django.conf.urls.static import static
from django.urls import include, path
from django.views.generic import RedirectView

from setup import settings

urlpatterns = ([
    path('admin/', admin.site.urls),
	# intelligence
	path('favicon.ico', RedirectView.as_view(url='/static/images/icons/favicon.ico', permanent=True)),
	path('.well-known/appspecific/com.chrome.devtools.json',RedirectView.as_view(url='/static/devtools.json', permanent=True)),
	path('', RedirectView.as_view(url='intelligence/dashboard', permanent=True), name='dashboard'),
	path("intelligence/", include("intelligence.urls")),
] +
	static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT) +
	static(django.conf.settings.STATIC_URL, document_root=django.conf.settings.STATIC_ROOT))

