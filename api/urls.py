from django.urls import path
from .views import TutorView, DownloadReportView

urlpatterns = [
    path("", TutorView.as_view(), name="index"),
    path("download-report/", DownloadReportView.as_view(), name="download-report"),
]