import uuid
from django.db import models

class StudentReportDetails(models.Model):
    session_id = models.UUIDField(default=uuid.uuid4)
    subject = models.CharField(max_length=50)
    question = models.TextField()
    result = models.CharField(max_length=50)
    hints = models.IntegerField()
    is_reported = models.BooleanField(default=False)
    timestamp = models.DateTimeField(auto_now_add=True, db_index=True)

    def __str__(self):
        return str(self.session_id)

class ReportChunk(models.Model):
    session_id = models.UUIDField()
    chunk_text = models.TextField()
    timestamp = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.session_id} - {self.timestamp}"