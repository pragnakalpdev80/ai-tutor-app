import json
from django.shortcuts import render
from django.http import JsonResponse, HttpResponse
from django.views.generic import View

from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

from .tutor import TutorSystem
from .models import ReportChunk

class TutorView(View):
    def get(self, request, *args, **kwargs):
        history = request.session.get('chat_history', [])
        current_subject = request.session.get('current_subject', 'Other')
        hint_dict = request.session.get('hint_counter', {})
        current_hints = hint_dict.get(current_subject, 0)
        
        context = {
            'chat_history': history,
            'current_subject': current_subject,
            'hints_used': current_hints
        }
        return render(request, 'api/index.html', context)

    def post(self, request, *args, **kwargs):
        try:
            data = json.loads(request.body)
            user_input = data.get('message', '').strip()
            
            if not user_input:
                return JsonResponse({'error': 'Message cannot be empty.'}, status=400)

            tutor = TutorSystem(session=request.session)

            if user_input.lower() == "report":
                response_text = tutor.finalize_report()
            else:
                response_text = tutor.chat(user_input)

            tutor.save_state()

            return JsonResponse({
                'response': response_text,
                'current_subject': tutor.current_subject,
                'hint_counter': tutor.hint_counter.get(tutor.current_subject, 0)
            }, status=200)

        except Exception as e:
            return JsonResponse({'error': str(e)}, status=500)


class DownloadReportView(View):
    def get(self, request, *args, **kwargs):
        session_id = request.session.get('session_id')
        if not session_id:
            return HttpResponse("No session found.", status=400)

        chunks = ReportChunk.objects.filter(session_id=session_id).order_by('timestamp')
        
        if not chunks.exists():
            return HttpResponse("No questions answered yet to generate a report.", status=404)

        response = HttpResponse(content_type='application/pdf')
        response['Content-Disposition'] = 'attachment; filename="AI_Tutor_Report.pdf"'
        
        doc = SimpleDocTemplate(response, pagesize=letter)
        styles = getSampleStyleSheet()
        flowables = []
        
        flowables.append(Paragraph("Socratic AI Tutor - Final Performance Report", styles['Title']))
        flowables.append(Spacer(1, 20))
        
        for i, chunk in enumerate(chunks, 1):
            flowables.append(Paragraph(f"Batch {i}", styles['Heading2']))
            clean_text = chunk.chunk_text.replace('\n', '<br/>')
            flowables.append(Paragraph(clean_text, styles['Normal']))
            flowables.append(Spacer(1, 15))
            
        doc.build(flowables)
        return response