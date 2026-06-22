import os
import uuid
import logging
from typing import Literal
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, messages_to_dict, messages_from_dict

from .models import StudentReportDetails, ReportChunk

logger = logging.getLogger(__name__)

@tool
def math(query: str):
    """Invokes [math] to resolve mathematical calculations and rules."""
    return "Math context: Data retrieved from mathematical ruleset."

@tool
def science(query: str):
    """Invokes [science] to retrieve from science database."""
    return "Science context: Data retrieved from science database."

@tool
def history(query: str):
    """Invokes [history] to retrieve from historical timeline."""
    return "History context: Data retrieved from historical timeline."

@tool
def english(query: str):
    """Invokes [english] to retrieve from english grammar ruleset."""
    return "English context: Data retrieved from english grammar ruleset."

class StudentQuestionEvaluation(BaseModel):
    is_correct: bool = Field(description="True ONLY if the question is strictly about Math, Science, History, or English.")
    subject: Literal["Math", "Science", "History", "English", "Other"] = Field(description="The subject of the student's question.")
    resume_subject: bool = Field(description="True if the user is simply asking to return to a previous subject.")

class Evaluation(BaseModel):
    is_correct: bool = Field(description="True if the student's answer is correct.")
    reason: str = Field(description="Why the answer passed or failed the check.")

class UserReply(BaseModel):
    is_new_question: bool = Field(description="True if the user is asking a new question or changing the topic.")

class TutorSystem:
    def __init__(self, session):
        self.session = session
        
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found in environment.")

        # Load State from Django Session
        self.session_id = session.get('session_id', str(uuid.uuid4()))
        self.hint_counter = session.get('hint_counter', {"Math": 0, "Science": 0, "History": 0, "English": 0, "Other": 0})
        self.current_subject = session.get('current_subject', "Other")
        self.active_questions = session.get('active_questions', {"Math": "", "Science": "", "History": "", "English": "", "Other": ""})
        self.waiting_for_answer = session.get('waiting_for_answer', {"Math": False, "Science": False, "History": False, "English": False, "Other": False})
        
        history_dicts = session.get('chat_history', [])
        self.chat_history = messages_from_dict(history_dicts)

        try:
            self.model = ChatGroq(model="openai/gpt-oss-120b", temperature=0.3, api_key=api_key, max_tokens=2000)
        except Exception as e:
            logger.error(f"Failed to initialize Groq client: {e}")

        self.tools = [math, science, history, english]
        self.question_verification = self.model.with_structured_output(StudentQuestionEvaluation)
        self.evaluator_model = self.model.with_structured_output(Evaluation)
        self.user_reply = self.model.with_structured_output(UserReply)

    def save_state(self):
        """Saves current memory back to the Django session."""
        self.session['session_id'] = self.session_id
        self.session['hint_counter'] = self.hint_counter
        self.session['current_subject'] = self.current_subject
        self.session['active_questions'] = self.active_questions
        self.session['waiting_for_answer'] = self.waiting_for_answer
        self.session['chat_history'] = messages_to_dict(self.chat_history)
        self.session.modified = True

    def handle_subject_switch(self, user_input: str):
        clean_in = user_input.strip().lower()
        subjects = {"math": "Math", "mathematics": "Math", "maths": "Math", "science": "Science", "history": "History", "english": "English", "grammar": "English"}
        
        if clean_in in subjects:
            return subjects[clean_in]
            
        switch_phrases = ["resume", "switch", "change", "return", "go to", "let's do", "start", "back to"]
        if len(clean_in.split()) <= 7:
            for phrase in switch_phrases:
                if phrase in clean_in:
                    for alias, exact_subj in subjects.items():
                        if alias in clean_in:
                            return exact_subj
        return None

    def chat(self, user_input: str):
        switched_subj = self.handle_subject_switch(user_input)

        if switched_subj:
            self.current_subject = switched_subj
            if self.waiting_for_answer[switched_subj]:
                response = f"[System: Resuming {switched_subj}]\n\nQuestion: {self.active_questions[switched_subj]}"
            else:
                response = f"[System: Switched to {switched_subj}]\nThere is no active question for {switched_subj}. What would you like to ask?"
            self.update_history(user_input, response)
            self.save_state()
            return response

        is_new = False
        if self.waiting_for_answer[self.current_subject]:
            clean_input = user_input.strip().lower()
            short_answers = ["yes", "no", "ok", "i don't know", "idk", "not sure", "yep", "nope"]
            if clean_input in short_answers or clean_input.replace(".", "").isnumeric():
                pass 
            else:
                reply_prompt = (
                    f"Tutor asked: '{self.active_questions[self.current_subject]}'\n"
                    f"Student replied: '{user_input}'\n"
                    "Analyze the student's reply. Is the student asking a new question or changing the topic?\n"
                    "Your ONLY job is to output the requested structured data. DO NOT explain your reasoning."
                )
                try:
                    check_is_question = self.user_reply.invoke(reply_prompt)
                    if check_is_question.is_new_question:
                        is_new = True
                except Exception as e:
                    logger.error(f"[System Error]: {e}")

        if not self.waiting_for_answer[self.current_subject] or is_new:
            response = self.generate(user_input=user_input)
        else:
            response = self.evaluate_student(student_answer=user_input)
        
        self.update_history(user_input, response)
        self.save_state()
        return response

    def update_history(self, user_message, ai_message):
        self.chat_history.append(HumanMessage(content=user_message))
        self.chat_history.append(AIMessage(content=ai_message))

    def generate(self, user_input: str):
        check_prompt = f"Analyze this input: '{user_input}'. Is this a legitimate question about Math, Science, History, or English Grammar? Also identify the exact subject and if the user is just asking to resume."
        try:
            question_verify = self.question_verification.invoke(check_prompt)
            if not question_verify.is_correct and not question_verify.resume_subject:
                return "I am a specialized tutor for Math, Science, History, and English Grammar only."

            new_subject = question_verify.subject
            if self.waiting_for_answer[new_subject]:
                if question_verify.resume_subject:
                    self.current_subject = new_subject
                    return f"[System: Resuming {new_subject}]\n\nQuestion: {self.active_questions[new_subject]}"
                else:
                    self.hint_counter[new_subject] = 0
                    self.waiting_for_answer[new_subject] = False
            elif question_verify.resume_subject:
                self.current_subject = new_subject
                return f"[System: Switched to {new_subject}]\nThere is no active question for {new_subject}. What would you like to ask?"

            self.current_subject = question_verify.subject
            self.hint_counter[self.current_subject] = 0
        except Exception:
            self.current_subject = "Other"

        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are the best Master Tutor Agent. SYSTEM PROMPT: SOCRATIC INSTRUCTOR.
            You are STRICTLY RESTRICTED to exactly four subjects: Mathematics, Science, History, and English Grammar.
            Generate one question at the end to solve the concept with the proper example without any hint as a question: question."""),
            MessagesPlaceholder(variable_name="chat_history"),
            ("user", "{input}"),
        ])

        self.agent = create_tool_calling_agent(llm=self.model, tools=self.tools, prompt=prompt)
        self.agent_executor = AgentExecutor(agent=self.agent, tools=self.tools, verbose=False)

        try:
            response = self.agent_executor.invoke({"input": user_input, "chat_history": self.chat_history})
            output = response["output"]
            self.active_questions[self.current_subject] = output
            self.waiting_for_answer[self.current_subject] = "question" in output.lower()
            return output
        except Exception as e:
            return "Please resend the message after wait time"

    def check_for_auto_chunk(self):
        """Checks if 10 questions are waiting to be reported. If so, chunks them."""
        unreported = StudentReportDetails.objects.filter(session_id=self.session_id, is_reported=False)
        if unreported.count() >= 10:
            self.generate_chunk(unreported)

    def generate_chunk(self, queryset):
        """Passes a batch of questions to the LLM to summarize, saves it, and marks them complete."""
        data = "\n".join([f"Q: {r.question} | Result: {r.result} | Hints: {r.hints}" for r in queryset])
        report_prompt = f"""You are an Educational Evaluator. Generate a brief performance summary for this batch of questions.
        Metrics: {data}
        Summarize performance, calculate an estimated score out of 100 for this batch, and give brief constructive feedback. Do NOT ask follow-up questions."""
        
        try:
            chunk_text = self.model.invoke(report_prompt).content
            ReportChunk.objects.create(session_id=self.session_id, chunk_text=chunk_text)
            queryset.update(is_reported=True) 
        except Exception as e:
            logger.error(f"Failed to generate chunk: {e}")

    def evaluate_student(self, student_answer):
        active_q = self.active_questions[self.current_subject]
        eval_prompt = f"Question: {active_q}\nAnswer: {student_answer} Is this correct?"
        
        try:
            evaluation = self.evaluator_model.invoke(eval_prompt)
        except Exception:
            evaluation = Evaluation(is_correct=False, reason="Error")

        if evaluation.is_correct:
            StudentReportDetails.objects.create(
                session_id=self.session_id, subject=self.current_subject, question=active_q, 
                result="Correct Answer", hints=self.hint_counter[self.current_subject]
            )
            self.waiting_for_answer[self.current_subject] = False
            self.hint_counter[self.current_subject] = 0
            self.active_questions[self.current_subject] = ""
            
            self.check_for_auto_chunk() # Auto-chunk trigger
            
            return f"Correct Answer!\n{evaluation.reason} \n\nWhat do you want to learn new?"
        
        self.hint_counter[self.current_subject] += 1
        current_hint = self.hint_counter[self.current_subject]
        
        if current_hint == 1:
            hint_instruction = "Give a HARD hint. Just a tiny clue. Do not say the answer."
            result_state = "Wrong Answer"
        elif current_hint == 2:
            hint_instruction = "Give a MEDIUM hint. Give the user the right logic. Do not say the answer."
            result_state = "Wrong Answer"
        elif current_hint == 3:
            hint_instruction = "Give an EASY hint. Give almost all the steps and nearby answer. Do not say the answer."
            result_state = "Wrong Answer"
        else:
            hint_instruction = ""
            result_state = "Failed"

        if result_state == "Failed":
            StudentReportDetails.objects.create(
                session_id=self.session_id, subject=self.current_subject, question=active_q, 
                result=result_state, hints=self.hint_counter[self.current_subject]
            )
            self.waiting_for_answer[self.current_subject] = False
            self.hint_counter[self.current_subject] = 0
            
            solution_prompt = f"Question: {active_q} Give the full correct answer. Do NOT ask any new questions."
            try:
                solution = self.model.invoke(solution_prompt).content
            except Exception:
                solution = "Error fetching solution."
            
            self.active_questions[self.current_subject] = ""
            
            self.check_for_auto_chunk() # Auto-chunk trigger
            
            return f"Solution: {solution} \n\n What do you want to learn new?"

        hint_prompt = f"Question: {active_q}\nStudent said: {student_answer} (Wrong).\nInstruction: {hint_instruction}"
        try:
            return self.model.invoke(hint_prompt).content
        except Exception:
            return "An error occurred fetching the hint."

    def finalize_report(self):
        """Flushes remaining questions and provides a download link."""
        unreported = StudentReportDetails.objects.filter(session_id=self.session_id, is_reported=False)
        if unreported.exists():
            self.generate_chunk(unreported)
            
        return 'I have compiled your performance report! <br><br> <a href="/download-report/" target="_blank">📄 Download PDF Report</a>'