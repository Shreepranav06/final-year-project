from pypdf import PdfReader
from crewai import Agent, Task
import json

def load_policy_text(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

def build_policy_parser_agent(llm):
    agent = Agent(
        role="Policy Parser",
        goal="Extract structured policy rules from company expense policy text",
        backstory="Expert at reading company policies and extracting rules into structured data.",
        llm=llm,
        verbose=True
    )
    return agent

def build_policy_parsing_task(agent, policy_text):
    task = Task(
        description=f"""
        Extract expense categories, approved vendors, and policy limits from this policy text.
        Return a JSON object with keys:
        - category
        - approved_vendors (list)
        - limit (number or null)

        Policy text:
        {policy_text}
        """,
        agent=agent,
        expected_output="JSON with structured policy rules"
    )
    return task
