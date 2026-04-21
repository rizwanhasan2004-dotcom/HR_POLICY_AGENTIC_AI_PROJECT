import os
from langchain_groq import ChatGroq
from part1_knowledge_base import get_retriever, DOCUMENTS
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)

QA_PAIRS = [
    {
        "question": "How many days of PTO do I get?",
        "context": "Employees are entitled to 20 days of Paid Time Off (PTO) per calendar year.",
        "answer": "You get 20 days of PTO per calendar year."
    },
    {
        "question": "What is the WFH allowance?",
        "context": "The company provides a one-time WFH setup allowance of $500 for ergonomics.",
        "answer": "The company provides $500 for WFH setup."
    },
    {
        "question": "When is salary credited?",
        "context": "Salaries are processed monthly and credited to employee bank accounts on the last working day of each month.",
        "answer": "Salary is credited on the last working day of the month."
    },
    {
        "question": "What happens if I'm late to work?",
        "context": "Repeated late arrivals (more than 3 times a month) may lead to a deduction in leave balance.",
        "answer": "If you are late more than 3 times a month, your leave balance might be deducted."
    },
    {
        "question": "Is insurance provided?",
        "context": "This includes Group Medical Insurance for the employee, spouse, and up to two children.",
        "answer": "Yes, Group Medical Insurance is provided for you and your family."
    }
]

def evaluate_metrics():
    print("\n" + "="*50)
    print("RAGAS-STYLE EVALUATION (MOCK / LLM-BASED)")
    print("="*50)
    
    results = []
    
    for item in QA_PAIRS:
        prompt = f"""
        Evaluate the following RAG system response:
        Question: {item['question']}
        Context: {item['context']}
        Answer: {item['answer']}
        
        Provide scores from 0.0 to 1.0 for:
        1. Faithfulness (Is the answer based purely on context?)
        2. Answer Relevancy (Does the answer address the question?)
        3. Context Precision (How relevant is the context to the question?)
        
        Format your response as:
        Faithfulness: <score>
        Relevancy: <score>
        Precision: <score>
        """
        
        response = llm.invoke([prompt])
        print(f"\nEvaluating: Q: {item['question']}")
        print(response.content)
        results.append(response.content)

    print("\nEvaluation Completed.")
    return results

if __name__ == "__main__":
    evaluate_metrics()
