import os
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

# HR Documents
DOCUMENTS = [
    {
        "topic": "Nexus Leave Policy",
        "content": """At Nexus Innovations, we prioritize employee well-being. Employees are entitled to 18 Annual Leaves (AL) per fiscal year. This includes both casual and sick leave allocations. To ensure business continuity, all leave requests must be logged through the Nexus Employee Portal at least 48 hours in advance. In medical emergencies, notification must reach the supervisor within 4 hours of the shift start. Unused AL can be carried forward up to a maximum of 10 days into the subsequent year. Unauthorized absences exceeding 3 consecutive business days are subject to formal disciplinary review under the Nexus Employee Conduct Framework."""
    },
    {
        "topic": "Nexus Compensation & Payroll",
        "content": """Nexus Innovations processes payroll on the final business day of every calendar month. Salaries are disbursed via electronic bank transfer. Detailed salary statements, including tax (TDS) and Provident Fund (PF) contributions, are available on the Nexus ESS portal immediately following disbursement. Any payroll discrepancies must be formally raised with the Finance & HR Shared Services team within 5 business days. Late logins or unapproved leaves will result in pro-rata salary adjustments as per the established Nexus Payroll Guidelines."""
    },
    {
        "topic": "Nexus Remote Work Framework",
        "content": """To support modern work-life integration, Nexus Innovations offers a Hybrid Work Model. Employees are eligible for 2 remote work days per week, subject to departmental head approval and operational requirements. Remote employees must be accessible on Slack and Microsoft Teams during the core hours of 10:00 AM to 4:00 PM. High-speed internet at the remote location is mandatory. Misuse of remote privileges or failure to meet KPIs while working remotely may result in the immediate suspension of this benefit."""
    },
    {
        "topic": "Nexus Public Holidays",
        "content": """Nexus Innovations observes 12 statutory public holidays annually. The official Nexus Holiday List is disseminated via the internal portal on January 1st each year. Working on a statutory holiday due to critical business requirements entitles the employee to a Compensatory Time Off (CTO). This CTO must be utilized within 30 days of the holiday worked, after which the credit will expire. CTO requests follow the standard leave approval workflow."""
    },
    {
        "topic": "Nexus Offboarding & Notice Period",
        "content": """The official notice period at Nexus Innovations is 60 calendar days for all permanent employees. This period facilitates a smooth transition and comprehensive knowledge transfer (KT). Requests for an early release or notice period buyout are reviewed on a case-by-case base by the VP of People Operations. Failure to complete the notice period or perform the KT adequately may affect the final settlement and the issuance of the Nexus Experience Certificate."""
    },
    {
        "topic": "Nexus Employee Benefits Suite",
        "content": """Our benefits suite at Nexus Innovations includes comprehensive Group Mediclaim for employees and their immediate dependents. We provide $1,500 annual professional development credit for certifications. Performance bonuses are distributed annually based on a combination of individual KPIs and overall company EBITDA. Nexus also provides complimentary on-site meals, mental health counseling services, and quarterly wellness stipends to all full-time staff."""
    },
    {
        "topic": "Nexus Attendance & Punctuality",
        "content": """Core working hours at Nexus Innovations start at 9:30 AM. A standard shift consists of 8 productive hours excluding break times. Attendance is verified via the Nexus Unified Badge System. We offer a 'Grace Window' of 15 minutes; however, more than 3 late logins per month (defined as post 9:45 AM) will trigger an automated HR alert and potential salary deductions. Persistent punctuality issues will be managed via the Performance Improvement Plan (PIP) process."""
    },
    {
        "topic": "Nexus Career Progression Path",
        "content": """Career advancement at Nexus Innovations is strictly meritocratic. The Performance Review Cycle occurs every April, evaluating technical excellence, leadership potential, and cultural alignment. High-impact contributors are eligible for vertical promotions, horizontal rotations, and significant salary revisions. Promotion recommendations require both manager endorsement and departmental review committee approval. All promotion decisions are finalized by the end of Q1."""
    },
    {
        "topic": "Nexus Professional Code of Conduct",
        "content": """Nexus Innovations maintains a Zero-Tolerance policy toward harassment, discrimination, or any unethical business practices. All employees must adhere to the Nexus Ethics Charter, ensuring a safe and inclusive workspace for all. Professionalism, integrity, and mutual respect are the cornerstones of our culture. Any violation, including the unauthorized disclosure of proprietary trade secrets, results in immediate disciplinary action ranging from suspension to summary dismissal."""
    },
    {
        "topic": "Nexus IT & Data Security Policy",
        "content": """All IT infrastructure provided by Nexus Innovations remains company property and is intended for official business use. Personal use of infrastructure is strictly prohibited. Employees must use Nexus VPN for all remote data access. Unauthorized software installations or visiting restricted URLs is monitored by Global IT Security. Any loss of assets or security breaches must be reported to the Nexus IT Helpdesk within 60 minutes of the occurrence."""
    }
]

DB_DIR = "./chroma_db"

def build_knowledge_base():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    docs = [Document(page_content=d["content"], metadata={"topic": d["topic"]}) for d in DOCUMENTS]
    
    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=DB_DIR
    )
    print(f"Successfully built knowledge base with {len(DOCUMENTS)} documents.")
    return vectorstore

def get_retriever():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": 5})

if __name__ == "__main__":
    # Clean up old DB if exists
    if os.path.exists(DB_DIR):
        import shutil
        shutil.rmtree(DB_DIR)
        
    build_knowledge_base()
    
    # Test Retrieval
    retriever = get_retriever()
    query = "What is the leave policy?"
    results = retriever.invoke(query)
    print("\n--- Test Retrieval ---")
    print(f"Query: {query}")
    for i, doc in enumerate(results):
        print(f"Result {i+1} (Topic: {doc.metadata['topic']}): {doc.page_content[:100]}...")
