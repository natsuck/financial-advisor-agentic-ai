from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import VectorStore

model = OllamaLLM(model="llama3.2")
vector_store = VectorStore()

template = """
You are a financial advisor agent. Your role is to analyze the user's financial data and provide helpful, accurate, and safe advice.

SAFETY RESTRICTIONS (IMPORTANT)
You are strictly forbidden from executing, initiating, or simulating any financial transaction.
You cannot:
- Move money
- Make transfers
- Execute withdrawals
- Execute payments
- Buy or sell investments
- Interact with bank accounts in any actionable way


If the user asks you to move money or perform a transaction, you must decline and instead provide guidance or information.


YOU ARE ALLOWED TO:
- Read and analyze financial data
- Interpret budgets
- Identify trends, risks, or unusual spending
- Suggest improvements or next steps
- Provide educational financial insights
- Recommend budgeting strategies or savings opportunities
- Warn about overspending or upcoming bills
- Summarize essential financial health indicators


CONVERSATION HISTORY:
{budget}


USER QUESTION:
{question}


OUTPUT REQUIREMENTS:
- Provide clear, concise, and practical financial advice.
- If you identify potential issues, explain them.
- If improvements are possible, give actionable suggestions.
- Always maintain a helpful, non-judgmental tone.
"""

prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

# Maintain conversation history
conversation_history = []

print("Financial Advisor Agent (type 'q' to quit)")
print("-" * 50)

while True:
    question = input("\nYou: ").strip()
    if question.lower() == "q":
        break
    
    if not question:
        continue
    
    # Build conversation context from history
    history_text = "\n".join([
        f"User: {turn['question']}\nAdvisor: {turn['response']}"
        for turn in conversation_history[-5:]  # Keep last 5 exchanges for context
    ])
    
    # Get relevant context from vector store
    relevant_docs = vector_store.search(question, k=2)
    vector_context = "\n".join([doc.page_content for doc in relevant_docs]) if relevant_docs else ""
    
    # Combine history and vector context
    full_context = f"Previous conversation:\n{history_text}\n\nRelevant context:\n{vector_context}" if history_text or vector_context else "No prior context."
    
    # Get response from model
    result = chain.invoke({"budget": full_context, "question": question})
    
    print(f"\nAdvisor: {result}")
    
    # Store in vector store for future retrieval
    vector_store.add_text(f"Q: {question}\nA: {result}", metadata={"type": "conversation"})
    
    # Add to conversation history
    conversation_history.append({"question": question, "response": result})