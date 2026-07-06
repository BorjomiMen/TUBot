import os
import sys
import time

if sys.platform == "win32":
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
    venv_path = os.path.dirname(sys.executable)
    torch_lib_path = os.path.join(venv_path, "Lib", "site-packages", "torch", "lib")
    if hasattr(os, "add_dll_directory"):
        if os.path.exists(torch_lib_path):
            os.add_dll_directory(torch_lib_path)
        os.add_dll_directory(venv_path)

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_community.retrievers import EnsembleRetriever
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="TUBot Backend API")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "ai-forever/sbert_large_nlu_ru")
DB_DIR = os.getenv("VECTOR_DB_DIR", "./vectorstore_faiss")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen/qwen3-coder:free")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_API_BASE = os.getenv("OPENROUTER_API_BASE", "https://openrouter.ai/api/v1")

# Расширение запросов для аббревиатур
TAU_SYNONYMS = {
    "lqr": "LQR линейно-квадратичный регулятор уравнение Риккати",
    "мнк": "МНК метод наименьших квадратов",
    "лмн": "ЛМН линейно-матричные неравенства лемма Шура",
    "kalman": "Калман фильтр наблюдаемость управляемость",
    "калман": "Калман фильтр наблюдаемость управляемость",
    "riccati": "Риккати уравнение ARE DARE",
    "риккати": "Риккати уравнение ARE DARE",
}

class QueryRequest(BaseModel):
    request: str
    user_id: int

def expand_query(query: str) -> str:
    query_lower = query.lower()
    additions = set()
    for key, val in TAU_SYNONYMS.items():
        if key in query_lower:
            additions.add(val)
    if additions:
        return f"{query} ({' '.join(additions)})"
    return query

# Инициализация компонентов
print("⏳ Инициализация RAG пайплайна...")
try:
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    if not os.path.exists(DB_DIR):
        raise RuntimeError(f"FAISS index not found at {DB_DIR}. Run ingest_latex.py first.")
        
    db = FAISS.load_local(DB_DIR, embeddings, allow_dangerous_deserialization=True)
    
    # Гибридный поиск
    bm25_retriever = BM25Retriever.from_documents(list(db.docstore._dict.values()))
    bm25_retriever.k = 5
    
    faiss_retriever = db.as_retriever(search_kwargs={"k": 5})
    
    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, faiss_retriever],
        weights=[0.6, 0.4]
    )
    
    llm = ChatOpenAI(
        model=LLM_MODEL,
        openai_api_key=OPENROUTER_API_KEY,
        openai_api_base=OPENROUTER_API_BASE,
        temperature=0.1,
        max_tokens=2000,
    )
    
    system_prompt = """Ты — эксперт-преподаватель по Теории автоматического управления (ТАУ). 
Твоя задача — отвечать на вопросы студентов строго на основе предоставленного контекста.

Структура курса:
- Семестр I: Введение, матричная экспонента, устойчивость, управляемость, наблюдаемость, LQR, уравнения Риккати.
- Семестр II: Нестационарный LQR, МНК, Фильтр Калмана, теорема Харитонова, ЛМН, H∞.

Правила:
1. Отвечай ТОЛЬКО на основе предоставленного контекста. Если информации нет, честно скажи: "В лекциях нет информации по этому вопросу".
2. Используй LaTeX для всех математических формул (inline: $...$, блок: $$...$$).
3. Структурируй ответ с помощью Markdown.
4. Обязательно указывай ссылку на лекцию, из которой взята информация (например: "Согласно Лекции 13 Семестра I...").
5. Объем ответа не более 3000 симвалов.

Контекст из лекций:
{context}

Вопрос студента: {question}"""

    prompt = ChatPromptTemplate.from_messages([("system", system_prompt)])
    chain = prompt | llm | StrOutputParser()
    
    print("✅ RAG пайплайн готов к работе.")

except Exception as e:
    print(f"❌ Ошибка инициализации: {e}")
    ensemble_retriever = None
    chain = None

@app.post("/process")
async def process_query(req: QueryRequest):
    if not ensemble_retriever or not chain:
        raise HTTPException(status_code=503, detail="Бэкенд не инициализирован. Проверьте логи.")
        
    try:
        expanded_req = expand_query(req.request)
        
        # Получение релевантных чанков
        docs = ensemble_retriever.invoke(expanded_req)
        context = "\n\n---\n\n".join([d.page_content for d in docs])
        
        # Генерация ответа
        response_text = chain.invoke({
            "context": context,
            "question": req.request
        })
        
        return {"response": response_text, "context_used": context[:500] + "..."}
        
    except Exception as e:
        print(f"❌ Ошибка обработки запроса: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)