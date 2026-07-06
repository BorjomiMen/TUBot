import os
import sys
import re
import glob
import pickle
from typing import List
if sys.platform == "win32":
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
    venv_path = os.path.dirname(sys.executable)
    torch_lib_path = os.path.join(venv_path, "Lib", "site-packages", "torch", "lib")
    if hasattr(os, "add_dll_directory"):
        if os.path.exists(torch_lib_path):
            os.add_dll_directory(torch_lib_path)
        os.add_dll_directory(venv_path)

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = "../data"
DB_DIR = os.getenv("VECTOR_DB_DIR", "./vectorstore_faiss")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "ai-forever/sbert_large_nlu_ru")
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200

def clean_latex(content: str) -> str:
    """Очистка LaTeX от шума с полным сохранением математики."""
    # Удаляем комментарии (но не экранированные \%)
    content = re.sub(r'(?<!\\)%.*', '', content)
    
    # Удаляем преамбулу и то, что до \begin{document}
    match = re.search(r'\\begin\{document\}(.*?)(?:\\end\{document\}|$)', content, re.DOTALL)
    if match:
        content = match.group(1)
    
    # Удаляем метки, ссылки, цитаты
    content = re.sub(r'\\label\{[^}]*\}', '', content)
    content = re.sub(r'\\ref\{[^}]*\}', '', content)
    content = re.sub(r'\\cite\{[^}]*\}', '', content)
    
    # Разворачиваем форматирование
    content = re.sub(r'\\textbf\{([^}]*)\}', r'\1', content)
    content = re.sub(r'\\textit\{([^}]*)\}', r'\1', content)
    content = re.sub(r'\\emph\{([^}]*)\}', r'\1', content)
    
    # Удаляем графику и интервалы
    content = re.sub(r'\\begin\{wrapfigure\}.*?\\end\{wrapfigure\}', '', content, flags=re.DOTALL)
    content = re.sub(r'\\includegraphics(?:\[[^\]]*\])?\{[^}]*\}', '', content)
    content = re.sub(r'\\vspace\{[^}]*\}', '', content)
    content = re.sub(r'\\hspace\{[^}]*\}', '', content)
    content = re.sub(r'\\newpage', '', content)
    
    # Списки
    content = re.sub(r'\\item\s*', '\n- ', content)
    
    # Нормализация пробелов и переносов
    content = re.sub(r'\n{3,}', '\n\n', content)
    content = re.sub(r'[ \t]+', ' ', content)
    
    return content.strip()

def split_latex_content(content: str, context_path: str) -> List[Document]:
    """Иерархическое разбиение с защитой математических блоков."""
    chunks = []
    math_blocks = []
    def save_math(match):
        math_blocks.append(match.group(0))
        return f"@@MATHBLOCK_{len(math_blocks)-1}@@"
    
    content = re.sub(r'\$\$.*?\$\$', save_math, content, flags=re.DOTALL)
    content = re.sub(r'\\\[.*?\\\]', save_math, content, flags=re.DOTALL)
    content = re.sub(r'\\begin\{(equation|align|gather)\*?\}.*?\\end\{\1\*?\}', save_math, content, flags=re.DOTALL)
    
    paragraphs = re.split(r'\n\s*\n', content)
    current_chunk = ""
    
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
            
        if len(current_chunk) + len(para) > CHUNK_SIZE and current_chunk:
            restored_chunk = re.sub(r'@@MATHBLOCK_(\d+)@@', lambda m: math_blocks[int(m.group(1))], current_chunk)
            chunks.append(Document(page_content=f"{context_path}\n\n{restored_chunk}"))
            
            # Перекрытие
            overlap_text = current_chunk[-CHUNK_OVERLAP:]
            current_chunk = overlap_text + "\n\n" + para
        else:
            current_chunk += "\n\n" + para
            
    if current_chunk:
        restored_chunk = re.sub(r'@@MATHBLOCK_(\d+)@@', lambda m: math_blocks[int(m.group(1))], current_chunk)
        chunks.append(Document(page_content=f"{context_path}\n\n{restored_chunk}"))
        
    return chunks

def parse_and_chunk(tex_content: str) -> List[Document]:
    """Парсинг структуры и создание чанков с контекстом."""
    content = clean_latex(tex_content)
    
    # Регулярки для поиска структуры
    # Ищет \section*{Семестр I. Лекция 1. Введение...} или \section{...}
    section_pattern = re.compile(r'\\section\*?\{(Семестр\s+[IVX]+\.\s+Лекция\s+\d+\.[^}]*)\}')
    subsection_pattern = re.compile(r'\\subsection\*?\{([^}]*)\}')
    
    chunks = []
    last_pos = 0
    current_context = "[Курс ТАУ]"
    
    # Разбиваем по секциям
    matches = list(section_pattern.finditer(content))
    if not matches:
        # Если секций нет, просто чанкуем весь текст
        return split_latex_content(content, current_context)
        
    for i, match in enumerate(matches):
        text_before = content[last_pos:match.start()].strip()
        if text_before:
            chunks.extend(split_latex_content(text_before, current_context))
            
        current_context = f"[{match.group(1)}]"
        last_pos = match.end()
        
    text_remaining = content[last_pos:].strip()
    if text_remaining:
        chunks.extend(split_latex_content(text_remaining, current_context))
        
    return chunks

def main():
    tex_files = glob.glob(os.path.join(DATA_DIR, "*.tex"))
    if not tex_files:
        print(f" Ошибка: .tex файлы не найдены в директории {DATA_DIR}")
        return

    all_chunks = []
    for file_path in tex_files:
        print(f" Обработка файла: {file_path}")
        with open(file_path, 'r', encoding='utf-8') as f:
            tex_content = f.read()
        chunks = parse_and_chunk(tex_content)
        all_chunks.extend(chunks)
        print(f"   ➔ Создано чанков: {len(chunks)}")

    print(f"\n Всего чанков для векторизации: {len(all_chunks)}")
    
    if not all_chunks:
        print(" Нет данных для векторизации. Выход.")
        return

    print(f"⏳ Загрузка модели эмбеддингов: {EMBEDDING_MODEL}...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    print("Создание FAISS...")
    db = FAISS.from_documents(all_chunks, embeddings)
    
    os.makedirs(DB_DIR, exist_ok=True)
    db.save_local(DB_DIR)
    print(f" FAISS индекс успешно сохранен в {DB_DIR}")

if __name__ == "__main__":
    main()