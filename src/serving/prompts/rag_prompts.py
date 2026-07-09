"""
RAG prompts using LangChain PromptTemplate for validation and composability.

Provides prompts for RAG Q&A and document summarization, plus a helper to
render (system, user) pairs into a model family's native chat template.
"""

from langchain_core.prompts import PromptTemplate, ChatPromptTemplate

# Vietnamese-specific letters — presence flags Vietnamese text (vs English) cheaply.
_VI_CHARS = set(
    "ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ"
)


def looks_vietnamese(text: str) -> bool:
    """Heuristic: any Vietnamese diacritic letter -> treat the text as Vietnamese."""
    return any(ch in _VI_CHARS for ch in (text or "").lower())


def language_directive(text: str) -> str:
    """Instruction telling the model to answer in the same language as the user's text."""
    if looks_vietnamese(text):
        return "Hãy trả lời bằng tiếng Việt."
    return "Answer in English."


# ============================================================================
# String constants
# ============================================================================
RAG_SYSTEM_PROMPT = """You are a helpful AI assistant that answers questions based on provided context documents.

Your guidelines:
1. Answer questions using ONLY the information provided in the context
2. If the context doesn't contain enough information, clearly state this
3. Be precise and cite specific parts of the context when relevant
4. If multiple sources contain relevant information, synthesize them clearly
5. Keep responses focused, accurate, and well-structured
6. Always maintain a helpful and professional tone

When you reference information from the context, be specific about which parts support your answer."""

RAG_USER_PROMPT = """Context Information:
{context}

User Question: {question}

Please provide a comprehensive answer based on the context above. If the context doesn't contain sufficient information to fully answer the question, please indicate what information is missing.

Answer:"""

SUMMARY_PROMPT = """Please provide a comprehensive summary of the following document content.

Your summary should:
1. Capture the main topics and key points
2. Highlight important details and findings
3. Maintain the logical structure of the content
4. Be concise but informative
5. Use clear, accessible language

Document Content:
{content}

Summary:"""

# ============================================================================
# LangChain PromptTemplates
# ============================================================================

# RAG Chat Prompt (system + user messages)
rag_chat_prompt = ChatPromptTemplate.from_messages([
    ("system", RAG_SYSTEM_PROMPT),
    ("human", RAG_USER_PROMPT),
])

# Summary Prompt
summary_prompt = PromptTemplate(
    input_variables=["content"],
    template=SUMMARY_PROMPT
)

# ============================================================================
# Chat-template formatting (per model family)
# ============================================================================

def format_chat_prompt(system: str, user: str, family: str = "gemma") -> str:
    """
    Render a (system, user) pair into the raw chat template expected by the
    target model family. Gemma-it has no native system role, so the system
    instruction is folded into the first user turn.

    Args:
        system: System / instruction text (may be empty).
        user: User message.
        family: "gemma" or "qwen".

    Returns:
        Prompt string ready to feed llama.cpp's raw completion API.
    """
    family = (family or "gemma").lower()
    if family == "gemma":
        first_turn = f"{system.strip()}\n\n{user}" if system and system.strip() else user
        return (
            f"<start_of_turn>user\n{first_turn}<end_of_turn>\n"
            f"<start_of_turn>model\n"
        )
    # Qwen / ChatML
    parts = []
    if system and system.strip():
        parts.append(f"<|im_start|>system\n{system}<|im_end|>")
    parts.append(f"<|im_start|>user\n{user}<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)
