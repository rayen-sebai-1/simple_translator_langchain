import os
from typing import Optional, Dict

import streamlit as st

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# =========================================================
# 0) PROMPT TEMPLATE
# =========================================================
translate_template = ChatPromptTemplate.from_template(
    """Translate the following from {source_language} to {target_language}.
Provide only the translated text (no quotes, no explanation):
{text}"""
)


# =========================================================
# 1) LLM SETUP
# =========================================================
@st.cache_resource
def get_llm(
    model: str,
    temperature: float,
    max_retries: int,
    reasoning_format: str | None,
) -> ChatGroq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        st.error(
            "Missing GROQ_API_KEY environment variable. "
            "Set it in your terminal before running Streamlit."
        )
        st.stop()

    llm = ChatGroq(
        model=model,
        temperature=temperature,
        max_tokens=None,
        reasoning_format=reasoning_format,
        timeout=None,
        max_retries=max_retries,
    )
    return llm


# =========================================================
# 2) CORE LOGIC
# =========================================================
def translate_text(
    llm: ChatGroq,
    source_language: str,
    target_language: str,
    text: str,
) -> str:
    parser = StrOutputParser()
    chain = translate_template | llm | parser
    out = chain.invoke(
        {
            "source_language": source_language.strip(),
            "target_language": target_language.strip(),
            "text": text.strip(),
        }
    )
    return (out or "").strip()


def _normalize_lang_choice(choice: str, other_value: str) -> str:
    return other_value.strip() if choice == "Other..." else choice


# =========================================================
# 3) STREAMLIT UI
# =========================================================
def main():
    st.set_page_config(page_title="LLM Translator (Groq)", layout="wide")
    st.title("LLM Translator – Groq + LangChain")
    st.caption("Google-Translate-like UI: choose languages, paste text, get translation.")

    model = "qwen/qwen3-32b"
    temperature = 0.0
    max_retries = 2
    reasoning_format = "parsed"

    common_languages = [
        "English", "Spanish", "French", "Arabic", "German", "Italian",
        "Portuguese", "Dutch", "Turkish", "Russian", "Chinese", "Japanese",
        "Korean", "Hindi", "Other..."
    ]

    col1, col2, col3 = st.columns([1, 1, 2])

    with col1:
        source_choice = st.selectbox("Main language", common_languages, index=0)
        source_other = ""
        if source_choice == "Other...":
            source_other = st.text_input("Type main language", value="")

    with col2:
        target_choice = st.selectbox("Target language", common_languages, index=1)
        target_other = ""
        if target_choice == "Other...":
            target_other = st.text_input("Type target language", value="")

    with col3:
        st.markdown("**Tip:** You can paste multiple lines; it’ll keep formatting.")

    source_language = _normalize_lang_choice(source_choice, source_other)
    target_language = _normalize_lang_choice(target_choice, target_other)

    input_text = st.text_area(
        "Text",
        height=200,
        placeholder="Type or paste text to translate...",
    )

    col_btn1, col_btn2 = st.columns([1, 4])
    with col_btn1:
        run_button = st.button("Translate", type="primary")
    with col_btn2:
        st.write("")

    if not run_button:
        return

    if not source_language or not target_language:
        st.warning("Please set both Main language and Target language.")
        return

    if not input_text.strip():
        st.warning("Please enter some text to translate.")
        return

    llm = get_llm(
        model=model,
        temperature=temperature,
        max_retries=int(max_retries),
        reasoning_format=reasoning_format,
    )

    with st.spinner("Translating..."):
        translated = translate_text(
            llm=llm,
            source_language=source_language,
            target_language=target_language,
            text=input_text,
        )

    st.subheader("Output")
    st.text_area("Translated text", value=translated, height=200)


if __name__ == "__main__":
    main()
