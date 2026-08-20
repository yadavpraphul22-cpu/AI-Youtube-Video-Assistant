

import os

from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda


def get_llm():
    api_key = os.getenv("MISTRAL_API_KEY")

    if not api_key:
        raise ValueError(
            "MISTRAL_API_KEY is not set. "
            "Please check your .env file."
        )

    return ChatMistralAI(
        model="mistral-small-latest",
        mistral_api_key=api_key,
        temperature=0.2
    )


def build_chain(system_prompt: str):
    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{text}")
    ])

    chain = (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"text": x})
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain


def extract_action_items(transcript: str) -> str:
    chain = build_chain(
        "You are an expert meeting analyst. "
        "From the meeting transcript, extract all action items. "
        "Include the task and responsible person if mentioned. "
        "Format the result as a numbered list. "
        "If no action items are found, say "
        "'No action items found.'"
    )

    return chain.invoke(transcript)


def extract_key_decisions(transcript: str) -> str:
    chain = build_chain(
        "You are an expert meeting analyst. "
        "From the meeting transcript, extract all key decisions made. "
        "Format the result as a numbered list. "
        "If no key decisions are found, say "
        "'No key decisions found.'"
    )

    return chain.invoke(transcript)


def extract_questions(transcript: str) -> str:
    chain = build_chain(
        "You are an expert meeting analyst. "
        "From the meeting transcript, extract all unresolved questions "
        "or topics needing follow-up. "
        "Format the result as a numbered list. "
        "If no open questions are found, say "
        "'No open questions found.'"
    )

    return chain.invoke(transcript)

