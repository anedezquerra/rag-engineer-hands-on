"""Chapter 3 - Mini-Project 3.1: Query routing.

Use structured output / tool-calling to route a question to the right backend
(vector store vs. SQL) before retrieving.

Run:  python -m chapter3_query_transformation.ex01_routing
"""
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from common import get_llm


class RouteQuery(BaseModel):
    """Route a user query to the most relevant data source."""

    datasource: Literal["vectorstore", "sql_database"] = Field(
        ...,
        description="Given a user question choose to route it to a vectorstore or a sql database.",
    )


def main() -> None:
    llm = get_llm()
    llm_with_tools = llm.bind_tools([RouteQuery])
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are an expert at routing a user question to a vectorstore or sql database."),
            ("human", "{question}"),
        ]
    )
    router = prompt | llm_with_tools

    result = router.invoke(
        {"question": "Show me the distribution of users by country in the database"}
    )
    print(result.tool_calls[0]["args"]["datasource"])  # -> sql_database


if __name__ == "__main__":
    main()
