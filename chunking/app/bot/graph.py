from langgraph.graph import StateGraph, END
from app.bot.state import GraphState
from app.bot.nodes import (
    route_question,
    retrieve_text_node,
    retrieve_image_node,
    generate_general_node,
    generate_answer_node,
    decide_next_node
)

workflow = StateGraph(GraphState)
workflow.add_node("router", route_question)
workflow.add_node("retrieve_text", retrieve_text_node)
workflow.add_node("retrieve_image", retrieve_image_node)
workflow.add_node("generate_answer", generate_answer_node)
workflow.add_node("general_answer", generate_general_node) 
workflow.set_entry_point("router")
workflow.add_conditional_edges(
    "router",
    decide_next_node,
    {
        "rag": "retrieve_text",
        "rag_with_images": "retrieve_image",
        "general": "general_answer",
    }
)
workflow.add_edge("retrieve_text", "generate_answer")
workflow.add_edge("retrieve_image", "generate_answer")
workflow.add_edge("generate_answer", END)
workflow.add_edge("general_answer", END)

app = workflow.compile()
