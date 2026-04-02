from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.callbacks import get_openai_callback
import streamlit.components.v1 as components
from typing import  Dict, List, TypedDict
from persona_weights_dspy_functionality import combine_categories, persona_weights, feature_categories
from selected_tool_comparison_report import PERSONA_PROMPTS, ComparisonState
import json

# ==================== Function for Comparison between selected tool and alternative tool =======================================================================================================

# Generate comparison report between selected tool and alternative tool
# Uses active weights (static, user-based, or dynamic) to build a persona focus block with category weights and mapped features
# Constructs a prompt, invokes the LLM and stores the report in state in variable "new_report"

def alternative_tool_comparison(state: ComparisonState) -> ComparisonState:
    selected_persona = state.get("persona", "Board/Executive Sponsor")

    active_weights = state.get("active_weights", persona_weights[selected_persona])
    persona_specific_weights = {selected_persona: active_weights}
    print(persona_specific_weights)
    weights = combine_categories(persona_specific_weights, feature_categories)
    persona_focus_block = weights.get(selected_persona, {})
    print(persona_focus_block)

    state["persona_focus_block"] = persona_focus_block
    # print(persona_focus_block)


    prompt_template = """Generate a highly tailored and deterministic comparison report between "{tool_name}"
    vs. "{alternative_tool_name}" written exclusively for a {persona}. 

    
    ### Constriants (Strict - Non Negotiable)
    - Do not paraphrase.
    - Do not introduce synonyms
    - Each section must be written in factual, neutral language.
    
    Audience: {persona}
    Tone & Focus: {tone}. Prioritize: {focus}.

    Base analysis strictly and only from the provided Excel data inside:
    -  tool_name(selected tool)
    -  alternative_tool (alternative_tool))
    Do NOT use external knowledge (Gartner, internet, case studies, ROI assumptions, market share, brand position).

    Persona Focus & Category Weights
    Use the persona_focus_block below which already contains persona-specific weightage, category mapping, feature list for each category
    {persona_focus_block}

    ### Selected Tool - Excel Data (Must use)
    {input_tool_data}

    ### Alternative Tool - Excel Data (Must Use)
    {alternative_tool_data}
   
     Use persona specific their tone, language and priorities."""

    prompt = PromptTemplate.from_template(prompt_template)

    model = ChatOpenAI(model="gpt-4o", temperature=0, max_tokens=2000)

    vars_for_prompt = {
        "tool_name": state["input_tool"].get("Tool Name", "Selected Tool"),
        "alternative_tool_name": state["alternative_tool"].get("Tool Name", " "),
        "persona": state.get("persona", "Board / Executive Sponsor"),
        "tone": PERSONA_PROMPTS[state.get("persona", "Board / Executive Sponsor")]["tone"],
        "focus": PERSONA_PROMPTS[state.get("persona", "Board / Executive Sponsor")]["focus"],
        "persona_focus_block": json.dumps(state["persona_focus_block"], separators=(',', ':')), 
        "input_tool_data": json.dumps(state["input_tool"], separators=(',', ':')),
        "alternative_tool_data": json.dumps(state["alternative_tool"], separators=(',', ':'))
    }
    
    full_prompt = prompt.invoke(vars_for_prompt)  
    prompt_str = full_prompt.to_string() 

    js_code = f"console.log({json.dumps(prompt_str)});"
    components.html(f"<script>{js_code}</script>", height=0)

    chain = (
        {
            "tool_name": lambda x: x["input_tool"].get("Tool Name", "Selected_Tool"),
            "alternative_tool_name": lambda x: x["alternative_tool"].get("Tool Name", ""),
            "persona": lambda x: x.get("persona", "Board/Executive Sponsor"),
            "tone": lambda x: PERSONA_PROMPTS[x.get("persona", "Board/Executive Sponsor")]["tone"],
            "focus": lambda x: PERSONA_PROMPTS[x.get("persona", "Board/Executive Sponsor")]["focus"],
            "persona_focus_block": lambda x: json.dumps(x["persona_focus_block"], separators=(',', ':')),
            "input_tool_data": lambda x: json.dumps(x["input_tool"], separators=(',', ':')),
            "alternative_tool_data": lambda x: json.dumps(x["alternative_tool"], separators=(',', ':'))
        }
        | prompt
        | model
        | StrOutputParser()
    ) 


    with get_openai_callback() as cb:
        response = chain.invoke(state)


    state["actual_tokens"] = {
        "prompt_tokens": cb.prompt_tokens,
        "completion_tokens": cb.completion_tokens,
        "total_tokens": cb.total_tokens
    }

    state["new_report"] = response
    return state

# Builds and compiles LangGraph for tool comparison
def build_new_graph():
    wf = StateGraph(ComparisonState)

    wf.add_node("comparison", alternative_tool_comparison)
    wf.set_entry_point("comparison")
    wf.add_edge("comparison", END)
    return wf.compile()

new_graph = build_new_graph()
