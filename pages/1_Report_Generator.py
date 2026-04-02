import pandas as pd
import streamlit as st
import json
import os
from docx import Document
from docx.shared import Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from io import BytesIO
from persona_weights_dspy_functionality import persona_weights, run_ai_weight_optimization
from selected_alternative_tool_comparison import new_graph
from selected_tool_comparison_report import create_docx_from_markdown, graph, PERSONA_PROMPTS
import streamlit.components.v1 as components


# ==================== SECTOR DATA PATHS =======================================================================================================
SECTOR_PATHS = {
    "Manufacturing": "Data_File.xlsx",
    "Cyber Security": None,
    "Others": None
}


@st.cache_data
def load_sheet_names(_excel_path):
    xls = pd.ExcelFile(_excel_path)
    return xls.sheet_names

def load_tools(_excel_path, _sheet_name):
    df = pd.read_excel(_excel_path, sheet_name=_sheet_name)
    df.columns = df.columns.str.strip()
    return df


# ==================== STREAMLIT APP ================================================================================================================
st.set_page_config(layout="wide", page_title="RAR - Research & Analysis", page_icon="🔍")
st.title("🔍 Research & Analysis Report Generator")

# Session state initialization
for key in ['selected_sector', 'selected_sheet', 'input_choice', 'selected_persona', 'comparison_result']:
    if key not in st.session_state:
        st.session_state[key] = None

if st.session_state.selected_sector is None:
    st.session_state.selected_sector = "Manufacturing"
if st.session_state.selected_persona is None:
    st.session_state.selected_persona = "Board / Executive Sponsor"

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("⚙️ Configuration")

    selected_sector = st.selectbox("Sector:", list(SECTOR_PATHS.keys()), 
                                   index=list(SECTOR_PATHS.keys()).index(st.session_state.selected_sector))

    if selected_sector != st.session_state.selected_sector:
        st.session_state.selected_sector = selected_sector
        st.session_state.selected_sheet = None
        st.session_state.input_choice = None
        st.session_state.comparison_result = None
        st.rerun()

    excel_path = SECTOR_PATHS.get(selected_sector)

    if excel_path is None:
        st.warning("Data in progress for this sector.")
    else:
        sheet_names = load_sheet_names(excel_path)
        if st.session_state.selected_sheet is None:
            st.session_state.selected_sheet = sheet_names[0]

        selected_sheet = st.selectbox("Stage / Sheet:", sheet_names,
                                      index=sheet_names.index(st.session_state.selected_sheet))

        if selected_sheet != st.session_state.selected_sheet:
            st.session_state.selected_sheet = selected_sheet
            st.session_state.input_choice = None
            st.session_state.comparison_result = None
            st.rerun()

        df = load_tools(excel_path, selected_sheet)
        tools = df['Tool Name'].dropna().unique().tolist()

        if len(tools) > 0:
            if st.session_state.input_choice not in tools:
                st.session_state.input_choice = tools[0]

            input_choice = st.selectbox("Tool to Analyze:", tools,
                                        index=tools.index(st.session_state.input_choice),
                                        key="tool_select")

            if input_choice != st.session_state.input_choice:
                st.session_state.input_choice = input_choice
                st.session_state.comparison_result = None

            # =======================================Input Tool Columns ================================================================================================================
            tool_columns = ['Tool Name', 'Tool Type', 'Vendor', 'Region', 'Cost', 'Number of Integrations', 'Efficiency', 'Version','Core Features', 'Customizability', 'Integration Capability', 'Multi-Modal Support', 'Automation', 
            'Knowledge Management', 'Speed / Latency', 'Scalability', 'Robustness', 'Adaptability', 'Energy Efficiency','UX/UI', 'Accessibility', 'Support & Community', 'Gamification', 'Architecture', 'Security & Privacy', 
            'Interoperability', 'Updates & Maintenance', 'Resilience Engineering', 'Geo-Sovereignty', 'Licensing Model','TCO (Total Cost of Ownership)', 'ROI / Value Creation', 'Vendor Stability', 'Procurement Flexibility',
            'Cash Flow Impact', 'Revenue Enablement', 'Cost Optimization', 'Profitability Impact', 'Risk Exposure','Sustainable Finance Impact', 'Competitive Advantage', 'Market Fit', 'Time-to-Market', 'Ecosystem Partnerships',
            'Innovation Potential', 'Customer Retention Impact', 'Global Expansion Enabler', 'Brand Reputation Impact','Data Governance', 'Ethical AI Practices', 'Cyber Resilience', 'Business Continuity', 'Geopolitical Risk',
            'Collaboration Features', 'Customer/User Value', 'Futuristic Readiness'
            ]
           # ====================================PERSONA SELECTION ================================================================================================================
            st.markdown("---")
            st.markdown("#### 👤 Report Audience")

            persona_options = list(PERSONA_PROMPTS.keys())
            selected_persona = st.selectbox(
                "Tailor report for:",
                options=persona_options,
                format_func=lambda x: f"{PERSONA_PROMPTS[x]['icon']} {x}",
                index=persona_options.index(st.session_state.selected_persona),
                help="Changes tone, depth, and focus of the entire report",
                key="persona_select_final"
            )

            if selected_persona != st.session_state.selected_persona:
                st.session_state.selected_persona = selected_persona
                st.session_state.comparison_result = None

            # ====================================Feature Categories  =======================================================================================================

            category_options = list(persona_weights[selected_persona].keys())
            selected_category = st.selectbox(
                            "Select Feature Category:", options=category_options
                        )
                        
             # =============================Weight Toggles (Static, User Based, Dynamic Weights)  ================================================================================
            st.markdown("Weight Selection mode")
            weight_mode = st.radio(
                "What weights you wants to select",
                options=["static(Default Weights)", "User Based", "Dynamic (AI Optimized)"],
                )

            def sort_weights_desc(weights):
                return dict(sorted(weights.items(), key=lambda x: x[1], reverse=True))


             # ======================================== User Based Toggle ================================================================================

             # Normalizes User-Defined Weights in streamlit session state
             # Calculates Total weight, if total is not equal to 1, then scales each weight proportionally so that sum = 1
             # Safely Return if total weight is 0
            def normalize_weights():
                for key in st.session_state.user_weights:
                    st.session_state.user_weights[key] = st.session_state[f"slider_{key}"]

                total = sum(st.session_state.user_weights.values())
                    
                if total == 0:
                    return 
                
                if total != 1:
                    for key in st.session_state.user_weights:
                        st.session_state.user_weights[key] = round(
                            st.session_state.user_weights[key] / total, 2
                        )
                for key in st.session_state.user_weights:
                    st.session_state[f"slider_{key}"] = st.session_state.user_weights[key]

            
            # Display and Manage User-Adjustable Weights in Streamlit for the "User-Based" Mode
            # Loads Default Weights for the selected persona 
            # Resets weight when persona changes
            # Creates sliders for each category, allowing the user to adjust values (0.0-1.0)
            # Automatically normalizes weights when sliders are changed using "normalize_weights"
            if weight_mode == "User Based":
                categories = persona_weights[selected_persona]
                if "selected_persona_prev" not in st.session_state:
                    st.session_state.selected_persona_prev = selected_persona
                    
                if st.session_state.selected_persona_prev != selected_persona:
                    st.session_state.user_weights = categories.copy()
                    st.session_state.selected_persona_prev = selected_persona

                if "user_weights" not in st.session_state:
                    st.session_state.user_weights = categories.copy()
                for category in categories:
                    st.session_state.user_weights[category] = st.number_input(
                        f"{category}",
                        min_value=0.0,
                        max_value=1.0,
                        value=st.session_state.user_weights[category],
                        step=0.01,
                        key=f"slider_{category}",
                        on_change=normalize_weights
                        )

                    


                # Validates the sum of user-adjusted weights
                # Computes the total of all weights in session_state
                # Ensures user cannot generate report if Sum is 0, less than 1 or greater than 1
                # Ensures User can only generate report when total weight is equal to 1
                # Stores User Weights in st.session_state.active_weights so that we can directly use these weights if weight_mode is changed to User Based

                current_sum = round(sum(st.session_state.user_weights.values()), 2)

                if current_sum == 0:
                    st.error(f" Sum is {current_sum}. Total sum cannot be zero please increase value.")
                    st.stop()

                elif current_sum < 1.0:
                    st.warning(f"Sum is {current_sum} — You still need to assign more.")
                    st.stop()

                elif current_sum > 1.0:
                    st.error(f" Sum is {current_sum} — Exceeds 1.0 by {round(current_sum - 1.0, 2)}. Please reduce values.")
                    st.stop()

                else:
                    st.success("Weights are valid! Sum = 1.0")
                    st.session_state.active_weights = sort_weights_desc(st.session_state.user_weights)

             # ==================== Static (Default Weights) Toggle ================================================================================        

            # Static Weights
            # Uses Default Weights for the selected persona defined in "Persona_Weights"
             # Stores Static (Default) Weights in st.session_state.active_weights so that we can directly use these weights if weight_mode is changed to Static (Default Weights) 
            elif weight_mode == "Static (Default Weights)":
                default_weights = persona_weights[selected_persona]
                st.session_state.active_weights = sort_weights_desc(default_weights)


             # ==================== Dynamic (AI Optimized) Toggle ================================================================================

            # Dynamic Weights
            # Calls run_ai_weight_optimization to generate AI-Optimized Weights
            # Stores optimized weights and reasoning in streamlit session state
            # Stores Dynamic Weights in st.session_state.active_weights  so that we can directly use these weights if weight_mode is changed to Dynamic (AI Optimized) 
            elif weight_mode == "Dynamic (AI Optimized)":
                if "dynamic_weights" not in st.session_state:
                    final_weights, reasoning = run_ai_weight_optimization(
                    sector=selected_sector,
                    stage=selected_sheet,
                    tool=input_choice,
                    persona=selected_persona,
                    feature_categories=list(persona_weights[selected_persona].keys()),
                    initial_weights=persona_weights[selected_persona]
                )

                st.session_state.active_weights = sort_weights_desc(final_weights)
                st.session_state.dynamic_reasoning = reasoning

            # Show selected tool preview
            tool_row = df[df['Tool Name'] == input_choice].iloc[0]
            st.markdown(f"**Selected Tool:** {tool_row['Tool Name']} ({tool_row['Vendor']})")

            # ======== Create Button and Langgraph Execution for Report for single tool===================

            # Generates report for single tool when button is clicked
            # Prepares initial state with persona and active weights
            # Run graph (from selected_tool_comparison_report.py file) to generate report
            # Stores Result

            compare_button = st.button("🚀 Generate Report", type="primary", use_container_width=True)

            if compare_button:
                with st.spinner(f"Generating {selected_persona} report..."):
                    input_tool = tool_row[tool_columns].to_dict()
                    compare_tools = df[df['Tool Name'] != input_choice][tool_columns].to_dict('records')
                    
                    initial_state = {
                        "input_tool": input_tool,
                        "compare_tools": compare_tools,
                        "persona": selected_persona,
                        "active_weights": st.session_state.get("active_weights", persona_weights[selected_persona]),
                        "persona_focus_block": {},
                        "report": "",
                        "estimated_tokens": 0,
                        "actual_tokens": {},
                        "estimation_done": False
                    }

                    result = graph.invoke(initial_state)
                    st.session_state.comparison_result = result
                    st.rerun()

            
            # ==================== Create New Button for Report for  Comparison Between Selected tool and alternative tool ===================

            # Initializes Comparison tool state if not already set
            if "compare_tool" not in st.session_state:
                st.session_state.compare_tool = None

            if "alternative_tool_comparison_result" not in st.session_state:
                st.session_state.alternative_tool_comparison_result = None
                
            if "comparison_mode" not in st.session_state:
                st.session_state.comparison_mode = False

            st.markdown("---")
            st.subheader("🔁 Comparison Between Tools")
            # collect all unique tool names from the dataset
            all_tools = df['Tool Name'].dropna().unique().tolist()
            
            # Filters out the currently selected main tool and contain tools other than the selected tool
            compare_options = [t for t in all_tools if t != st.session_state.input_choice]
            
            # Sets a default comparison tool if none is selected or previous selection is invalid
            if compare_options:
                if st.session_state.compare_tool not in compare_options:
                    st.session_state.compare_tool = compare_options[0]
                
                # Dropdown to select a tool to compare with selected tool
                selected_compare_tool = st.selectbox(
                    "Select tool to compare with:",
                    options=compare_options,
                )
                
                # Updates session state with selected comparison tool
                st.session_state.compare_tool = selected_compare_tool
                
                # Comparison Button to trigger comparison between the main and selected tool
                compare_btn = st.button(
                    f"compare {st.session_state.input_choice} vs {st.session_state.compare_tool}",
                    type="secondary",
                    use_container_width=True
                )
                
                # ====Langgraph Execution for Report for Comparison Between Selected tool and alternative tool if Button is clicked===================

                # Handles tool comparison between selected tool and alternative tool when Button is clicked
                # Extracts selected and alternative tool data
                # Prepare langgraph state with persona and active weights
                # Run build_new_graph(from single_alternative_tool_comparison.py file) to generate report
                # Stores result in session 
                if compare_btn:
                    with st.spinner(f"Comparison between tools: {st.session_state.input_choice} vs {st.session_state.compare_tool}"):
                        input_tool = tool_row[tool_columns].to_dict()
                        alternative_tool = df[df['Tool Name'] == st.session_state.compare_tool][tool_columns].to_dict('records')[0]

                    new_state = {
                            "input_tool": input_tool,
                            "alternative_tool": alternative_tool,
                            "persona": selected_persona,
                            "active_weights": st.session_state.get("active_weights", persona_weights[selected_persona]),
                            "persona_focus_block": {},
                            "new_report": "",
                            "estimated_tokens": 0,
                            "actual_tokens": {},
                            "estimation_done": False
                    }
                        
                    new_result = new_graph.invoke(new_state)
                    st.session_state.alternative_tool_comparison_result = new_result
                    st.session_state.comparison_mode = True
                    st.rerun()


# ==================== Renders comparison report for single selected tool and provided download option ===================
with col2:
    st.subheader("📊 Generated Report")

    if st.session_state.comparison_result:
        result = st.session_state.comparison_result
        report = result["report"]

        st.success(f"Report generated for {st.session_state.selected_persona}!")

        docx_bytes = create_docx_from_markdown(report)
        st.download_button(
            "📥 Download as Word (.docx)",
            data=docx_bytes,
            file_name=f"Report_{st.session_state.input_choice.replace(' ', '_')}_{st.session_state.selected_persona.replace(' ', '_').replace('/', '')}.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            use_container_width=True
        )

        st.markdown("---")
        with st.container(border=True):
            st.markdown(report)
    else:
        st.info("Select a tool and persona, then click **Generate Report** to see the magic!")

# ==================== Renders new comaprison report between selected and alternative tool and provided download option ===================

    if st.session_state.comparison_mode:
        st.markdown("---")

        if st.session_state.alternative_tool_comparison_result:
            new_result = st.session_state.alternative_tool_comparison_result
            new_report = new_result["new_report"]
            
            st.success(f"Comparison Report generated for {st.session_state.input_choice} vs {st.session_state.compare_tool}!")

            docx_bytes = create_docx_from_markdown(new_report)
            st.download_button(
                "📥 Download Comparison Report (.docx)",
                data=docx_bytes,
                file_name=f"VS_{st.session_state.input_choice}_vs_{st.session_state.compare_tool}.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                use_container_width=True
                )
            st.markdown("---")
            with st.container(border=True):
                st.markdown(new_report, unsafe_allow_html=True)
    else:
        st.info("Select selected tool and alternative tool, then click **Compare_btn** to see the output!")    

st.sidebar.success("Persona-tailored structured reports ready!")