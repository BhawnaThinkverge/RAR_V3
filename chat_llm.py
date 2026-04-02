"""
Chat LLM Module - 3-Tier Excel Query System
============================================
Tier 1 — Direct Pandas  : count, list, filter, rank  → exact answer, ~0 retrieval tokens
Tier 2 — Smart Injection : compare, detail, category  → inject relevant rows, ~500 tokens
Tier 3 — Semantic RAG   : open / subjective questions → FAISS + context, ~800 tokens

Author: Research & Analysis Team
Version: 2.0
"""

import os
import re
import json
import pandas as pd
from typing import List, Tuple, Dict, Any, Optional
from dotenv import load_dotenv
from openai import OpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

# ─────────────────────────────────────────────────────────
#  CONSTANTS  –  columns used for RAG summary chunks
# ─────────────────────────────────────────────────────────
SUMMARY_COLS = [
    "Tool Name", "Tool Type", "Vendor", "Macro_Domain", "Micro_Specialty",
    "Cost", "Transformed: Pricing_Category", "Features", "Core Features",
    "User organization size", "Number of users", "Company size", "Age",
    "Cloud_Collaboration", "Has_Physics_Simulation", "Advanced_Compute_AI",
    "Transformed: AI_Integration_Maturity", "Transformed: AI_Integration_Status",
    "Specific_AI_Capabilities", "Zero Trust Architecture Support",
    "Transformed: Security_Architecture_Model", "Compliance_Certifications",
    "Licensing Model", "Transformed: License_Type",
    "Primary_Workflow_Focus", "Deployment_Type", "OS_Support",
    "Cross industry usage", "Transformed: Primary_Sector_Focus",
]

# Key columns for display in comparisons
DISPLAY_COLS = [
    "Tool Name", "Tool Type", "Vendor", "Cost",
    "Transformed: Pricing_Category", "Number of users", "Company size",
    "Macro_Domain", "Micro_Specialty", "User organization size",
]


class ExcelChatLLM:
    """
    3-tier conversational AI for Excel/tabular data.
    Uses direct pandas, smart context injection, or RAG depending on query type.
    """

    def __init__(
        self,
        excel_path: str,
        model: str = "gpt-4o",
        temperature: float = 0.1,
        k_retrieval: int = 8,
    ):
        self.excel_path = excel_path
        self.model = model
        self.temperature = temperature
        self.k_retrieval = k_retrieval

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables.")

        self.client = OpenAI(api_key=api_key)
        self.embeddings = OpenAIEmbeddings(api_key=api_key)

        self.df: Optional[pd.DataFrame] = None
        self.vector_store: Optional[FAISS] = None
        self.chat_history: List[Tuple[str, str]] = []
        self.token_usage: Dict[str, int] = {"prompt": 0, "completion": 0, "total": 0}

        self._initialize()

    # ─────────────────────────────────────────────────────
    #  INIT
    # ─────────────────────────────────────────────────────

    def _initialize(self) -> None:
        print("\n📊 Initializing ExcelChatLLM (v2 — 3-tier)...")
        self._load_excel()
        self._build_vector_store()
        print("✅ Ready.\n")

    def _load_excel(self) -> None:
        if not os.path.exists(self.excel_path):
            raise FileNotFoundError(f"File not found: {self.excel_path}")
        ext = self.excel_path.lower()
        self.df = (
            pd.read_csv(self.excel_path) if ext.endswith(".csv")
            else pd.read_excel(self.excel_path)
        )
        self.df.columns = self.df.columns.str.strip()
        self.df = self.df.fillna("")
        print(f"   Loaded: {len(self.df)} rows × {len(self.df.columns)} columns")

    def _build_vector_store(self) -> None:
        """
        Build FAISS from lightweight summary chunks (not full 298-col rows).
        Each tool gets ONE clean chunk containing ~25 key fields.
        This makes semantic search actually reliable.
        """
        print("   Building vector store from summary chunks...")
        chunks = []
        for _, row in self.df.iterrows():
            parts = []
            for col in SUMMARY_COLS:
                if col in self.df.columns:
                    val = str(row.get(col, "")).strip()
                    if val:
                        parts.append(f"{col}: {val}")
            if parts:
                chunks.append(" | ".join(parts))

        if not chunks:
            raise ValueError("No valid rows in the Excel file.")

        self.vector_store = FAISS.from_texts(
            chunks,
            self.embeddings,
            metadatas=[{"row_index": i} for i in range(len(chunks))],
        )
        print(f"   Vector store: {len(chunks)} summary chunks created.")

    # ─────────────────────────────────────────────────────
    #  INTENT CLASSIFIER
    # ─────────────────────────────────────────────────────

    def _classify_intent(self, question: str) -> str:
        """
        Returns one of: 'count' | 'list' | 'filter' | 'compare' | 'detail' | 'semantic'
        Uses fast keyword rules — no LLM call needed.
        """
        q = question.lower().strip()

        # COUNT
        count_patterns = [
            r"\bhow many\b", r"\btotal number\b", r"\bcount\b",
            r"\bnumber of tools\b", r"\bnumber of vendors\b",
        ]
        if any(re.search(p, q) for p in count_patterns):
            return "count"

        # LIST ALL
        list_patterns = [
            r"\blist all\b", r"\bshow all\b", r"\bgive me all\b",
            r"\ball tools\b", r"\ball vendors\b", r"\ball categories\b",
            r"\bnames of all\b", r"\btool names\b", r"\bwhat tools (are|exist|do)\b",
            r"\bwhich tools are (available|there|in)\b",
            r"\blist (the )?tools\b", r"\bshow (the )?tools\b",
        ]
        if any(re.search(p, q) for p in list_patterns):
            return "list"

        # COMPARE  (two or more named tools, or "vs", "compare", "difference")
        compare_patterns = [
            r"\bcompare\b", r"\bvs\.?\b", r"\bversus\b",
            r"\bdifference between\b", r"\bsimilarities\b",
        ]
        if any(re.search(p, q) for p in compare_patterns):
            return "compare"

        # DETAIL (single named tool)
        detail_patterns = [
            r"\btell me about\b", r"\bdetails (of|about|on)\b",
            r"\bwhat is\b.*\btool\b", r"\binfo (on|about)\b",
            r"\bfeatures of\b", r"\bprice of\b", r"\bcost of\b",
        ]
        if any(re.search(p, q) for p in detail_patterns):
            # Make sure a tool name is actually in the question
            tool_names = self.df["Tool Name"].str.lower().tolist()
            if any(name in q for name in tool_names):
                return "detail"

        # FILTER (by category, vendor, feature, etc.)
        filter_patterns = [
            r"\btools (that|with|having|which|for|supporting|in)\b",
            r"\bwhich tools\b", r"\btools by\b", r"\btools from\b",
            r"\bfilter\b", r"\bonly (show|list|give)\b",
            r"\brank\b", r"\btop \d+\b", r"\bbest \d+\b",
        ]
        if any(re.search(p, q) for p in filter_patterns):
            return "filter"

        # Default to semantic
        return "semantic"

    # ─────────────────────────────────────────────────────
    #  HELPER: call OpenAI chat
    # ─────────────────────────────────────────────────────

    def _chat(self, system: str, user: str, max_tokens: int = 1500) -> Tuple[str, Dict]:
        """Single OpenAI chat call. Returns (answer_text, token_dict)."""
        messages = [
            {"role": "system", "content": system},
        ]
        # Inject conversation history (last 6 turns)
        for q, a in self.chat_history[-3:]:
            messages.append({"role": "user", "content": q})
            messages.append({"role": "assistant", "content": a})
        messages.append({"role": "user", "content": user})

        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=max_tokens,
            messages=messages,
        )
        answer = resp.choices[0].message.content.strip()
        tokens = {
            "prompt": resp.usage.prompt_tokens,
            "completion": resp.usage.completion_tokens,
            "total": resp.usage.total_tokens,
        }
        self._update_tokens(tokens)
        return answer, tokens

    def _update_tokens(self, t: Dict) -> None:
        self.token_usage["prompt"] += t["prompt"]
        self.token_usage["completion"] += t["completion"]
        self.token_usage["total"] += t["total"]

    # ─────────────────────────────────────────────────────
    #  TIER 1 — DIRECT PANDAS HANDLERS
    # ─────────────────────────────────────────────────────

    def _handle_count(self, question: str) -> Dict:
        """Answer counting questions directly from the DataFrame."""
        q = question.lower()

        # Count total tools
        if any(x in q for x in ["tool", "item", "row", "record", "product", "software"]):
            total = len(self.df)
            answer = f"There are **{total} tools** in the dataset."
            # Also list them
            names = self.df["Tool Name"].tolist()
            answer += f"\n\nHere they are:\n" + "\n".join(f"{i+1}. {n}" for i, n in enumerate(names))
            return self._wrap(answer, [], "direct_pandas", 0, {})

        # Count vendors
        if "vendor" in q or "company" in q or "manufacturer" in q:
            vendors = self.df["Vendor"].nunique()
            vendor_list = self.df["Vendor"].unique().tolist()
            answer = f"There are **{vendors} unique vendors**:\n\n"
            answer += "\n".join(f"- {v}" for v in sorted(vendor_list))
            return self._wrap(answer, [], "direct_pandas", 0, {})

        # Count categories
        if "categor" in q or "type" in q or "domain" in q:
            types = self.df["Tool Type"].unique().tolist()
            answer = f"There are **{len(types)} tool categories**:\n\n"
            answer += "\n".join(f"{i+1}. {t}" for i, t in enumerate(types))
            return self._wrap(answer, [], "direct_pandas", 0, {})

        # Fallback: total tools
        total = len(self.df)
        answer = f"The dataset contains **{total} tools** across {self.df['Tool Type'].nunique()} categories from {self.df['Vendor'].nunique()} vendors."
        return self._wrap(answer, [], "direct_pandas", 0, {})

    def _handle_list(self, question: str) -> Dict:
        """Return a full list directly from the DataFrame."""
        q = question.lower()

        # List by vendor
        if "vendor" in q or "compan" in q:
            vendors = sorted(self.df["Vendor"].unique().tolist())
            answer = f"**{len(vendors)} Vendors in the dataset:**\n\n"
            answer += "\n".join(f"{i+1}. {v}" for i, v in enumerate(vendors))
            return self._wrap(answer, [], "direct_pandas", 0, {})

        # List by category
        if "categor" in q or "type" in q:
            cats = sorted(self.df["Tool Type"].unique().tolist())
            answer = f"**{len(cats)} Tool Categories:**\n\n"
            answer += "\n".join(f"{i+1}. {c}" for i, c in enumerate(cats))
            return self._wrap(answer, [], "direct_pandas", 0, {})

        # Default: list all tools with type
        tools = self.df[["Tool Name", "Tool Type", "Vendor"]].to_dict("records")
        total = len(tools)
        answer = f"**All {total} tools in the dataset:**\n\n"
        for i, t in enumerate(tools):
            answer += f"{i+1}. **{t['Tool Name']}** — {t['Tool Type']} ({t['Vendor']})\n"
        return self._wrap(answer, [], "direct_pandas", total, {})

    def _handle_filter(self, question: str) -> Dict:
        """
        Filter the DataFrame based on the question.
        Uses a quick LLM call to extract filter criteria, then applies pandas.
        """
        # Build a concise schema description
        col_summary = ", ".join([
            f"Tool Name", f"Tool Type (values: {', '.join(self.df['Tool Type'].unique()[:5])})",
            f"Vendor", f"Macro_Domain (values: {', '.join(self.df['Macro_Domain'].unique())})",
            "Number of users", "Company size (numeric)", "Age (numeric)",
            "Cloud_Collaboration (bool)", "Has_Physics_Simulation (bool)",
            "Advanced_Compute_AI (bool)", "Transformed: AI_Integration_Maturity",
            "Zero Trust Architecture Support", "Licensing Model",
            "User organization size", "Cross industry usage",
        ])

        tool_names_json = json.dumps(self.df["Tool Name"].tolist())

        filter_system = f"""You are a pandas query builder. Dataset has {len(self.df)} rows.
Available columns (subset): {col_summary}
All tool names: {tool_names_json}

Return ONLY a JSON object with these keys (omit any you don't need):
{{
  "str_filters": {{"ColumnName": "value_substring"}},
  "bool_filters": {{"ColumnName": true_or_false}},
  "tool_names": ["exact tool names if specific tools mentioned"],
  "sort_by": "column name",
  "sort_asc": true_or_false,
  "limit": number_or_null,
  "return_cols": ["col1","col2",...] 
}}
For string filters use partial lowercase match. No extra text, just JSON."""

        raw, tokens = self._chat(filter_system, question, max_tokens=400)

        # Parse the filter spec
        try:
            raw_clean = re.sub(r"```json|```", "", raw).strip()
            spec = json.loads(raw_clean)
        except Exception:
            # Fallback to semantic if JSON parse fails
            return self._handle_semantic(question)

        result_df = self.df.copy()

        # Apply string filters
        for col, val in spec.get("str_filters", {}).items():
            if col in result_df.columns:
                result_df = result_df[
                    result_df[col].astype(str).str.lower().str.contains(str(val).lower(), na=False)
                ]

        # Apply bool filters
        for col, val in spec.get("bool_filters", {}).items():
            if col in result_df.columns:
                result_df = result_df[result_df[col] == val]

        # Filter by tool names
        tool_names = spec.get("tool_names", [])
        if tool_names:
            result_df = result_df[result_df["Tool Name"].isin(tool_names)]

        # Sort
        sort_col = spec.get("sort_by")
        if sort_col and sort_col in result_df.columns:
            try:
                result_df = result_df.sort_values(
                    sort_col, ascending=spec.get("sort_asc", False)
                )
            except Exception:
                pass

        # Limit
        limit = spec.get("limit")
        if limit:
            result_df = result_df.head(int(limit))

        # Choose columns to show
        return_cols = spec.get("return_cols", [])
        show_cols = [c for c in return_cols if c in result_df.columns] or DISPLAY_COLS
        show_cols = [c for c in show_cols if c in result_df.columns]

        if result_df.empty:
            answer = "No tools matched your filter criteria."
            return self._wrap(answer, [], "direct_pandas", 0, tokens)

        # Format result as markdown table
        rows_text = result_df[show_cols].to_markdown(index=False) if len(result_df) <= 40 else result_df[show_cols].head(40).to_markdown(index=False)
        count = len(result_df)

        # Let LLM write a natural summary around the table
        summary_system = "You are a helpful data analyst. The user asked a question and you ran a query. Present the results clearly with a brief intro sentence, then the table, then a short insight."
        summary_prompt = f"Question: {question}\n\nQuery returned {count} tools:\n\n{rows_text}"
        answer, tokens2 = self._chat(summary_system, summary_prompt, max_tokens=800)

        tokens_combined = {k: tokens[k] + tokens2[k] for k in tokens}
        self._update_tokens(tokens2)

        sources = result_df["Tool Name"].tolist()
        return self._wrap(answer, sources, "direct_pandas", count, tokens_combined)

    # ─────────────────────────────────────────────────────
    #  TIER 2 — SMART CONTEXT INJECTION
    # ─────────────────────────────────────────────────────

    def _extract_tool_names_from_question(self, question: str) -> List[str]:
        """Find tool names mentioned in the question (case-insensitive)."""
        q_lower = question.lower()
        found = []
        for name in self.df["Tool Name"].unique():
            if name.lower() in q_lower:
                found.append(name)
        return list(dict.fromkeys(found))  # deduplicate, preserve order

    def _rows_to_markdown(self, rows_df: pd.DataFrame, max_cols: int = 30) -> str:  # need to give a sample subset rater than random ,
        """Convert a subset of the DataFrame to a readable markdown block."""
        cols = list(rows_df.columns[:max_cols])
        lines = []
        for _, row in rows_df.iterrows():
            lines.append(f"\n### {row.get('Tool Name', 'Unknown')}")
            for col in cols:
                val = str(row.get(col, "")).strip()
                if val:
                    lines.append(f"- **{col}**: {val}")
        return "\n".join(lines)

    def _handle_compare(self, question: str) -> Dict:
        """Compare two or more tools by injecting their full rows."""
        mentioned = self._extract_tool_names_from_question(question)

        if not mentioned:
            # Let LLM pick tools from the question
            pick_system = f"Return ONLY a JSON array of tool names from this list that the user wants to compare: {json.dumps(self.df['Tool Name'].tolist())}. No extra text."
            raw, tok = self._chat(pick_system, question, max_tokens=200)
            try:
                raw_clean = re.sub(r"```json|```", "", raw).strip()
                mentioned = json.loads(raw_clean)
            except Exception:
                mentioned = []

        if not mentioned:
            return self._handle_semantic(question)

        subset = self.df[self.df["Tool Name"].isin(mentioned)].drop_duplicates("Tool Name")
        data_block = self._rows_to_markdown(subset)

        system = f"""You are an expert engineering software analyst.
You have detailed data on {len(mentioned)} tools. Answer the user's comparison question precisely.
Use tables or structured lists. Be specific — reference actual values from the data.

TOOL DATA:
{data_block}"""

        answer, tokens = self._chat(system, question, max_tokens=1500)
        self.chat_history.append((question, answer))
        return self._wrap(answer, mentioned, "smart_injection", len(subset), tokens)

    def _handle_detail(self, question: str) -> Dict:
        """Get all details about a specific tool."""
        mentioned = self._extract_tool_names_from_question(question)
        if not mentioned:
            return self._handle_semantic(question)

        tool_name = mentioned[0]
        row = self.df[self.df["Tool Name"] == tool_name]
        if row.empty:
            return self._handle_semantic(question)

        data_block = self._rows_to_markdown(row)

        system = f"""You are an expert engineering software analyst.
Answer the user's question about {tool_name} using only the data provided.
Be specific and cite actual values.

TOOL DATA:
{data_block}"""

        answer, tokens = self._chat(system, question, max_tokens=1200)
        self.chat_history.append((question, answer))
        return self._wrap(answer, [tool_name], "smart_injection", 1, tokens)

    # ────────────────────────────────────────────────────---
    #  TIER 3 — SEMANTIC RAG
    # ─────────────────────────────────────────────────────

    def _handle_semantic(self, question: str) -> Dict:
        """FAISS retrieval + inject matching rows as context."""
        # Retrieve top-k summary chunks
        retriever = self.vector_store.as_retriever(search_kwargs={"k": self.k_retrieval})
        docs = retriever.get_relevant_documents(question)

        # Map chunks back to actual rows via row_index metadata
        row_indices = [d.metadata.get("row_index", -1) for d in docs]
        row_indices = [i for i in row_indices if 0 <= i < len(self.df)]
        row_indices = list(dict.fromkeys(row_indices))  # deduplicate

        subset = self.df.iloc[row_indices] if row_indices else self.df.head(self.k_retrieval)
        data_block = self._rows_to_markdown(subset, max_cols=25)

        # Also include dataset-level stats as a header
        stats = (
            f"Dataset: {len(self.df)} total tools | "
            f"{self.df['Tool Type'].nunique()} categories | "
            f"{self.df['Vendor'].nunique()} vendors\n"
            f"Categories: {', '.join(self.df['Tool Type'].unique())}"
        )

        system = f"""You are an expert engineering software analyst.
{stats}

Most relevant tool data for this question:
{data_block}

Answer accurately. If asking about totals or counts, use the dataset stats above, not just the retrieved tools.
If you are uncertain or the data doesn't cover the question, say so clearly."""

        answer, tokens = self._chat(system, question, max_tokens=1200)
        self.chat_history.append((question, answer))

        sources = subset["Tool Name"].tolist()
        return self._wrap(answer, sources, "semantic_rag", len(row_indices), tokens)

    # ─────────────────────────────────────────────────────
    #  RESPONSE WRAPPER
    # ─────────────────────────────────────────────────────

    def _wrap(
        self,
        answer: str,
        sources: List[str],
        retrieval_method: str,
        num_sources: int,
        tokens: Dict,
    ) -> Dict:
        """Standardize the response dict for frontend compatibility."""
        tok = tokens if tokens else {"prompt": 0, "completion": 0, "total": 0}
        return {
            "answer": answer,
            "sources": sources,
            "tokens_used": tok,
            "chat_history_length": len(self.chat_history),
            "retrieval_method": retrieval_method,
            "num_sources_retrieved": num_sources,
            # hybrid-mode keys (for frontend compatibility)
            "method": retrieval_method,
            "summary_included": True,
            "items_in_context": num_sources,
        }

    # ─────────────────────────────────────────────────────
    #  PUBLIC API  (same interface the frontend uses)
    # ─────────────────────────────────────────────────────

    def ask(self, question: str) -> Dict[str, Any]:
        """
        Main entry point. Routes to the right tier automatically.
        Compatible with the existing Streamlit frontend.
        """
        if not question.strip():
            raise ValueError("Question cannot be empty.")

        intent = self._classify_intent(question)
        print(f"🎯 Intent: {intent.upper()} — '{question[:60]}'")

        if intent == "count":
            result = self._handle_count(question)
        elif intent == "list":
            result = self._handle_list(question)
        elif intent == "filter":
            result = self._handle_filter(question)
        elif intent == "compare":
            result = self._handle_compare(question)
        elif intent == "detail":
            result = self._handle_detail(question)
        else:
            result = self._handle_semantic(question)

        # Update history for non-direct answers (direct ones already done inline)
        if intent in ("count", "list"):
            self.chat_history.append((question, result["answer"]))

        return result

    def ask_hybrid(self, question: str) -> Dict[str, Any]:
        """
        Hybrid mode (called from frontend's 'Use Hybrid RAG' checkbox).
        Uses full context injection regardless of query type.
        Keeps the same return signature for frontend compatibility.
        """
        if not question.strip():
            raise ValueError("Question cannot be empty.")

        print(f"🔄 Hybrid mode — '{question[:60]}'")

        # Always inject full tool list + relevant rows
        intent = self._classify_intent(question)

        if intent in ("count", "list"):
            # These are always exact — no need for LLM
            return self.ask(question)

        if intent == "compare":
            return self._handle_compare(question)

        if intent == "detail":
            return self._handle_detail(question)

        # For filter/semantic: inject all tool names + top semantic matches
        retriever = self.vector_store.as_retriever(search_kwargs={"k": 12})
        docs = retriever.get_relevant_documents(question)
        row_indices = list(dict.fromkeys(
            [d.metadata.get("row_index", -1) for d in docs
             if 0 <= d.metadata.get("row_index", -1) < len(self.df)]
        ))

        subset = self.df.iloc[row_indices] if row_indices else self.df.head(12)
        data_block = self._rows_to_markdown(subset, max_cols=30)

        all_tools_list = "\n".join(
            f"{i+1}. {row['Tool Name']} ({row['Tool Type']}, {row['Vendor']})"
            for i, (_, row) in enumerate(self.df.iterrows())
        )

        system = f"""You are an expert engineering software analyst with full access to a dataset of {len(self.df)} tools.

ALL TOOLS IN DATASET:
{all_tools_list}

DETAILED DATA FOR MOST RELEVANT TOOLS:
{data_block}

Answer the user's question accurately. Use exact figures from the data. Format clearly."""

        answer, tokens = self._chat(system, question, max_tokens=1500)
        self.chat_history.append((question, answer))

        sources = subset["Tool Name"].tolist()
        return self._wrap(answer, sources, "hybrid_rag", len(row_indices), tokens)

    def get_insights(self) -> Dict[str, Any]:
        """Generate dataset-level insights. Called from the Insights tab."""
        if self.df is None or self.df.empty:
            return {"insights": "No data loaded.", "tokens_used": {}, "data_summary": {}}

        # Build a concise overview — not the full 298-col dump
        category_counts = self.df["Tool Type"].value_counts().to_dict()
        vendor_counts = self.df["Vendor"].value_counts().head(10).to_dict()
        bool_cols = self.df.select_dtypes(include="bool").columns.tolist()
        bool_summary = {
            col: int(self.df[col].sum())
            for col in bool_cols[:15]
        }
        ai_dist = self.df["Transformed: AI_Integration_Maturity"].value_counts().to_dict() \
            if "Transformed: AI_Integration_Maturity" in self.df.columns else {}
        sample = self.df[DISPLAY_COLS[:8]].head(10).to_markdown(index=False)

        prompt = f"""Analyze this engineering tools dataset and give:
1. Key composition (categories, vendors)
2. Technology trends (AI, cloud, open source)
3. Market observations (vendor dominance, pricing patterns)
4. Gaps or interesting findings
5. Recommendations for a buyer / decision maker

DATASET OVERVIEW:
- Total tools: {len(self.df)}
- Categories: {json.dumps(category_counts, indent=2)}
- Top Vendors: {json.dumps(vendor_counts, indent=2)}
- Boolean Feature Counts: {json.dumps(bool_summary, indent=2)}
- AI Integration Distribution: {json.dumps(ai_dist, indent=2)}

SAMPLE DATA (first 10 tools):
{sample}

Be specific and data-driven."""

        answer, tokens = self._chat(
            "You are a senior analyst. Provide structured, insightful analysis.",
            prompt,
            max_tokens=1800,
        )

        data_summary = {
            "total_rows": len(self.df),
            "total_columns": len(self.df.columns),
            "columns": list(self.df.columns),
        }
        return {
            "insights": answer,
            "tokens_used": tokens,
            "data_summary": data_summary,
            "cumulative_tokens": self.token_usage.copy(),
        }

    def search_data(self, query: str, k: int = 5) -> List[str]:
        """Direct vector search — used in the Search tab."""
        if not self.vector_store:
            return []
        docs = self.vector_store.as_retriever(search_kwargs={"k": k}).get_relevant_documents(query)
        return [d.page_content for d in docs]

    def list_all_items(self, column: str = None) -> Dict[str, Any]:
        if self.df is None or self.df.empty:
            return {"items": [], "total": 0}
        if column and column in self.df.columns:
            items = self.df[column].dropna().unique().tolist()
        else:
            items = self.df.to_dict("records")
        return {
            "items": items,
            "total": len(items),
            "column": column,
        }

    def get_dataframe(self) -> pd.DataFrame:
        return self.df.copy() if self.df is not None else pd.DataFrame()

    def get_chat_history(self) -> List[Tuple[str, str]]:
        return self.chat_history.copy()

    def clear_history(self) -> None:
        self.chat_history = []
        print("🗑️  Chat history cleared.")

    def get_token_usage(self) -> Dict[str, int]:
        return self.token_usage.copy()

    def __repr__(self) -> str:
        rows = len(self.df) if self.df is not None else 0
        return f"ExcelChatLLM(file='{self.excel_path}', rows={rows}, history={len(self.chat_history)})"


# ─────────────────────────────────────────────────────────────────────────────
#  QUICK TEST (run: python chat_llm.py)
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    chat = ExcelChatLLM("Master_Sheets (2).xlsx")
    print("\n" + "="*60)

    tests = [
        "How many tools are there?",
        "List all tools",
        "Which tools have zero trust architecture support?",
        "Compare Siemens NX and Autodesk Fusion 360",
        "Tell me about PTC Creo",
        "Which tools are AI-native?",
        "Top 5 tools by company size",
    ]

    for q in tests:
        print(f"\n❓ {q}")
        result = chat.ask(q)
        print(f"✅ [{result['retrieval_method']}] {result['answer'][:120]}...")
        print(f"   Tokens: {result['tokens_used']['total']}")