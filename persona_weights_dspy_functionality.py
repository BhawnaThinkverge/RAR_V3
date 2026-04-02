import streamlit as st
from typing import Dict, List
import hashlib
import dspy
import json

# ==================== Load Feature Categories For Scoring ==========================================================================================

# Read and Load Feature Category from feature_categories .json file
with open("feature_categories.json") as f:
    feature_categories = json.load(f)
    # print( feature_categories)

# Check for Duplicate items in each category
for k, v in  feature_categories.items():
    if len(v) != len(set(v)):
        print(f"Duplicate items found in {k}")

# check for empty category lists
for k, v in  feature_categories.items():
    if not v:
        print(f"Empty list found for {k}")


# Default Persona Weights Dictionary
persona_weights = {
    "Board / Executive Sponsor": {
        "Strategic & Market Alignment": 0.25,
        "Revenue and Financial Impact": 0.25,
        "Risk, Security & Privacy": 0.20,
        "Vendor & Ecosystem Stability": 0.15,
        "Sustainability, ESG & Change Management": 0.15,

    },
    "CIO / CTO": {
        "Revenue and Financial Impact": 0.15,
        "Integrations, Interoperability & Flexibility": 0.14,
        "Operational Efficiency & Performance": 0.12,
        "Technical Fit & Architecture": 0.10,
        "User Experience & Adoption": 0.09,
        "Strategic & Market Alignment": 0.08,
        "Risk, Security & Privacy": 0.07,
        "Disaster Recovery & Business Continuity" : 0.06,
        "Vendor & Ecosystem Stability": 0.06,
        "Maintainability, Extensibility & Customization": 0.05,
        "Sustainability, ESG & Change Management": 0.03,
        "Data Ownership & Portability": 0.05
    },
    "CDO / Head of Digital / Innovation": {
        "Strategic & Market Alignment": 0.25,
        "Innovation Velocity & Future Readiness": 0.25,
        "AI/ML & Intelligent Capabilities": 0.20, 
        "User Experience & Adoption": 0.15,
        "Risk, Security & Privacy": 0.10,
        "Sustainability, ESG & Change Management": 0.05
    },
    "CISO / Head of Cyber": {
        "Cyber Risk Identification": 0.15,
        "Security Standards Compliance & Legal Requirements": 0.14,
        "Access Control Authentication & Identity": 0.12,
        "Data Governance Privacy Controls & Geo Sovereignty": 0.11,
        "Network Security Infrastructure Protection": 0.10,
        "Vendor Risk Stability & Roadmap": 0.09,
        "Disaster Recovery & Business Continuity": 0.09,
        "Geo Political & Supply Chain Security Risk": 0.07,
        "Technical Risk": 0.07,
        "Change Management Risk": 0.04,
        "Sustainability, ESG & Change Management": 0.02
    },
    "Enterprise / Solution Architect": {
        "Technical Fit & Architecture": 0.4,
        "Integrations, Interoperability & Flexibility": 0.2,
        "Security Governance & Compliance Alignment": 0.2,
        "Extensibility Customization & Future Readiness": 0.2
    }
}

# Combines persona weights with feature categories
# Map each category to its weight and corresponsing features
# Returns persona-wise category mapping with weights and list of features (like [Market Fit, Innovation Potential etc])
def combine_categories(persona_weights, feature_categories):
    combined = {}

    for persona, categories in persona_weights.items():
        combined[persona] = {}

        for category, weight in categories.items():
            combined[persona][category] = {
                "weight": weight,
                "features": feature_categories.get(category, [])
            }

    return combined

result = combine_categories(persona_weights, feature_categories)
# print(result)




# ==================== DSPy Functions For Dynamic Weights ==========================================================================================

# Configures GPT 5.2 model in DSPy
if dspy.settings.lm is None:
    main_lm = dspy.LM(
        model="gpt-5.2",
        temperature=0,
        max_tokens=8000
    )
    dspy.settings.configure(
    lm=main_lm,
    track_usage=True
)

def normalize_weights(weights: Dict[str, float]) -> Dict[str, float]:
    """Normalize Weights so that their sum becomes 1.0
    It validates negative weights by capping them at 0.0 and distribute weights equally if total sum is zero"""
    if not weights:
        return {}

    validate_negative_weights = {k: max(0.0, float(v)) for k,v in weights.items()}
    total = sum(validate_negative_weights.values())

    if total == 0:
        n = len(validate_negative_weights)
        return {k: round(1/n, 2) for k,v in validate_negative_weights.items()}
    
    return {k:round(v / total, 2) for k,v in validate_negative_weights.items()}

class DynamicWeightSignature(dspy.Signature):
    """
    We are creating a schema for DSPy model which tells LLM what parameters exist, which inputs it will receive and what outputs it must generate
    """
    sector: str = dspy.InputField(desc="Industry Sector, e.g. Manufacturing, CyberSecurity etc")
    stage: str = dspy.InputField(desc="LifeCycle, e.g. Design, Planning etc")
    tool: str = dspy.InputField(desc="Tool being evaluated")
    persona: str = dspy.InputField(desc="Decision-maker persona")
    feature_categories: List[str] = dspy.InputField(desc="List of feature categories")
    initial_weights: Dict[str, float]  = dspy.InputField(desc="Initial category weights (0-1)")

    final_weights: Dict[str, float] = dspy.OutputField(desc="Optimized and normalized category weights (sum to 1)")
    reasoning: str = dspy.OutputField(desc="Reasoning and key insights explaining weight adjustments")

class DynamicWeightModule(dspy.Module):
    """ It is the main execution engine for DSPy that GEPA tunes and runs. 
    It uses DynamicWeightSignature and forces the model to think step by step and produce structured outputs
    This Module sends - 1) input data to LLM using ChainOfThought Reasoning
    2) Receives Predicted Weights
    3) Validates Weights (Ensures to allow weights for categories present in feature categories and not any other category)
    4) Normalizes weights to ensure sum = 1
    """
    def __init__(self):
        super().__init__()
        self.reasoner = dspy.ChainOfThought(DynamicWeightSignature)

    def forward(
            self,
            sector: str,
            stage: str,
            tool: str,
            persona: str,
            feature_categories: List[str],
            initial_weights: Dict[str, float],
    ):
        response = self.reasoner(
            sector=sector,
            stage=stage,
            tool=tool,
            persona=persona,
            feature_categories=feature_categories,
            initial_weights=initial_weights
        )

        validated_weights = {k: float(response.final_weights.get(k, 0.0)) for k in feature_categories}

        normalized = normalize_weights(validated_weights)

        return dspy.Prediction(
            final_weights=normalized,
            reasoning=response.reasoning
        )

    
    
## we create python list named train_examples, which contain multiple traning examples for DSPy program
## DSPy uses these examples to learn how to map inputs to outputs deterministically
train_examples = [
    dspy.Example(
        sector="Manufacturing",
        stage="Production",
        tool="Tulip",
        persona="Board / Executive Sponsor",
        feature_categories=[
            "Strategic & Market Alignment",
            "Revenue and Financial Impact",
            "Risk, Security & Privacy",
            "Vendor & Ecosystem Stability",
            "Sustainability, ESG & Change Management"

        ],
        initial_weights={
            "Strategic & Market Alignment": 0.25,
            "Revenue and Financial Impact": 0.25,
            "Risk, Security & Privacy": 0.20,
            "Vendor & Ecosystem Stability": 0.15,
            "Sustainability, ESG & Change Management": 0.15,
        },
        final_weights={
            "Strategic & Market Alignment": 0.27,
            "Revenue and Financial Impact": 0.27,
            "Risk, Security & Privacy": 0.18,
            "Vendor & Ecosystem Stability": 0.16,
            "Sustainability, ESG & Change Management": 0.12,
        },
        reasoning=("Board sponsors prioritize strategic direction and revenue impact in production decisions. Risk and vendor stability are important but secondary, while ESG is considered a supporting factor.")
    ).with_inputs("sector", "stage", "tool", "persona", "feature_categories", "initial_weights"),
    dspy.Example(
        sector="Manufacturing",
        stage="Supply Chain",
        tool="Infor Nexus",
        persona="Board / Executive Sponsor",
        feature_categories=[
            "Strategic & Market Alignment",
            "Revenue and Financial Impact",
            "Risk, Security & Privacy",
            "Vendor & Ecosystem Stability",
            "Sustainability, ESG & Change Management"

        ],
        initial_weights={
            "Strategic & Market Alignment": 0.25,
            "Revenue and Financial Impact": 0.25,
            "Risk, Security & Privacy": 0.20,
            "Vendor & Ecosystem Stability": 0.15,
            "Sustainability, ESG & Change Management": 0.15,
        },
        final_weights={
            "Strategic & Market Alignment": 0.26,
            "Revenue and Financial Impact": 0.26,
            "Risk, Security & Privacy": 0.19,
            "Vendor & Ecosystem Stability": 0.17,
            "Sustainability, ESG & Change Management": 0.12,
        },
        reasoning=("In supply chain contexts, board leaders maintain focus on revenue and strategy, with slightly higher attention to vendor reliability due to dependency risks.")
    ).with_inputs("sector", "stage", "tool", "persona", "feature_categories", "initial_weights"),
    dspy.Example(
        sector="Manufacturing",
        stage="Sales&Distribution",
        tool="HubSpot Sales Hub",
        persona="Board / Executive Sponsor",
        feature_categories=[
            "Strategic & Market Alignment",
            "Revenue and Financial Impact",
            "Risk, Security & Privacy",
            "Vendor & Ecosystem Stability",
            "Sustainability, ESG & Change Management"

        ],
        initial_weights={
            "Strategic & Market Alignment": 0.25,
            "Revenue and Financial Impact": 0.25,
            "Risk, Security & Privacy": 0.20,
            "Vendor & Ecosystem Stability": 0.15,
            "Sustainability, ESG & Change Management": 0.15,
        },
        final_weights={
            "Strategic & Market Alignment": 0.28,
            "Revenue and Financial Impact": 0.30,
            "Risk, Security & Privacy": 0.17,
            "Vendor & Ecosystem Stability": 0.13,
            "Sustainability, ESG & Change Management": 0.12,
        },
        reasoning=(
"Sales and distribution decisions emphasize revenue growth most strongly. Strategic alignment supports go-to-market success, while ESG and vendor factors play minor roles."
)
    ).with_inputs("sector", "stage", "tool", "persona", "feature_categories", "initial_weights"),
    dspy.Example(
        sector="Manufacturing",
        stage="Design",
        tool="Siemens NX",
        persona="CIO / CTO",
        feature_categories=[
            "Revenue and Financial Impact",
            "Integrations, Interoperability & Flexibility",
            "Operational Efficiency & Performance",
            "Technical Fit & Architecture",
            "User Experience & Adoption",
            "Strategic & Market Alignment",
            "Risk, Security & Privacy",
            "Disaster Recovery & Business Continuity",
            "Vendor & Ecosystem Stability",
            "Maintainability, Extensibility & Customization",
            "Sustainability, ESG & Change Management",
            "Data Ownership & Portability"

        ],
        initial_weights={
            "Revenue and Financial Impact": 0.15,
            "Integrations, Interoperability & Flexibility": 0.14,
            "Operational Efficiency & Performance": 0.12,
            "Technical Fit & Architecture": 0.10,
            "User Experience & Adoption": 0.09,
            "Strategic & Market Alignment": 0.08,
            "Risk, Security & Privacy": 0.07,
            "Disaster Recovery & Business Continuity" : 0.06,
            "Vendor & Ecosystem Stability": 0.06,
            "Maintainability, Extensibility & Customization": 0.05,
            "Sustainability, ESG & Change Management": 0.03,
            "Data Ownership & Portability": 0.05
        },
        final_weights={
            "Integrations, Interoperability & Flexibility": 0.17,
            "Technical Fit & Architecture": 0.14,
            "Revenue and Financial Impact": 0.14,
            "Operational Efficiency & Performance": 0.13,
            "Risk, Security & Privacy": 0.08,
            "User Experience & Adoption": 0.07,
            "Disaster Recovery & Business Continuity" : 0.07,
            "Vendor & Ecosystem Stability": 0.06,
            "Maintainability, Extensibility & Customization": 0.05,
            "Data Ownership & Portability": 0.05,
            "Strategic & Market Alignment": 0.03,
            "Sustainability, ESG & Change Management": 0.01,
        },
        reasoning=("CIOs prioritize system integration, architectural fit, and performance in design phases.Revenue impact is evaluated through technical feasibility rather than business growth alone.")
    ).with_inputs("sector", "stage", "tool", "persona", "feature_categories", "initial_weights"),
    dspy.Example(
        sector="Manufacturing",
        stage="Planning",
        tool="Oracle Supply Chain Planning Cloud",
        persona="CIO / CTO",
        feature_categories=[
            "Revenue and Financial Impact",
            "Integrations, Interoperability & Flexibility",
            "Operational Efficiency & Performance",
            "Technical Fit & Architecture",
            "User Experience & Adoption",
            "Strategic & Market Alignment",
            "Risk, Security & Privacy",
            "Disaster Recovery & Business Continuity",
            "Vendor & Ecosystem Stability",
            "Maintainability, Extensibility & Customization",
            "Sustainability, ESG & Change Management",
            "Data Ownership & Portability"

        ],
        initial_weights={
            "Revenue and Financial Impact": 0.15,
            "Integrations, Interoperability & Flexibility": 0.14,
            "Operational Efficiency & Performance": 0.12,
            "Technical Fit & Architecture": 0.10,
            "User Experience & Adoption": 0.09,
            "Strategic & Market Alignment": 0.08,
            "Risk, Security & Privacy": 0.07,
            "Disaster Recovery & Business Continuity" : 0.06,
            "Vendor & Ecosystem Stability": 0.06,
            "Maintainability, Extensibility & Customization": 0.05,
            "Sustainability, ESG & Change Management": 0.03,
            "Data Ownership & Portability": 0.05
        },
        final_weights={
            "Integrations, Interoperability & Flexibility": 0.16,
            "Revenue and Financial Impact": 0.15,
            "Operational Efficiency & Performance": 0.14,
            "Technical Fit & Architecture": 0.13,
            "Strategic & Market Alignment": 0.08,
            "Risk, Security & Privacy": 0.08,
            "User Experience & Adoption": 0.07,
            "Disaster Recovery & Business Continuity" : 0.07,
            "Vendor & Ecosystem Stability": 0.07,
            "Maintainability, Extensibility & Customization": 0.05,
            "Data Ownership & Portability": 0.02,
            "Sustainability, ESG & Change Management": 0.01,
        },
        reasoning=("During planning stages, CIOs balance integration and performance with financial predictability and vendor reliability."
)
    ).with_inputs("sector", "stage", "tool", "persona", "feature_categories", "initial_weights"),
    dspy.Example(
        sector="Manufacturing",
        stage="Quality & Testing",
        tool="MiniTab",
        persona="CIO / CTO",
        feature_categories=[
            "Revenue and Financial Impact",
            "Integrations, Interoperability & Flexibility",
            "Operational Efficiency & Performance",
            "Technical Fit & Architecture",
            "User Experience & Adoption",
            "Strategic & Market Alignment",
            "Risk, Security & Privacy",
            "Disaster Recovery & Business Continuity",
            "Vendor & Ecosystem Stability",
            "Maintainability, Extensibility & Customization",
            "Sustainability, ESG & Change Management",
            "Data Ownership & Portability"

        ],
        initial_weights={
            "Revenue and Financial Impact": 0.15,
            "Integrations, Interoperability & Flexibility": 0.14,
            "Operational Efficiency & Performance": 0.12,
            "Technical Fit & Architecture": 0.10,
            "User Experience & Adoption": 0.09,
            "Strategic & Market Alignment": 0.08,
            "Risk, Security & Privacy": 0.07,
            "Disaster Recovery & Business Continuity" : 0.06,
            "Vendor & Ecosystem Stability": 0.06,
            "Maintainability, Extensibility & Customization": 0.05,
            "Sustainability, ESG & Change Management": 0.03,
            "Data Ownership & Portability": 0.05
        },
        final_weights={
            "Operational Efficiency & Performance": 0.16,
            "Integrations, Interoperability & Flexibility": 0.14,
            "Technical Fit & Architecture": 0.14,
            "Revenue and Financial Impact": 0.12,
            "Risk, Security & Privacy": 0.10,
            "Disaster Recovery & Business Continuity" : 0.08,
            "User Experience & Adoption": 0.07,
            "Strategic & Market Alignment": 0.02,
            "Vendor & Ecosystem Stability": 0.06,
            "Maintainability, Extensibility & Customization": 0.05,
            "Sustainability, ESG & Change Management": 0.01,
            "Data Ownership & Portability": 0.05
        },
        reasoning=("Quality and testing phases require emphasis on performance stability, reliability, and risk control,while revenue considerations are secondary."
)

    ).with_inputs("sector", "stage", "tool", "persona", "feature_categories", "initial_weights"),
    dspy.Example(
    sector="Manufacturing",
    stage="R&D",
    tool="Solid Edge",
    persona="CDO / Head of Digital / Innovation",
    feature_categories=[
        "Strategic & Market Alignment",
            "Innovation Velocity & Future Readiness",
            "AI/ML & Intelligent Capabilities",
            "User Experience & Adoption",
            "Risk, Security & Privacy",
            "Sustainability, ESG & Change Management"

        ],
        initial_weights={
            "Strategic & Market Alignment": 0.25,
            "Innovation Velocity & Future Readiness": 0.25,
            "AI/ML & Intelligent Capabilities": 0.20, 
            "User Experience & Adoption": 0.15,
            "Risk, Security & Privacy": 0.10,
            "Sustainability, ESG & Change Management": 0.05
        },
        final_weights={
            "Innovation Velocity & Future Readiness": 0.27,
            "Strategic & Market Alignment": 0.26,
            "AI/ML & Intelligent Capabilities": 0.22, 
            "User Experience & Adoption": 0.14,
            "Risk, Security & Privacy": 0.07,
            "Sustainability, ESG & Change Management": 0.04
        },
            reasoning=("In R&D contexts, digital leaders prioritize innovation speed, AI capabilities,and future differentiation. Risk and ESG are acknowledged but intentionally deprioritized."
)
    ).with_inputs("sector", "stage", "tool", "persona", "feature_categories", "initial_weights"),
    dspy.Example(
        sector="Manufacturing",
        stage="Packaging",
        tool="LabelFlow",
        persona="CDO / Head of Digital / Innovation",
        feature_categories=[
            "Strategic & Market Alignment",
            "Innovation Velocity & Future Readiness",
            "AI/ML & Intelligent Capabilities",
            "User Experience & Adoption",
            "Risk, Security & Privacy",
            "Sustainability, ESG & Change Management"

        ],
        initial_weights={
            "Strategic & Market Alignment": 0.25,
            "Innovation Velocity & Future Readiness": 0.25,
            "AI/ML & Intelligent Capabilities": 0.20, 
            "User Experience & Adoption": 0.15,
            "Risk, Security & Privacy": 0.10,
            "Sustainability, ESG & Change Management": 0.05
        },
        final_weights={
            "Innovation Velocity & Future Readiness": 0.26,
            "Strategic & Market Alignment": 0.25,
            "AI/ML & Intelligent Capabilities": 0.21, 
            "User Experience & Adoption": 0.17,
            "Risk, Security & Privacy": 0.07,
            "Sustainability, ESG & Change Management": 0.04
        },
        reasoning=("In packaging workflows, the CDO emphasizes fast experimentation and user adoption, while maintaining moderate focus on AI enablement.")

    ).with_inputs("sector", "stage", "tool", "persona", "feature_categories", "initial_weights"),
    dspy.Example(
        sector="Manufacturing",
        stage="Design",
        tool="Rhino 3D",
        persona="CDO / Head of Digital / Innovation",
        feature_categories=[
            "Strategic & Market Alignment",
            "Innovation Velocity & Future Readiness",
            "AI/ML & Intelligent Capabilities",
            "User Experience & Adoption",
            "Risk, Security & Privacy",
            "Sustainability, ESG & Change Management"

        ],
        initial_weights={
            "Strategic & Market Alignment": 0.25,
            "Innovation Velocity & Future Readiness": 0.25,
            "AI/ML & Intelligent Capabilities": 0.20, 
            "User Experience & Adoption": 0.15,
            "Risk, Security & Privacy": 0.10,
            "Sustainability, ESG & Change Management": 0.05
        },
        final_weights={
            "Strategic & Market Alignment": 0.27,
            "Innovation Velocity & Future Readiness": 0.26,
            "AI/ML & Intelligent Capabilities": 0.20, 
            "User Experience & Adoption": 0.17,
            "Risk, Security & Privacy": 0.06,
            "Sustainability, ESG & Change Management": 0.04
        },
        reasoning=("Design-stage tools are evaluated primarily on creativity enablement, UX adoption,and innovation flexibility rather than security or sustainability concerns.")

    ).with_inputs("sector", "stage", "tool", "persona", "feature_categories", "initial_weights"),
    dspy.Example(
        sector="Manufacturing",
        stage="Production",
        tool="ProShop ERP",
        persona="CISO / Head of Cyber",
        feature_categories=[
            "Cyber Risk Identification",
            "Security Standards Compliance & Legal Requirements",
            "Access Control Authentication & Identity",
            "Data Governance Privacy Controls & Geo Sovereignty",
            "Network Security Infrastructure Protection",
            "Vendor Risk Stability & Roadmap",
            "Disaster Recovery & Business Continuity",
            "Geo Political & Supply Chain Security Risk",
            "Technical Risk",
            "Change Management Risk",
            "Sustainability, ESG & Change Management"

        ],
        initial_weights={
            "Cyber Risk Identification": 0.15,
            "Security Standards Compliance & Legal Requirements": 0.14,
            "Access Control Authentication & Identity": 0.12,
            "Data Governance Privacy Controls & Geo Sovereignty": 0.11,
            "Network Security Infrastructure Protection": 0.10,
            "Vendor Risk Stability & Roadmap": 0.09,
            "Disaster Recovery & Business Continuity": 0.09,
            "Geo Political & Supply Chain Security Risk": 0.07,
            "Technical Risk": 0.07,
            "Change Management Risk": 0.04,
            "Sustainability, ESG & Change Management": 0.02
        },
        final_weights={
            "Cyber Risk Identification": 0.18,
            "Security Standards Compliance & Legal Requirements": 0.16,
            "Access Control Authentication & Identity": 0.13,
            "Data Governance Privacy Controls & Geo Sovereignty": 0.12,
            "Network Security Infrastructure Protection": 0.11,
            "Disaster Recovery & Business Continuity": 0.11,
            "Vendor Risk Stability & Roadmap": 0.09,
            "Geo Political & Supply Chain Security Risk": 0.05,
            "Technical Risk": 0.03,
            "Change Management Risk": 0.01,
            "Sustainability, ESG & Change Management": 0.01
        },
        reasoning=("In production environments, CISOs heavily prioritize cyber risk identification, compliance, access control, and business continuity. ESG is not a decision driver.")
    ).with_inputs("sector", "stage", "tool", "persona", "feature_categories", "initial_weights"),
    dspy.Example(
        sector="Manufacturing",
        stage="Design",
        tool="SketchUp",
        persona="CISO / Head of Cyber",
        feature_categories=[
            "Cyber Risk Identification",
            "Security Standards Compliance & Legal Requirements",
            "Access Control Authentication & Identity",
            "Data Governance Privacy Controls & Geo Sovereignty",
            "Network Security Infrastructure Protection",
            "Vendor Risk Stability & Roadmap",
            "Disaster Recovery & Business Continuity",
            "Geo Political & Supply Chain Security Risk",
            "Technical Risk",
            "Change Management Risk",
            "Sustainability, ESG & Change Management"

        ],
        initial_weights={
            "Cyber Risk Identification": 0.15,
            "Security Standards Compliance & Legal Requirements": 0.14,
            "Access Control Authentication & Identity": 0.12,
            "Data Governance Privacy Controls & Geo Sovereignty": 0.11,
            "Network Security Infrastructure Protection": 0.10,
            "Vendor Risk Stability & Roadmap": 0.09,
            "Disaster Recovery & Business Continuity": 0.09,
            "Geo Political & Supply Chain Security Risk": 0.07,
            "Technical Risk": 0.07,
            "Change Management Risk": 0.04,
            "Sustainability, ESG & Change Management": 0.02
        },
        final_weights={
            "Cyber Risk Identification": 0.16,
            "Security Standards Compliance & Legal Requirements": 0.15,
            "Access Control Authentication & Identity": 0.13,
            "Data Governance Privacy Controls & Geo Sovereignty": 0.12,
            "Network Security Infrastructure Protection": 0.10,
            "Vendor Risk Stability & Roadmap": 0.09,
            "Disaster Recovery & Business Continuity": 0.10,
            "Geo Political & Supply Chain Security Risk": 0.07,
            "Technical Risk": 0.05,
            "Change Management Risk": 0.02,
            "Sustainability, ESG & Change Management": 0.01
        },
        reasoning=(" During design phases, CISOs maintain strong focus on compliance, access controls, and data governance while slightly relaxing infrastructure risk concerns."
)
    ).with_inputs("sector", "stage", "tool", "persona", "feature_categories", "initial_weights"),
    dspy.Example(
        sector="Manufacturing",
        stage="Planning",
        tool="Oracle Supply Chain Planning Cloud",
        persona="CISO / Head of Cyber",
        feature_categories=[
            "Cyber Risk Identification",
            "Security Standards Compliance & Legal Requirements",
            "Access Control Authentication & Identity",
            "Data Governance Privacy Controls & Geo Sovereignty",
            "Network Security Infrastructure Protection",
            "Vendor Risk Stability & Roadmap",
            "Disaster Recovery & Business Continuity",
            "Geo Political & Supply Chain Security Risk",
            "Technical Risk",
            "Change Management Risk",
            "Sustainability, ESG & Change Management"

        ],
        initial_weights={
            "Cyber Risk Identification": 0.15,
            "Security Standards Compliance & Legal Requirements": 0.14,
            "Access Control Authentication & Identity": 0.12,
            "Data Governance Privacy Controls & Geo Sovereignty": 0.11,
            "Network Security Infrastructure Protection": 0.10,
            "Vendor Risk Stability & Roadmap": 0.09,
            "Disaster Recovery & Business Continuity": 0.09,
            "Geo Political & Supply Chain Security Risk": 0.07,
            "Technical Risk": 0.07,
            "Change Management Risk": 0.04,
            "Sustainability, ESG & Change Management": 0.02
        },
        final_weights={
            "Cyber Risk Identification": 0.17,
            "Security Standards Compliance & Legal Requirements": 0.16,
            "Access Control Authentication & Identity": 0.12,
            "Data Governance Privacy Controls & Geo Sovereignty": 0.12,
            "Disaster Recovery & Business Continuity": 0.11,
            "Network Security Infrastructure Protection": 0.10,
            "Vendor Risk Stability & Roadmap": 0.10,
            "Geo Political & Supply Chain Security Risk": 0.07,
            "Technical Risk": 0.03,
            "Change Management Risk": 0.01,
            "Sustainability, ESG & Change Management": 0.01
        },
        reasoning="Planning phases for CISOs emphasize risk identification and compliance with moderate vendor focus."
    ).with_inputs("sector", "stage", "tool", "persona", "feature_categories", "initial_weights"),
    dspy.Example(
        sector="Manufacturing",
        stage="Design",
        tool="Alias Design",
        persona="Enterprise / Solution Architect",
        feature_categories=[
            "Technical Fit & Architecture",
            "Integrations, Interoperability & Flexibility",
            "Security Governance & Compliance Alignment",
            "Extensibility Customization & Future Readiness"

        ],
        initial_weights={
            "Technical Fit & Architecture": 0.4,
            "Integrations, Interoperability & Flexibility": 0.2,
            "Security Governance & Compliance Alignment": 0.2,
            "Extensibility Customization & Future Readiness": 0.2
        },
        final_weights={
            "Technical Fit & Architecture": 0.45,
            "Integrations, Interoperability & Flexibility": 0.25,
            "Security Governance & Compliance Alignment": 0.15,
            "Extensibility Customization & Future Readiness": 0.15
        },
        reasoning=("Enterprise architects prioritize architectural fit and integration capabilities during early design stages.")
    ).with_inputs("sector", "stage", "tool", "persona", "feature_categories", "initial_weights"),
    dspy.Example(
        sector="Manufacturing",
        stage="Planning",
        tool="Syncron Inventory",
        persona="Enterprise / Solution Architect",
        feature_categories=[
            "Technical Fit & Architecture",
            "Integrations, Interoperability & Flexibility",
            "Security Governance & Compliance Alignment",
            "Extensibility Customization & Future Readiness"

        ],
        initial_weights={
            "Technical Fit & Architecture": 0.4,
            "Integrations, Interoperability & Flexibility": 0.2,
            "Security Governance & Compliance Alignment": 0.2,
            "Extensibility Customization & Future Readiness": 0.2
        },
        final_weights={
            "Technical Fit & Architecture": 0.40,
            "Integrations, Interoperability & Flexibility": 0.30,
            "Security Governance & Compliance Alignment": 0.15,
            "Extensibility Customization & Future Readiness": 0.15
        },
        reasoning=("Planning systems require stronger interoperability across platforms, while maintaining architectural consistency.")
    ).with_inputs("sector", "stage", "tool", "persona", "feature_categories", "initial_weights"),
    dspy.Example(
        sector="Manufacturing",
        stage="R&D",
        tool="Altium Designer",
        persona="Enterprise / Solution Architect",
        feature_categories=[
            "Technical Fit & Architecture",
            "Integrations, Interoperability & Flexibility",
            "Security Governance & Compliance Alignment",
            "Extensibility Customization & Future Readiness"

        ],
        initial_weights={
            "Technical Fit & Architecture": 0.4,
            "Integrations, Interoperability & Flexibility": 0.2,
            "Security Governance & Compliance Alignment": 0.2,
            "Extensibility Customization & Future Readiness": 0.2
        },
        final_weights={
            "Technical Fit & Architecture": 0.42,
            "Integrations, Interoperability & Flexibility": 0.28,
            "Security Governance & Compliance Alignment": 0.15,
            "Extensibility Customization & Future Readiness": 0.15
        },
        reasoning=("In R&D tools, solution architects focus on extensible architectures and seamless integration with existing engineering ecosystems.")
    ).with_inputs("sector", "stage", "tool", "persona", "feature_categories", "initial_weights"),
]

## we define a custom evaluation metric for DSPy , DSPy will call this function to score model outputs and will consider the best scoring output
def dynamic_weight_metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    """
    This function scores how close the model prediction is to expected output

    1) Compares each key value (gold vs predicted)
    2) Gives higher score for closer values (Means it gives higher score to that category for which value of expected output and predicted output is closer)
    3) It penalizes extra weights and missing weights (e.g If a category is not in expected output in training_examples , but model invent a new category and give weight by itself or if a category is in expected output but model do not consider it])

    gold: expected output from training example (final_weights)
    pred: model prediction (dspy.Prediction)
    trace: internal execution trace 
    pred_name: name of the prediction field
    pred_trace: trace for that prediction
    """
    if gold is None or pred is None:
        return 0.0
    
    if not hasattr(pred, "final_weights"):
        return 0.0
    
    score = 0.0
    count = 0
    for k, gold_value in gold.items():
        pred_value = pred.final_weights.get(k, 0.0)

        try:
            g_val = float(gold_value)
        except (ValueError, TypeError):
            g_val = 0.0

        try:
            p_val = float(pred_value)
        except(ValueError, TypeError):
            p_val = 0.0

        score += max(0.0, 1.0 - abs(g_val - p_val))
        count += 1

    extra_value = set(pred.final_weights.keys()) - set(gold.keys())
    score -= 0.1 * len(extra_value)

    missing_value = set(gold.keys()) - set(pred.final_weights.keys())
    score -= 0.1 * len(missing_value)


    if count == 0:
        return 0.0
    
    final_score = score/count
    return max(0.0, final_score)

# If any change happens in training_examples, It will help streamlit cache know when to re-run optimization (get_compiled_optimizer)
def cache_again_changed_data(data):
    return hashlib.md5(str(data).encode()).hexdigest()

new_cache = cache_again_changed_data(train_examples)


@st.cache_resource
def get_compiled_optimizer(_train_examples, new_cache):
    """Here we creates and compile DSPy optimizer and use caching to avoid recompiling every time
    Train and Optimize the dspy model
    1) Initializes GEPA Optimizer
    2) Use Custom metric for scoring
    3) Compiles DynamicWeightModule Using Training Data
    4) Returns Optimized Module"""
    try:
        optimizer = dspy.GEPA(
        metric=dynamic_weight_metric,
        reflection_lm=dspy.settings.lm,  
        max_metric_calls = 10
        )
        return optimizer.compile(
            DynamicWeightModule(),
            trainset=train_examples
        )

    except Exception as e:
        print("Optimizer failed:", e)
        return DynamicWeightModule

def run_ai_weight_optimization(sector, stage, tool, persona, feature_categories, initial_weights):
    """In this function we use that trained model (The model which is trained in get_compiled_optimizer function) to generate weights and reasoning
    1) Loads compiled optimizer
    2) sends input data to model
    3) Gets Optimized Weights and Reasoning, we will use these weights to pass in LLM
    """
    try:
        optimized_module = get_compiled_optimizer(train_examples, new_cache)
        result = optimized_module(
            sector=sector,
            stage=stage,
            tool=tool,
            persona=persona,
            feature_categories=feature_categories,
            initial_weights=initial_weights
        )
        final_weights = {k: result.final_weights.get(k, 0.0) for k in feature_categories}
        return final_weights, result.reasoning

    except Exception as e:
        print("Error:", e)
        return initial_weights, "Fallback due to error"
