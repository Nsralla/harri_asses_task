# load the saved random forest model and use it for prediction
import joblib
import streamlit as st
import time
from langchain_openai import ChatOpenAI
import os
from typing import TypedDict
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
from config import Settings
load_dotenv()

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), Settings.ML_MODEL_NAME)
rf_model = joblib.load(path)

class AgentState(TypedDict):
    employee_id: str
    user_input: list[float]
    attrition_prediction: float
    response_analysis: str

class LLMService:
    def __init__(self):
        self.model = rf_model
        self.llm = ChatOpenAI(model=Settings.LLM_MODEL_NAME, base_url=Settings.BASE_URL, api_key=os.getenv("API_KEY"))
        self.graph = None

    def predict_satisfaction(self, state: AgentState) -> AgentState:
        input_features = [state["user_input"]]
        prediction = self.model.predict_proba(input_features)
        
        print("Model Prediction Probabilities:", prediction)
        state["attrition_prediction"] = prediction[0][1]
        return state

    def call_llm(self, state: AgentState) -> AgentState:
        attrition_score = state["attrition_prediction"]
        if attrition_score >= 0.7:
            risk_level = "HIGH RISK"
        elif attrition_score >= 0.4:
            risk_level = "MODERATE RISK"
        else:
            risk_level = "LOW RISK"

        prompt = """
        You are an expert HR Analytics Assistant providing actionable insights to help managers retain valuable employees.

        CONTEXT:
        - Employee ID: {employee_id}
        - Attrition Risk Score: {attrition_score} (scale: 0.0 = very low risk, 1.0 = very high risk)
        - Risk Level: {risk_level}
        - Feature Order (24 features):
            [age, monthly_income, years_at_company, years_since_last_promotion,
             years_with_current_manager, distance_from_home, performance_rating,
             work_life_balance, job_satisfaction, environment_satisfaction, overtime_encoded,
             gender_female, gender_male, gender_other,
             marital_status_divorced, marital_status_married, marital_status_single,
             department_hr, department_it, department_marketing, department_rd, department_sales,
             business_travel_frequently, business_travel_rarely]
        - Employee Data Values: {input_features}

        Your task is to create a professional report for the HR manager with the following sections:

        HR Advisor Report - Employee {employee_id}

        1. Risk Assessment
        Provide a clear assessment of the employee's attrition risk level.

        2. Key Contributing Factors
        Identify the main factors from the employee data that may contribute to this risk.

        3. Recommendations
        Provide practical, evidence-based recommendations to reduce the employee's attrition risk.

        4. Expected Impact
        Describe the expected impact of implementing these recommendations.
        Ensure the report is clear, actionable, and tailored to help retain this specific employee.
        """

        prompt_template = PromptTemplate(
            input_variables=["employee_id", "attrition_score", "input_features", "risk_level"],
            template=prompt
        )

        chain = prompt_template | self.llm | StrOutputParser()
        response = chain.invoke({
            "employee_id": state["employee_id"],
            "attrition_score": attrition_score,
            "input_features": state["user_input"],
            "risk_level": risk_level
        })
        print("LLM Response:", response)
        state["response_analysis"] = response
        return state

    def build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("predictor", self.predict_satisfaction)
        graph.add_node("llm_processor", self.call_llm)

        graph.add_edge(START, "predictor")
        graph.add_edge("predictor", "llm_processor")
        graph.add_edge("llm_processor", END)

        self.graph = graph.compile()
        return self.graph

    def process_employee(self, employee_id: str, user_input: list[float]):
        print("-------------------------------------")
        print("User input features:", user_input)
        print("User input shape:", len(user_input))
        print("-------------------------------------")
        if self.graph is None:
            app = self.build_graph()
        else:
            app = self.graph

        initial_state = AgentState(
            employee_id=employee_id,
            user_input=user_input,
            attrition_prediction=0.0,
            response_analysis=""
        )
        response = app.invoke(initial_state)
        return response




def encode_categorical_features(gender, marital_status, department, business_travel):
    """
    Encodes categorical features into binary format for the model.
    Returns a list of encoded values in the expected order:
    [gender_female, gender_male, gender_other,
     marital_status_divorced, marital_status_married, marital_status_single,
     department_hr, department_it, department_marketing, department_rd, department_sales,
     business_travel_frequently, business_travel_rarely]
    """
    # Gender encoding
    gender_female = 1 if gender == "Female" else 0
    gender_male = 1 if gender == "Male" else 0
    gender_other = 1 if gender == "Other" else 0

    # Marital Status encoding
    marital_status_divorced = 1 if marital_status == "Divorced" else 0
    marital_status_married = 1 if marital_status == "Married" else 0
    marital_status_single = 1 if marital_status == "Single" else 0

    # Department encoding
    department_hr = 1 if department == "HR" else 0
    department_it = 1 if department == "IT" else 0
    department_marketing = 1 if department == "Marketing" else 0
    department_rd = 1 if department == "R&D" else 0
    department_sales = 1 if department == "Sales" else 0

    # Business Travel encoding
    business_travel_frequently = 1 if business_travel == "Travel Frequently" else 0
    business_travel_rarely = 1 if business_travel == "Travel Rarely" else 0

    return [
        gender_female, gender_male, gender_other,
        marital_status_divorced, marital_status_married, marital_status_single,
        department_hr, department_it, department_marketing, department_rd, department_sales,
        business_travel_frequently, business_travel_rarely
    ]

def main():
    st.set_page_config(page_title="Employee Attrition Prediction", layout="wide", initial_sidebar_state="expanded")

    st.title("Employee Attrition Prediction System")
    st.markdown("---")

    # Initialize LLM service
    if 'llm_service' not in st.session_state:
        st.session_state.llm_service = LLMService()

    # Create input form
    st.header("Employee Information")

    # Employee ID input
    employee_id = st.text_input("Employee ID", value="", placeholder="Enter employee ID (e.g., EMP001)")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Personal Details")
        age = st.number_input("Age", min_value=18, max_value=100, value=30, step=1)
        monthly_income = st.number_input("Monthly Income", min_value=0, max_value=1000000, value=5000, step=100)
        distance_from_home = st.number_input("Distance From Home (km)", min_value=0, max_value=500, value=10, step=1)

        gender = st.selectbox("Gender", ["Female", "Male", "Other"], index=0)
        marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"], index=0)

    with col2:
        st.subheader("Work Experience")
        years_at_company = st.number_input("Years At Company", min_value=0, max_value=50, value=5, step=1)
        years_since_last_promotion = st.number_input("Years Since Last Promotion", min_value=0, max_value=50, value=2, step=1)
        years_with_current_manager = st.number_input("Years With Current Manager", min_value=0, max_value=50, value=3, step=1)

        department = st.selectbox("Department", ["HR", "IT", "Marketing", "R&D", "Sales"], index=0)
        business_travel = st.selectbox("Business Travel", ["Non-Travel", "Travel Rarely", "Travel Frequently"], index=0)

    with col3:
        st.subheader("Job Ratings")
        performance_rating = st.slider("Performance Rating", min_value=1, max_value=5, value=3, step=1)
        work_life_balance = st.slider("Work Life Balance", min_value=1, max_value=5, value=3, step=1)
        job_satisfaction = st.slider("Job Satisfaction", min_value=1, max_value=5, value=3, step=1)
        environment_satisfaction = st.slider("Environment Satisfaction", min_value=1, max_value=5, value=3, step=1)

        overtime = st.selectbox("OverTime", ["No", "Yes"], index=0)
        overtime_encoded = 1 if overtime == "Yes" else 0

    st.markdown("---")

    # Submit button
    if st.button("Predict Attrition Risk", type="primary", use_container_width=True):
        # Validate employee ID
        if not employee_id or employee_id.strip() == "":
            st.error("Please enter an Employee ID before submitting.")
        else:
            # Encode categorical features
            categorical_encoded = encode_categorical_features(gender, marital_status, department, business_travel)

            # Prepare input features in the correct order (24 features total)
            # Order: [age, monthly_income, years_at_company, years_since_last_promotion,
            #         years_with_current_manager, distance_from_home, performance_rating,
            #         work_life_balance, job_satisfaction, environment_satisfaction, overtime_encoded,
            #         gender_female, gender_male, gender_other,
            #         marital_status_divorced, marital_status_married, marital_status_single,
            #         department_hr, department_it, department_marketing, department_rd, department_sales,
            #         business_travel_frequently, business_travel_rarely]
            user_input = [
                age, monthly_income, years_at_company, years_since_last_promotion,
                years_with_current_manager, distance_from_home, performance_rating,
                work_life_balance, job_satisfaction, environment_satisfaction,
                overtime_encoded
            ] + categorical_encoded

            # Show loading state
            with st.spinner("Analyzing employee data and generating report..."):
                try:
                    # Process the employee data
                    result = st.session_state.llm_service.process_employee(employee_id, user_input)

                    # Display results
                    st.success("Analysis Complete")
                    st.markdown("---")

                    # Display the prediction score
                    st.header("Prediction Results")
                    attrition_score = result.get("attrition_prediction", 0)

                    # Create a metric display
                    col_metric1, col_metric2 = st.columns(2)
                    with col_metric1:
                        st.metric("Attrition Risk Score", f"{attrition_score:.4f}")
                    # with col_metric2:
                    #     risk_percentage = attrition_score * 100
                    #     st.metric("Risk Percentage", f"{risk_percentage:.2f}%")

                    st.markdown("---")

                    # Display the LLM analysis
                    st.header("AI-Generated Analysis")
                    response_analysis = result.get("response_analysis", "")
                    st.markdown(response_analysis)

                except Exception as e:
                    st.error(f"An error occurred during prediction: {str(e)}")

if __name__ == "__main__":
    main()
