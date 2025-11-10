x# AI-ML/GenAI Engineer Technical Assignment
## Employee Attrition Prediction & HR Advisor

**Submission Format:** Code repository (GitHub)

---

## Background

You are working as an AI-ML Engineer for a mid-sized company experiencing higher-than-expected employee turnover. The HR department has collected historical employee data and needs your help to:

1. **Predict** which employees are at risk of leaving the company
2. **Explain** the predictions in a way that HR managers can understand and act upon

Your task is to build both a predictive model and an intelligent agent that can communicate insights effectively to non-technical stakeholders.

---

## Dataset Description

You are provided with `employee_attrition_data.csv` containing historical records of 5,000 employees with the following features:

### Numerical Features
- **Age**: Employee age in years
- **MonthlyIncome**: Monthly salary in USD
- **YearsAtCompany**: Total years the employee has been with the company
- **YearsSinceLastPromotion**: Years since the employee's last promotion
- **YearsWithCurrentManager**: Years working under the current manager
- **DistanceFromHome**: Distance from home to office in miles
- **PerformanceRating**: Performance score (1-5 scale, 5 being highest)
- **WorkLifeBalance**: Self-reported work-life balance (1-5 scale, 5 being best)
- **JobSatisfaction**: Self-reported job satisfaction (1-5 scale, 5 being highest)
- **EnvironmentSatisfaction**: Satisfaction with work environment (1-5 scale, 5 being highest)

### Categorical Features
- **Department**: Employee's department (Sales, R&D, HR, IT, Finance, Marketing)
- **JobRole**: Specific job role (e.g., Manager, Engineer, Analyst, Sales Representative)
- **Gender**: Male, Female, or Other
- **MaritalStatus**: Single, Married, or Divorced
- **EducationField**: Field of education (e.g., Engineering, Business, Medical, Life Sciences, Marketing, Other)
- **BusinessTravel**: Travel frequency (Non-Travel, Travel_Rarely, Travel_Frequently)
- **OverTime**: Whether employee works overtime (Yes/No)
- **Attrition**: Whether the employee left the company (Yes/No)


---

## Assignment Tasks

### Part 1: Predictive Model

Build and train a machine learning model to predict which employees are at risk of leaving the company. Your solution should include:

1. **Exploratory Data Analysis (EDA) - REQUIRED**
   - **You must demonstrate EDA efforts**
   - Show basic dataset overview (shape, data types, missing values)
   - Create 2-3 key visualizations that reveal insights about the outcome of interest
   - Document 3-5 key observations that inform your modeling approach
   - *Note: Quality over quantity - focus on insights that matter*
   
2. **Data Preprocessing**
   - Handle missing values appropriately
   - Engineer features if beneficial
   - Handle categorical variables (encoding)
   - Address class imbalance if needed
   - Scale/normalize features as appropriate

3. **Model Development**
   - Select and train appropriate ML model(s)
   - Justify your model choice based on EDA insights
   - Perform proper train-test split or cross-validation
   - Tune hyperparameters if time permits

4. **Model Evaluation**
   - Use appropriate metrics for imbalanced classification
   - Provide performance analysis
   - Identify important features/drivers of the predicted outcome
   - Validate that results align with EDA findings

### Part 2: HR Advisor Agent

Create an intelligent agent that interprets your model's predictions and communicates insights in human-understandable language. The agent should be able to:

1. **Explain Individual Predictions**
   - Given an employee record, explain why they are at risk (or not)
   - Highlight the key factors driving the prediction
   - Use natural language that HR managers can understand

2. **Provide Actionable Recommendations**
   - Suggest specific retention strategies based on risk factors
   - Prioritize interventions based on impact potential

3. **Interactive Capabilities** (bonus, if time permits)
   - Answer "what-if" questions (e.g., "What if we promoted this employee?")
   - Provide department-level or aggregate insights

**Technology Choice**: You may use any approach you deem appropriate (rule-based systems, LLMs, prompt engineering, RAG, custom NLG, etc.). Justify your choice in the README.

---

## Expected Output Examples

To help you understand what we're looking for, here are examples of expected outputs:

### Part 1: Model Output Example

Your model should provide predictions with performance metrics:

```
Sample Predictions:
Employee ID: 1523 | Risk: High (0.87) | Actual: Yes
Employee ID: 2841 | Risk: Low (0.12) | Actual: No
Employee ID: 3156 | Risk: Medium (0.54) | Actual: Yes
```

### Part 2: Agent Output Example

Your agent should explain predictions in natural language:

```
INPUT: Explain why Employee 1523 is at high risk

AGENT OUTPUT:
Employee 1523 has a HIGH ATTRITION RISK (87% probability).

Key Risk Factors:
• Low Job Satisfaction (2/5) - Major concern
• No promotion in 6 years - Career stagnation indicator
• Works overtime regularly - Work-life balance issue
• Below-market compensation for tenure level

Recommended Actions:
1. IMMEDIATE: Schedule 1-on-1 meeting to discuss career growth
2. HIGH PRIORITY: Review compensation adjustment (15-20% below market)
3. MEDIUM PRIORITY: Discuss overtime reduction and workload management
4. Consider promotion path or lateral move to re-engage

Estimated Impact: Addressing these factors could reduce attrition risk by 40-50%
```

---

## Submission Requirements

Your submission should include:

1. **Code**
   - Well-organized Python code (Jupyter notebooks and/or Python scripts)
   - Clear structure and comments
   - Requirements file (requirements.txt)

2. **README.md**
   - Setup and installation instructions
   - How to run your model training
   - How to use the HR Advisor agent
   - Your approach and methodology
   - Key findings and insights
   - Technology choices and justifications
   - Assumptions made

3. **Demo/Examples**
   - Key EDA visualizations and insights (2-3 plots maximum)
   - Example predictions with agent explanations (similar to the format shown above)

---

## Evaluation Guidelines

Your submission will be evaluated on:

### Technical Competence
- **Exploratory Data Analysis**: Depth and quality of data exploration, visualizations, and insights derived
- **Data Preprocessing**: Appropriate handling of missing values, feature engineering, and encoding
- **Model Selection**: Appropriateness of model choice and justification
- **Model Performance**: Evaluation methodology and results for imbalanced classification
- **Code Quality**: Structure, documentation, and best practices

### Agent Quality
- Clarity and usefulness of explanations
- Quality of natural language generation
- Practical value of recommendations
- User experience design

### Problem-Solving Approach
- Understanding of the business problem
- Creative solutions and feature engineering
- Handling of edge cases
- Time management and prioritization

### Communication
- Code documentation and README quality
- Ability to explain technical concepts clearly
- Professional presentation of results

---

## Tips for Success

- **Time Management**: While your model is training, you can work on building and refining the agent.
- **Start Simple**: Get a working end-to-end solution first, then iterate and improve.
- **Focus on Value**: Prioritize components that demonstrate your skills and provide business value.
- **Documentation Matters**: Clear documentation is part of the evaluation.
- **Test Your Code**: Ensure your submission runs without errors on a fresh environment.

---

## Submission Instructions

Submit your solution as:
- A GitHub repository link

Ensure all files are included and the README has clear instructions to reproduce your results.

**Good luck!**

