# Employee Attrition Prediction System

An AI-powered employee attrition prediction system built with Streamlit, LangChain, and a Random Forest machine learning model. The application predicts employee attrition risk and provides AI-generated HR recommendations using LangGraph workflows.

## Features

- **ML-Powered Predictions**: Uses a Random Forest model to predict employee attrition probability
- **AI Analysis**: Leverages LangChain and OpenAI models to generate detailed HR reports
- **Interactive UI**: Streamlit-based interface for easy data input and visualization
- **Comprehensive Reports**: Includes risk assessment, key factors, recommendations, and expected impact
- **LangGraph Workflow**: Implements a stateful agent workflow for processing predictions

## Prerequisites

- Python 3.13.7 or higher
- OpenRouter API key (for LLM access)

## Installation

1. **Clone or navigate to the project directory**:
   ```bash
   cd c:\Users\NaserAllahHasan\Desktop\harri_asses_task
   ```

2. **Install required dependencies**:
   ```bash
   pip install streamlit langchain-openai langchain-core langgraph python-dotenv joblib scikit-learn
   ```



3. **Set up environment variables**:

   Create a `.env` file in the project root directory with the following content:
   ```
   API_KEY=your_openrouter_api_key_here
   ```

   Replace `your_openrouter_api_key_here` with your actual OpenRouter API key.

4. **Verify the ML model file exists**:

   Ensure the file `best_model_random_forest.pkl` is present in the project directory.

## Project Structure

```
lanchain_tut/
├── app.py                              # Main Streamlit application
├── config.py                           # Configuration settings
├── best_model_random_forest.pkl        # Pre-trained Random Forest model
├── .env                                # Environment variables (API keys)
└── README.md                           # This file
```

## Configuration

The application uses the following configuration (defined in [config.py](config.py)):

- **ML_MODEL_NAME**: `best_model_random_forest.pkl` - Random Forest model file
- **LLM_MODEL_NAME**: `openai/gpt-oss-20b` - Language model for analysis
- **BASE_URL**: `https://openrouter.ai/api/v1` - OpenRouter API endpoint

You can modify these settings in [config.py](config.py) as needed.

## Running the Application

Start the Streamlit application with:

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`.

## Using the Application

1. **Enter Employee Information**:
   - Employee ID (required)
   - Personal details (age, income, distance from home, gender, marital status)
   - Work experience (years at company, promotions, manager relationship)
   - Department and business travel frequency
   - Job ratings (performance, work-life balance, satisfaction levels)
   - Overtime status

2. **Click "Predict Attrition Risk"**:
   - The system will process the data through the ML model
   - Generate attrition probability score
   - Create an AI-powered HR analysis report

3. **Review Results**:
   - **Attrition Risk Score**: Probability value between 0 and 1
   - **Risk Percentage**: Score converted to percentage
   - **AI-Generated Analysis**: Detailed report including:
     - Risk assessment
     - Key contributing factors
     - HR recommendations
     - Expected impact of interventions

## Input Features

The model uses 24 features for prediction:

**Numerical Features**:
- Age
- Monthly Income
- Years at Company
- Years Since Last Promotion
- Years with Current Manager
- Distance From Home
- Performance Rating (1-5)
- Work-Life Balance (1-5)
- Job Satisfaction (1-5)
- Environment Satisfaction (1-5)
- Overtime (Yes/No)

**Categorical Features** (automatically encoded):
- Gender (Female, Male, Other)
- Marital Status (Single, Married, Divorced)
- Department (HR, IT, Marketing, R&D, Sales)
- Business Travel (Non-Travel, Travel Rarely, Travel Frequently)

## How It Works

The application uses a LangGraph workflow with two main nodes:

1. **Predictor Node**:
   - Takes employee input features
   - Runs prediction using the Random Forest model
   - Outputs attrition probability score

2. **LLM Processor Node**:
   - Receives prediction score and input features
   - Generates comprehensive HR analysis using AI
   - Provides actionable recommendations

The workflow is defined as: `START → predictor → llm_processor → END`

## Troubleshooting

### Common Issues

**ModuleNotFoundError: No module named 'joblib'**
```bash
pip install joblib
```

**API Key Error**
- Verify your `.env` file contains the correct `API_KEY`
- Ensure the `.env` file is in the same directory as `app.py`

**Model File Not Found**
- Verify `best_model_random_forest.pkl` exists in the project directory
- Check the file name matches the one specified in `config.py`

**Streamlit Command Not Found**
```bash
pip install streamlit
```

## Dependencies

Key dependencies include:
- `streamlit` - Web application framework
- `langchain-openai` - LangChain OpenAI integration
- `langchain-core` - Core LangChain components
- `langgraph` - Graph-based agent workflows
- `joblib` - ML model serialization
- `python-dotenv` - Environment variable management

## API Costs

This application uses the OpenRouter API which may incur costs based on usage. The default model is `openai/gpt-oss-20b`. Check OpenRouter pricing for current rates.
