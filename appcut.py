import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set page config
st.set_page_config(
    page_title="College Cutoff Predictor",
    page_icon="🎓",
    layout="wide"
)

# Title and description
st.title("🎓 College Cutoff Predictor")
st.markdown("Predict college and department based on cutoff marks and community")

# Initialize session state
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
    st.session_state.model = None
    st.session_state.le_community = None
    st.session_state.le_target = None
    st.session_state.data = None

# File upload section
st.sidebar.header("📁 Data Upload")
uploaded_file = st.sidebar.file_uploader(
    "Upload your cutoff CSV file", 
    type=['csv'],
    help="Upload a CSV file with columns: college_name, department, low_mark, high_mark, community"
)

def load_and_train_model(data_file):
    """Load data and train the model"""
    try:
        # Loading the data
        if isinstance(data_file, str):
            data = pd.read_csv(data_file)
        else:
            data = pd.read_csv(data_file)
        
        # Cleaning the data: Remove rows with missing or invalid values
        data = data.dropna()
        data = data[data['low_mark'].apply(lambda x: isinstance(x, (int, float)) and not np.isnan(x))]
        data = data[data['high_mark'].apply(lambda x: isinstance(x, (int, float)) and not np.isnan(x))]
        
        # Creating a combined target variable (college_name + department)
        data['target'] = data['college_name'] + ' - ' + data['department']
        
        # Encoding categorical features
        le_community = LabelEncoder()
        le_target = LabelEncoder()
        
        data['community_encoded'] = le_community.fit_transform(data['community'])
        data['target_encoded'] = le_target.fit_transform(data['target'])
        
        # Creating a single 'cutoff' feature by averaging 'low_mark' and 'high_mark'
        data['cutoff'] = (data['low_mark'] + data['high_mark']) / 2
        
        # Defining features and target
        X = data[['cutoff', 'community_encoded']]
        y = data['target_encoded']
        
        # Splitting the data: 60% train, 20% validation, 20% test
        X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42)
        
        # Initializing and training the Random Forest Classifier
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        # Evaluating on validation set
        y_val_pred = model.predict(X_val)
        val_accuracy = accuracy_score(y_val, y_val_pred)
        
        # Evaluating on test set
        y_test_pred = model.predict(X_test)
        test_accuracy = accuracy_score(y_test, y_test_pred)
        
        return model, le_community, le_target, data, val_accuracy, test_accuracy, X_val, y_val, X_test, y_test
        
    except Exception as e:
        st.error(f"Error loading and training model: {str(e)}")
        return None, None, None, None, None, None, None, None, None, None

def predict_college_department(cutoff, community, model, le_community, le_target):
    """Predict college and department"""
    try:
        community_encoded = le_community.transform([community])[0]
        input_data = [[cutoff, community_encoded]]
        prediction = model.predict(input_data)
        predicted_label = le_target.inverse_transform(prediction)[0]
        college, department = predicted_label.split(' - ', 1)
        
        # Get prediction probability
        prediction_proba = model.predict_proba(input_data)[0]
        max_proba = np.max(prediction_proba)
        
        return {'college': college, 'department': department, 'confidence': max_proba}
    except ValueError as e:
        return f"Error: {str(e)}. Ensure the community is valid."
    except Exception as e:
        return f"An error occurred: {str(e)}"

# Main app logic
if uploaded_file is not None:
    if not st.session_state.model_trained:
        with st.spinner("Training model... Please wait."):
            results = load_and_train_model(uploaded_file)
            model, le_community, le_target, data, val_accuracy, test_accuracy, X_val, y_val, X_test, y_test = results
            
            if model is not None:
                st.session_state.model = model
                st.session_state.le_community = le_community
                st.session_state.le_target = le_target
                st.session_state.data = data
                st.session_state.model_trained = True
                
                st.success("✅ Model trained successfully!")
                
                # Display model performance
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Validation Accuracy", f"{val_accuracy:.2%}")
                with col2:
                    st.metric("Test Accuracy", f"{test_accuracy:.2%}")

# Prediction section
if st.session_state.model_trained:
    st.header("🔮 Make Predictions")
    
    col1, col2 = st.columns(2)
    
    with col1:
        cutoff_input = st.number_input(
            "Enter Cutoff Mark", 
            min_value=0.0, 
            max_value=300.0, 
            value=194.0,
            step=0.1,
            help="Enter the cutoff mark (0-300)"
        )
    
    with col2:
        # Get unique communities from the data
        communities = st.session_state.le_community.classes_
        community_input = st.selectbox(
            "Select Community", 
            communities,
            help="Select the community category"
        )
    
    if st.button("🎯 Predict College & Department", type="primary"):
        prediction = predict_college_department(
            cutoff_input, 
            community_input, 
            st.session_state.model,
            st.session_state.le_community,
            st.session_state.le_target
        )
        
        if isinstance(prediction, dict):
            st.success("Prediction Results:")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("🏫 College", prediction['college'])
            with col2:
                st.metric("📚 Department", prediction['department'])
            with col3:
                st.metric("🎯 Confidence", f"{prediction['confidence']:.2%}")
        else:
            st.error(prediction)

# Data visualization section
if st.session_state.model_trained and st.session_state.data is not None:
    st.header("📊 Data Insights")
    
    data = st.session_state.data
    
    tab1, tab2, tab3 = st.tabs(["Dataset Overview", "Distribution Analysis", "Community Analysis"])
    
    with tab1:
        st.subheader("Dataset Information")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Records", len(data))
        with col2:
            st.metric("Colleges", data['college_name'].nunique())
        with col3:
            st.metric("Departments", data['department'].nunique())
        with col4:
            st.metric("Communities", data['community'].nunique())
        
        st.subheader("Sample Data")
        st.dataframe(data[['college_name', 'department', 'low_mark', 'high_mark', 'cutoff', 'community']].head(10))
    
    with tab2:
        st.subheader("Cutoff Distribution")
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        
        ax[0].hist(data['cutoff'], bins=30, alpha=0.7, color='skyblue')
        ax[0].set_title('Distribution of Cutoff Marks')
        ax[0].set_xlabel('Cutoff')
        ax[0].set_ylabel('Frequency')
        
        sns.boxplot(data=data, y='cutoff', ax=ax[1])
        ax[1].set_title('Cutoff Box Plot')
        
        plt.tight_layout()
        st.pyplot(fig)
    
    with tab3:
        st.subheader("Community-wise Analysis")
        community_stats = data.groupby('community')['cutoff'].agg(['mean', 'min', 'max', 'count']).round(2)
        st.dataframe(community_stats)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.boxplot(data=data, x='community', y='cutoff', ax=ax)
        ax.set_title('Cutoff Distribution by Community')
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)

# Instructions section
else:
    st.info("👆 Please upload a CSV file to get started!")
    
    st.header("📋 Instructions")
    st.markdown("""
    1. **Upload your CSV file** using the file uploader in the sidebar
    2. **Required columns** in your CSV:
       - `college_name`: Name of the college
       - `department`: Department name
       - `low_mark`: Minimum cutoff mark
       - `high_mark`: Maximum cutoff mark  
       - `community`: Community category (e.g., OC, BC, BCM, MBC, SC)
    3. **Wait for model training** to complete
    4. **Enter cutoff mark and select community** to get predictions
    5. **View data insights** in the visualization tabs
    """)
    
    st.header("📝 Sample CSV Format")
    sample_data = pd.DataFrame({
        'college_name': ['College A', 'College B', 'College C'],
        'department': ['Computer Science', 'Mechanical', 'Electrical'],
        'low_mark': [180, 160, 170],
        'high_mark': [200, 180, 190],
        'community': ['OC', 'BC', 'MBC']
    })
    st.dataframe(sample_data)

# Footer
st.markdown("---")
st.markdown("Built with ❤️ using Streamlit")
