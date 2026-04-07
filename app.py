import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image
import os

st.set_page_config(
    page_title="Parkinson's Disease Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_resource
def load_model():
    try:
        model = joblib.load('models/best_model.pkl')
        scaler = joblib.load('models/scaler.pkl')
        with open('models/model_info.json', 'r') as f:
            model_info = json.load(f)
        return model, scaler, model_info
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        st.info("Please run main.py first to train the model!")
        return None, None, None

def create_gauge_chart(probability, title):
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=probability * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title, 'font': {'size': 24}},
        delta={'reference': 50, 'increasing': {'color': "red"}},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "darkblue"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 30], 'color': '#2ecc71'},
                {'range': [30, 70], 'color': '#f39c12'},
                {'range': [70, 100], 'color': '#e74c3c'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 50
            }
        }
    ))
    
    fig.update_layout(
        height=300,
        margin=dict(l=20, r=20, t=50, b=20),
        paper_bgcolor="white",
        font={'color': "darkblue", 'family': "Arial"}
    )
    
    return fig

def create_feature_importance_chart(features, values):
    fig = go.Figure(data=[
        go.Bar(
            x=values[:10],
            y=features[:10],
            orientation='h',
            marker=dict(
                color=values[:10],
                colorscale='Viridis',
                showscale=True
            )
        )
    ])
    
    fig.update_layout(
        title="Top 10 Most Important Features",
        xaxis_title="Importance Score",
        yaxis_title="Features",
        height=400,
        margin=dict(l=20, r=20, t=40, b=20)
    )
    
    return fig

def main():
    model, scaler, model_info = load_model()
    
    if model is None:
        st.stop()
    
    st.markdown("""
        <style>
        .main-header {
            font-size: 3rem;
            color: #2c3e50;
            text-align: center;
            font-weight: bold;
            margin-bottom: 0.5rem;
        }
        .sub-header {
            font-size: 1.5rem;
            color: #7f8c8d;
            text-align: center;
            margin-bottom: 2rem;
        }
        .stButton>button {
            width: 100%;
            background-color: #3498db;
            color: white;
            font-size: 1.2rem;
            font-weight: bold;
            padding: 0.75rem;
            border-radius: 10px;
            border: none;
            transition: all 0.3s;
        }
        .stButton>button:hover {
            background-color: #2980b9;
            transform: scale(1.05);
        }
        .prediction-box {
            padding: 2rem;
            border-radius: 10px;
            text-align: center;
            margin: 1rem 0;
        }
        .healthy-box {
            background-color: #d4edda;
            border: 2px solid #28a745;
        }
        .parkinson-box {
            background-color: #f8d7da;
            border: 2px solid #dc3545;
        }
        .info-box {
            background-color: #e3f2fd;
            padding: 1.5rem;
            border-radius: 10px;
            border-left: 5px solid #2196F3;
            margin: 1rem 0;
        }
        .metric-card {
            background-color: #f8f9fa;
            padding: 1rem;
            border-radius: 8px;
            border: 1px solid #dee2e6;
            text-align: center;
        }
        </style>
    """, unsafe_allow_html=True)
    
    st.markdown('<p class="main-header">🧠 Parkinson\'s Disease Detection System</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-Powered Early Detection through Voice Analysis</p>', unsafe_allow_html=True)
    
    tab1, tab2, tab3, tab4 = st.tabs(["🏠 Home", "🔬 Single Prediction", "📊 Batch Prediction", "📈 Model Info"])
    
    with tab1:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown('<div class="info-box">', unsafe_allow_html=True)
            st.markdown("""
            ### 👋 Welcome to the Parkinson's Disease Detection System
            
            This application uses advanced machine learning algorithms to detect early signs of 
            Parkinson's disease through voice analysis. 
            
            #### 🎯 Key Features:
            - **Accurate Detection**: Using K-Nearest Neighbors algorithm with {:.2f}% accuracy
            - **Non-Invasive**: Analysis based on voice biomarkers
            - **Fast Results**: Get predictions in seconds
            - **Easy to Use**: Simple interface for single or batch predictions
            
            #### 📋 How to Use:
            1. Navigate to **Single Prediction** tab for individual analysis
            2. Enter voice feature values or upload a CSV file
            3. Click **Predict** to get instant results
            4. View detailed probability scores and confidence levels
            
            #### ⚠️ Disclaimer:
            This tool is for research and educational purposes only. Always consult with 
            healthcare professionals for medical diagnosis and treatment.
            """.format(model_info['test_accuracy'] * 100))
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric(
                label="Model Accuracy",
                value=f"{model_info['test_accuracy']:.2%}",
                delta="Best Performer"
            )
            st.markdown('</div>', unsafe_allow_html=True)
            
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric(
                label="Model Type",
                value=model_info['model_name']
            )
            st.markdown('</div>', unsafe_allow_html=True)
            
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric(
                label="Features Analyzed",
                value=model_info['n_features']
            )
            st.markdown('</div>', unsafe_allow_html=True)
            
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric(
                label="F1-Score",
                value=f"{model_info['test_f1_score']:.2%}"
            )
            st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown("---")
        
        st.subheader("📊 Model Performance Metrics")
        
        metrics_col1, metrics_col2, metrics_col3, metrics_col4 = st.columns(4)
        
        with metrics_col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Precision", f"{model_info['test_precision']:.2%}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with metrics_col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Recall", f"{model_info['test_recall']:.2%}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with metrics_col3:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("F1-Score", f"{model_info['test_f1_score']:.2%}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with metrics_col4:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("ROC-AUC", f"{model_info['test_roc_auc']:.2%}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        if os.path.exists('results/plots/model_comparison.png'):
            st.markdown("---")
            st.subheader("🎯 Model Comparison")
            st.image('results/plots/model_comparison.png', use_container_width=True)
    
    with tab2:
        st.subheader("🔬 Single Patient Prediction")
        
        st.markdown('<div class="info-box">', unsafe_allow_html=True)
        st.info("Enter the voice analysis parameters below. All fields are required for accurate prediction.")
        st.markdown('</div>', unsafe_allow_html=True)
        
        feature_names = model_info['features']
        
        default_values = {
            'MDVP:Fo(Hz)': 119.992,
            'MDVP:Fhi(Hz)': 157.302,
            'MDVP:Flo(Hz)': 74.997,
            'MDVP:Jitter(%)': 0.00784,
            'MDVP:Jitter(Abs)': 0.00007,
            'MDVP:RAP': 0.00370,
            'MDVP:PPQ': 0.00554,
            'Jitter:DDP': 0.01109,
            'MDVP:Shimmer': 0.04374,
            'MDVP:Shimmer(dB)': 0.426,
            'Shimmer:APQ3': 0.02182,
            'Shimmer:APQ5': 0.03130,
            'MDVP:APQ': 0.02971,
            'Shimmer:DDA': 0.06545,
            'NHR': 0.02211,
            'HNR': 21.033,
            'RPDE': 0.414783,
            'DFA': 0.815285,
            'spread1': -4.813031,
            'spread2': 0.266482,
            'D2': 2.301442,
            'PPE': 0.284654
        }
        
        col1, col2 = st.columns(2)
        
        use_sample = st.checkbox("Use Sample Data", value=False)
        
        input_features = {}
        
        with col1:
            st.markdown("#### Frequency and Jitter Measures")
            for feature in feature_names[:11]:
                if use_sample:
                    input_features[feature] = st.number_input(
                        feature,
                        value=default_values.get(feature, 0.0),
                        format="%.6f",
                        key=feature
                    )
                else:
                    input_features[feature] = st.number_input(
                        feature,
                        value=0.0,
                        format="%.6f",
                        key=feature
                    )
        
        with col2:
            st.markdown("#### Shimmer and Advanced Measures")
            for feature in feature_names[11:]:
                if use_sample:
                    input_features[feature] = st.number_input(
                        feature,
                        value=default_values.get(feature, 0.0),
                        format="%.6f",
                        key=feature
                    )
                else:
                    input_features[feature] = st.number_input(
                        feature,
                        value=0.0,
                        format="%.6f",
                        key=feature
                    )
        
        st.markdown("---")
        
        col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])
        
        with col_btn2:
            predict_button = st.button("🔍 Predict", use_container_width=True)
        
        if predict_button:
            try:
                features_df = pd.DataFrame([input_features])
                features_df = features_df[feature_names]
                
                features_scaled = scaler.transform(features_df)
                
                prediction = model.predict(features_scaled)[0]
                probability = model.predict_proba(features_scaled)[0]
                
                st.markdown("---")
                st.subheader("🎯 Prediction Results")
                
                result_col1, result_col2 = st.columns(2)
                
                with result_col1:
                    if prediction == 0:
                        st.markdown('<div class="prediction-box healthy-box">', unsafe_allow_html=True)
                        st.markdown("### ✅ HEALTHY")
                        st.markdown(f"**Confidence: {probability[0]:.2%}**")
                        st.markdown('</div>', unsafe_allow_html=True)
                    else:
                        st.markdown('<div class="prediction-box parkinson-box">', unsafe_allow_html=True)
                        st.markdown("### ⚠️ PARKINSON'S DETECTED")
                        st.markdown(f"**Confidence: {probability[1]:.2%}**")
                        st.markdown('</div>', unsafe_allow_html=True)
                
                with result_col2:
                    st.plotly_chart(
                        create_gauge_chart(probability[1], "Parkinson's Probability"),
                        use_container_width=True
                    )
                
                st.markdown("---")
                st.subheader("📊 Detailed Probability Breakdown")
                
                prob_col1, prob_col2 = st.columns(2)
                
                with prob_col1:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric(
                        label="Probability of Being Healthy",
                        value=f"{probability[0]:.2%}",
                        delta=f"{(probability[0] - 0.5):.2%}" if probability[0] > 0.5 else f"{(probability[0] - 0.5):.2%}"
                    )
                    st.markdown('</div>', unsafe_allow_html=True)
                
                with prob_col2:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric(
                        label="Probability of Parkinson's",
                        value=f"{probability[1]:.2%}",
                        delta=f"{(probability[1] - 0.5):.2%}" if probability[1] > 0.5 else f"{(probability[1] - 0.5):.2%}"
                    )
                    st.markdown('</div>', unsafe_allow_html=True)
                
                fig = go.Figure(data=[
                    go.Bar(
                        x=['Healthy', "Parkinson's"],
                        y=[probability[0] * 100, probability[1] * 100],
                        marker_color=['#2ecc71', '#e74c3c'],
                        text=[f"{probability[0]:.2%}", f"{probability[1]:.2%}"],
                        textposition='auto',
                    )
                ])
                
                fig.update_layout(
                    title="Probability Comparison",
                    yaxis_title="Probability (%)",
                    height=400,
                    showlegend=False
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                st.markdown('<div class="info-box">', unsafe_allow_html=True)
                st.warning("""
                **⚠️ Important Medical Disclaimer:**
                
                This prediction is generated by a machine learning model and should NOT be used as a 
                sole basis for medical diagnosis. Please consult with qualified healthcare professionals 
                for proper medical evaluation and diagnosis.
                
                This tool is designed for:
                - Research purposes
                - Educational demonstrations
                - Preliminary screening assistance
                """)
                st.markdown('</div>', unsafe_allow_html=True)
                
            except Exception as e:
                st.error(f"Error during prediction: {str(e)}")
                st.info("Please ensure all feature values are entered correctly.")
    
    with tab3:
        st.subheader("📊 Batch Prediction from CSV File")
        
        st.markdown('<div class="info-box">', unsafe_allow_html=True)
        st.info("""
        Upload a CSV file containing multiple patient voice analysis data. 
        The CSV should have columns matching the required features.
        """)
        st.markdown('</div>', unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])
        
        if uploaded_file is not None:
            try:
                df_upload = pd.read_csv(uploaded_file)
                
                st.markdown("#### 📋 Uploaded Data Preview")
                st.dataframe(df_upload.head(10), use_container_width=True)
                
                if st.button("🔍 Run Batch Prediction", use_container_width=True):
                    with st.spinner('Processing predictions...'):
                        df_features = df_upload.copy()
                        
                        if 'status' in df_features.columns:
                            df_features = df_features.drop('status', axis=1)
                        if 'name' in df_features.columns:
                            names = df_features['name']
                            df_features = df_features.drop('name', axis=1)
                        else:
                            names = [f"Patient_{i+1}" for i in range(len(df_features))]
                        
                        df_features = df_features[feature_names]
                        
                        features_scaled = scaler.transform(df_features)
                        
                        predictions = model.predict(features_scaled)
                        probabilities = model.predict_proba(features_scaled)
                        
                        results_df = pd.DataFrame({
                            'Patient': names,
                            'Prediction': ['Healthy' if p == 0 else 'Parkinson' for p in predictions],
                            'Probability_Healthy': probabilities[:, 0],
                            'Probability_Parkinson': probabilities[:, 1],
                            'Confidence': probabilities.max(axis=1)
                        })
                        
                        st.success(f"✅ Successfully processed {len(results_df)} predictions!")
                        
                        st.markdown("---")
                        st.subheader("📊 Batch Prediction Results")
                        st.dataframe(results_df, use_container_width=True)
                        
                        csv = results_df.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Results as CSV",
                            data=csv,
                            file_name="parkinson_predictions.csv",
                            mime="text/csv",
                            use_container_width=True
                        )
                        
                        st.markdown("---")
                        st.subheader("📈 Results Summary")
                        
                        sum_col1, sum_col2, sum_col3 = st.columns(3)
                        
                        with sum_col1:
                            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                            st.metric(
                                "Total Patients",
                                len(results_df)
                            )
                            st.markdown('</div>', unsafe_allow_html=True)
                        
                        with sum_col2:
                            healthy_count = (predictions == 0).sum()
                            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                            st.metric(
                                "Healthy",
                                healthy_count,
                                delta=f"{healthy_count/len(results_df)*100:.1f}%"
                            )
                            st.markdown('</div>', unsafe_allow_html=True)
                        
                        with sum_col3:
                            parkinson_count = (predictions == 1).sum()
                            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                            st.metric(
                                "Parkinson's",
                                parkinson_count,
                                delta=f"{parkinson_count/len(results_df)*100:.1f}%"
                            )
                            st.markdown('</div>', unsafe_allow_html=True)
                        
                        fig = go.Figure(data=[
                            go.Pie(
                                labels=['Healthy', 'Parkinson'],
                                values=[healthy_count, parkinson_count],
                                marker=dict(colors=['#2ecc71', '#e74c3c']),
                                hole=0.4
                            )
                        ])
                        
                        fig.update_layout(
                            title="Prediction Distribution",
                            height=400
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
                        
            except Exception as e:
                st.error(f"Error processing file: {str(e)}")
                st.info("Please ensure your CSV file has the correct format and all required features.")
    
    with tab4:
        st.subheader("📈 Model Information & Performance")
        
        info_col1, info_col2 = st.columns(2)
        
        with info_col1:
            st.markdown('<div class="info-box">', unsafe_allow_html=True)
            st.markdown(f"""
            ### 🤖 Model Details
            
            - **Algorithm**: {model_info['model_name']}
            - **Number of Features**: {model_info['n_features']}
            - **Best Parameters**: 
            """)
            for param, value in model_info['best_parameters'].items():
                st.markdown(f"  - `{param}`: {value}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with info_col2:
            st.markdown('<div class="info-box">', unsafe_allow_html=True)
            st.markdown(f"""
            ### 📊 Performance Metrics
            
            - **Accuracy**: {model_info['test_accuracy']:.4f}
            - **Precision**: {model_info['test_precision']:.4f}
            - **Recall**: {model_info['test_recall']:.4f}
            - **F1-Score**: {model_info['test_f1_score']:.4f}
            - **ROC-AUC**: {model_info['test_roc_auc']:.4f}
            """)
            st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown("---")
        st.subheader("📋 Feature List")
        
        features_df = pd.DataFrame({
            'Feature #': range(1, len(feature_names) + 1),
            'Feature Name': feature_names
        })
        
        st.dataframe(features_df, use_container_width=True, height=400)
        
        st.markdown("---")
        
        if os.path.exists('results/plots'):
            st.subheader("📊 Visualization Gallery")
            
            plots = {
                'Model Comparison': 'results/plots/model_comparison.png',
                'Confusion Matrices': 'results/plots/confusion_matrices.png',
                'ROC Curves': 'results/plots/roc_curves.png',
                'Cross-Validation Scores': 'results/plots/cv_scores_boxplot.png',
                'KNN Analysis': 'results/plots/knn_analysis.png',
                'Correlation Heatmap': 'results/plots/correlation_heatmap.png'
            }
            
            plot_tabs = st.tabs(list(plots.keys()))
            
            for i, (title, path) in enumerate(plots.items()):
                with plot_tabs[i]:
                    if os.path.exists(path):
                        st.image(path, use_container_width=True, caption=title)
                    else:
                        st.warning(f"Plot not found: {path}")
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📖 About")
    st.sidebar.info("""
    **Parkinson's Disease Detection System**
    
    Version: 1.0.0
    
    This application uses machine learning 
    to detect Parkinson's disease through 
    voice analysis.
    
    **Dataset**: UCI Parkinson's Dataset
    - 195 samples
    - 22 voice features
    
    **Created for**: Final Year Project
    """)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### ⚙️ Settings")
    
    if st.sidebar.button("🔄 Reload Model"):
        st.cache_resource.clear()
        st.rerun()
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📞 Support")
    st.sidebar.markdown("""
    For questions or support:
    - 📧 Email: support@example.com
    - 🌐 Website: www.example.com
    """)

if __name__ == "__main__":
    main()