# Magic Recommendations System

A comprehensive recommendation system for beauty salon services using advanced machine learning techniques including sentiment analysis and TOPSIS multi-criteria decision making.

## 📋 Overview

This project implements a sophisticated recommendation engine for beauty salon services that combines:

- **Sentiment Analysis**: Romanian language sentiment classification using fine-tuned XLM-RoBERTa
- **Multi-Criteria Decision Making**: TOPSIS algorithm for ranking service providers
- **Content-Based Filtering**: Advanced matching based on customer preferences and worker characteristics
- **Historical Data Integration**: Learning from past interactions and feedback

## 🏗️ Project Structure

```
├── generated_csv_files/              # Original generated datasets
├── generated_csv_files_better_columns/ # Cleaned datasets with standardized columns
├── generated_ipynb_files/            # Jupyter notebooks for data generation
├── results_ro/                       # Trained sentiment analysis model
├── sentiment_analysis.ipynb         # Main sentiment analysis training notebook
├── Topsis.ipynb                     # TOPSIS recommendation system implementation
└── requirements.txt                  # Python dependencies
```

## 🚀 Features

### 1. Sentiment Analysis

- **Model**: Fine-tuned XLM-RoBERTa for Romanian text classification
- **Classes**: Positive (pozitiv), Negative (negativ), Neutral (neutru)
- **Performance**: 93.4% accuracy, 93.4% F1-macro score
- **Application**: Analyzes customer feedback to improve recommendations

### 2. TOPSIS Recommendation Engine

- **Multi-criteria Decision Making**: Considers 15+ factors for matching
- **Dynamic Weighting**: Adjusts importance based on customer preferences
- **Real-time Filtering**: Timeslot availability and booking conflicts
- **Geographic Awareness**: Distance-based scoring with exponential decay

### 3. Advanced Matching Criteria

#### Customer Preferences

- Gender and age preferences for service providers
- Communication style (conversational vs. quiet)
- Speed preferences (quick vs. thorough)
- Experience level requirements
- Budget constraints
- Distance importance

#### Worker Characteristics

- Skill level (Junior, Senior, Master, Artist)
- Personality traits (introvert/extrovert)
- Service ratings and feedback sentiment
- Language capabilities
- Employment history
- Specializations

#### Historical Data

- Past customer-worker interactions
- Service-specific experience
- Feedback sentiment analysis
- Booking patterns

## 📊 Datasets

### Core Data Files

- **customers.csv**: Customer profiles with preferences and demographics
- **employees.csv**: Service provider profiles and capabilities
- **services.csv**: Available services and requirements
- **locations.csv**: Salon locations and types
- **appointments.csv**: Historical booking data
- **feedback.csv**: Customer reviews and ratings

### Data Features

- **Customer Data**: 2,000+ customers with detailed preferences
- **Employee Data**: 150+ service providers across multiple locations
- **Services**: 20+ different beauty services
- **Locations**: Multiple salon types (unisex, men's, women's)
- **Feedback**: 1,700+ reviews with sentiment analysis

## 🛠️ Installation

1. **Clone the repository**

```bash
git clone <repository-url>
cd Magic/Recommendations
```

2. **Install dependencies**

```bash
pip install -r requirements.txt
```

3. **Verify model availability**
   The trained sentiment analysis model should be available in `results_ro/checkpoint-72/`

## 💻 Usage

### Sentiment Analysis

```python
from transformers import pipeline

# Load the trained model
classifier = pipeline(
    "text-classification",
    model="./results_ro/checkpoint-72",
    tokenizer="./results_ro/checkpoint-72"
)

# Classify Romanian text
result = classifier("Serviciul a fost excelent!")
print(result)  # [{'label': 'pozitiv', 'score': 0.99}]
```

### TOPSIS Recommendation System

```python
from Topsis import ContentMatcher

# Initialize the matcher with your data
matcher = ContentMatcher(
    clients=df_customers,
    workers=df_employees,
    servicii=df_services,
    saloane=df_locations,
    rezervari=df_appointments,
    feedback=df_feedback
)

# Get recommendations for a specific customer and service
recommendations = matcher.rank_topsis(
    client_id=1,
    serviciu_id=21,
    timeslot="2025-08-02 09:00:00",
    tolerance_minutes=30,
    enforce_free=True
)

print(recommendations.head())
```

## 🔧 Configuration

### ContentMatcher Parameters

- `tau_km`: Distance decay factor (default: 5.0)
- `history_alpha`: Historical data importance (default: 0.6)
- `recent_hire_window_days`: New employee preference window (default: 183)
- `sentiment_weight_factor`: Sentiment analysis influence (default: 2.0)
- `debug_print_weights`: Enable debug output (default: False)

### Training Parameters

The sentiment analysis model was trained with:

- **Model**: XLM-RoBERTa-base
- **Epochs**: 20 with early stopping
- **Learning Rate**: 4e-5 with cosine scheduling
- **Batch Size**: 16 with gradient accumulation
- **Max Length**: 128 tokens

## 📈 Performance Metrics

### Sentiment Analysis Results

- **Accuracy**: 93.4%
- **F1-Macro**: 93.4%
- **Precision**: 93.6% (macro average)
- **Recall**: 93.5% (macro average)

### Confusion Matrix

```
              precision    recall  f1-score   support
     negativ     0.9130    0.9545    0.9333        22
      neutru     0.9444    0.8500    0.8947        20
     pozitiv     0.9500    1.0000    0.9744        19
```

## 🎯 Key Features of the Recommendation System

1. **Intelligent Matching**: Considers 15+ criteria for optimal customer-worker pairing
2. **Dynamic Weighting**: Adjusts criteria importance based on individual preferences
3. **Real-time Availability**: Integrates timeslot and booking management
4. **Sentiment Integration**: Uses feedback sentiment to improve recommendations
5. **Geographic Optimization**: Distance-aware matching with configurable decay
6. **Experience Matching**: Matches customer experience preferences with worker levels
7. **Historical Learning**: Leverages past interactions for better recommendations

## 🔍 Example Use Cases

### 1. New Customer Matching

```python
# Find best service providers for a new customer
recommendations = matcher.rank_topsis(
    client_id=new_customer_id,
    serviciu_id=desired_service_id
)
```

### 2. Preferred Worker Availability

```python
# Check if customer's preferred worker is available
recommendations = matcher.rank_topsis(
    client_id=customer_id,
    serviciu_id=service_id,
    timeslot="2025-08-02 14:00:00",
    enforce_free=True
)
```

### 3. Sentiment-Based Filtering

```python
# Process feedback and update recommendations
processed_feedback, summary = process_feedback(
    df_feedback,
    model_dir="./results_ro/checkpoint-72"
)
```

## 📚 Technical Details

### Dependencies

- **Transformers**: 4.48.0 (Hugging Face)
- **PyTorch**: 2.5.1
- **Pandas**: 1.3.5
- **NumPy**: 1.26.4
- **Scikit-learn**: 1.6.1
- **Datasets**: 3.2.0

### Model Architecture

- **Base Model**: XLM-RoBERTa-base (125M parameters)
- **Task**: Sequence Classification
- **Languages**: Optimized for Romanian text
- **Output**: 3-class classification (positive/negative/neutral)

### Algorithm Complexity

- **TOPSIS**: O(n×m) where n = workers, m = criteria
- **Distance Calculation**: Haversine formula for geographic distance
- **Sentiment Analysis**: O(k) where k = text length

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **Hugging Face** for the Transformers library and XLM-RoBERTa model
- **Romanian NLP Community** for language-specific optimizations
- **Beauty Industry Partners** for domain expertise and data validation

## 📞 Support

For questions or support, please:

1. Check the documentation in the Jupyter notebooks
2. Review the example usage above
3. Open an issue in the repository

---

**Note**: This system is designed for Romanian beauty salon services and includes Romanian language-specific optimizations for sentiment analysis and text processing.
