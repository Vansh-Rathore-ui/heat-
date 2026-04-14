# City Prediction Model

A machine learning model that predicts Indian cities based on weather and environmental features. The model uses a RandomForest classifier trained on climate data including temperature, humidity, rainfall, wind speed, AQI, and other meteorological parameters.

## Features

- **Multi-class Classification**: Predicts city from weather features
- **Feature Engineering**: Automatic creation of derived features (temp_range, heat_stress, dryness_index, etc.)
- **Production Ready**: Includes training, inference, and testing scripts
- **Cross-validation**: 5-fold stratified cross-validation for robust evaluation
- **Top-K Predictions**: Returns multiple city predictions with confidence scores
- **Interactive Mode**: CLI interface for real-time predictions

## Installation

1. Clone the repository and navigate to the project directory

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Dataset Requirements

The training dataset must be a CSV file with the following required columns:

- `Temperature_Max (°C)` - Maximum temperature
- `Temperature_Min (°C)` - Minimum temperature
- `Temperature_Avg (°C)` - Average temperature
- `Humidity (%)` - Humidity percentage
- `Rainfall (mm)` - Rainfall in millimeters
- `Wind_Speed (km/h)` - Wind speed
- `AQI` - Air Quality Index
- `Pressure (hPa)` - Atmospheric pressure
- `Cloud_Cover (%)` - Cloud cover percentage
- `City` - Target variable (city name)

Optional columns:
- `Date` - Date for seasonal feature extraction
- `State` - State information (not used in model)

## Usage

### Training the Model

Train the model on your dataset:

```bash
python train.py --data Indian_Climate_Dataset_2024_2025.csv --output model/
```

This will:
- Load and preprocess the data
- Engineer additional features
- Train a RandomForest classifier with 300 estimators
- Perform 5-fold cross-validation
- Save model artifacts to the specified output directory

Output artifacts:
- `city_model.pkl` - Trained model pipeline
- `label_encoder.pkl` - Label encoder for city names
- `model_meta.pkl` - Model metadata (version, accuracy, feature list)

### Making Predictions

Run with built-in example:
```bash
python predict.py
```

Predict from JSON file:
```bash
python predict.py --input input.json
```

Interactive mode:
```bash
python predict.py --interactive
```

Custom model directory:
```bash
python predict.py --model path/to/model/ --top_k 5
```

### Custom Testing

Interactive testing script with predefined examples:

```bash
python test_custom.py
```

Options:
1. Enter custom weather data
2. Test with predefined examples (Delhi, Mumbai, Chandigarh)
3. Exit

## Input Format

For prediction, provide a JSON object with the following structure:

```json
{
  "Temperature_Max (°C)": 42.5,
  "Temperature_Min (°C)": 28.0,
  "Temperature_Avg (°C)": 35.2,
  "Humidity (%)": 55.0,
  "Rainfall (mm)": 0.0,
  "Wind_Speed (km/h)": 12.0,
  "AQI": 148.0,
  "Pressure (hPa)": 1002.0,
  "Cloud_Cover (%)": 20.0,
  "Date": "2024-05-15",
  "State": "Rajasthan"
}
```

## Model Architecture

- **Algorithm**: RandomForest Classifier
- **Estimators**: 300
- **Max Depth**: None (unlimited)
- **Min Samples Split**: 4
- **Min Samples Leaf**: 2
- **Max Features**: sqrt
- **Class Weight**: balanced
- **Preprocessing**: StandardScaler with median imputation

### Engineered Features

- `temp_range` - Temperature max minus min
- `temp_humidity` - Temperature avg multiplied by humidity
- `heat_stress` - Temperature max plus humidity minus wind speed
- `dryness_index` - Temperature max minus rainfall
- `air_stress` - AQI multiplied by temperature max
- `month` - Month extracted from date (if available)
- `season` - Season (1=Winter, 2=Spring, 3=Summer, 4=Autumn)

## Performance

The model is evaluated using:
- 5-fold stratified cross-validation
- Out-of-bag (OOB) score
- Test set accuracy
- Classification report (precision, recall, F1-score)

## Project Structure

```
.
├── train.py              # Training script
├── predict.py            # Inference script
├── test_custom.py        # Interactive testing
├── requirements.txt      # Python dependencies
├── .gitignore           # Git ignore rules
├── README.md            # This file
├── model/               # Model artifacts directory
│   ├── city_model.pkl
│   ├── label_encoder.pkl
│   └── model_meta.pkl
└── Indian_Climate_Dataset_2024_2025.csv  # Training data
```

## Requirements

- Python 3.8+
- pandas >= 1.5.0
- numpy >= 1.21.0
- scikit-learn >= 1.2.0
- joblib >= 1.2.0

## License

This project is provided as-is for educational and research purposes.
# heat-
