#!/usr/bin/env python3
"""
test_custom.py - Custom Input Testing Script
Interactive script to test the city prediction model with custom weather data
"""

import os
import sys
import json
import joblib
import pandas as pd
import numpy as np

# Add current directory to path to import from predict.py
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from predict import load_artifacts, engineer_features, validate_input, predict_city

def get_user_input():
    """Get weather data from user input"""
    print("\n" + "="*60)
    print("  ENTER WEATHER DATA FOR CITY PREDICTION")
    print("="*60)
    
    input_data = {}
    
    # Required fields
    print("\n[Required Fields]")
    input_data["Temperature_Max (°C)"] = float(input("Maximum Temperature (°C): "))
    input_data["Temperature_Min (°C)"] = float(input("Minimum Temperature (°C): "))
    input_data["Temperature_Avg (°C)"] = float(input("Average Temperature (°C): "))
    input_data["Humidity (%)"] = float(input("Humidity (%): "))
    input_data["Rainfall (mm)"] = float(input("Rainfall (mm): "))
    input_data["Wind_Speed (km/h)"] = float(input("Wind Speed (km/h): "))
    input_data["AQI"] = int(input("Air Quality Index (AQI): "))
    input_data["Pressure (hPa)"] = float(input("Pressure (hPa): "))
    input_data["Cloud_Cover (%)"] = float(input("Cloud Cover (%): "))
    
    # Optional fields
    print("\n[Optional Fields - Press Enter to skip]")
    date_input = input("Date (YYYY-MM-DD): ").strip()
    if date_input:
        input_data["Date"] = date_input
    
    state_input = input("State: ").strip()
    if state_input:
        input_data["State"] = state_input
    
    return input_data

def test_with_examples():
    """Test with predefined examples"""
    examples = [
        {
            "name": "Hot Summer Day - Delhi",
            "data": {
                "Temperature_Max (°C)": 40.2,
                "Temperature_Min (°C)": 28.5,
                "Temperature_Avg (°C)": 34.4,
                "Humidity (%)": 45.0,
                "Rainfall (mm)": 0.0,
                "Wind_Speed (km/h)": 8.5,
                "AQI": 185,
                "Pressure (hPa)": 1005.2,
                "Cloud_Cover (%)": 15.0,
                "Date": "2024-05-15",
                "State": "Delhi"
            }
        },
        {
            "name": "Monsoon Day - Mumbai",
            "data": {
                "Temperature_Max (°C)": 32.1,
                "Temperature_Min (°C)": 26.8,
                "Temperature_Avg (°C)": 29.5,
                "Humidity (%)": 85.0,
                "Rainfall (mm)": 125.5,
                "Wind_Speed (km/h)": 12.3,
                "AQI": 95,
                "Pressure (hPa)": 1008.7,
                "Cloud_Cover (%)": 75.0,
                "Date": "2024-07-20",
                "State": "Maharashtra"
            }
        },
        {
            "name": "Winter Day - Chandigarh",
            "data": {
                "Temperature_Max (°C)": 22.3,
                "Temperature_Min (°C)": 8.7,
                "Temperature_Avg (°C)": 15.5,
                "Humidity (%)": 60.0,
                "Rainfall (mm)": 2.1,
                "Wind_Speed (km/h)": 6.8,
                "AQI": 142,
                "Pressure (hPa)": 1015.3,
                "Cloud_Cover (%)": 35.0,
                "Date": "2024-12-10",
                "State": "Punjab"
            }
        }
    ]
    
    return examples

def main():
    print("\n" + "="*60)
    print("  CUSTOM CITY PREDICTION TESTER")
    print("="*60)
    
    # Load model
    try:
        pipeline, le, meta = load_artifacts()
        print(f"\n✓ Model loaded successfully!")
        print(f"  - Version: {meta['model_version']}")
        print(f"  - Cities: {meta['n_classes']}")
        print(f"  - Test Accuracy: {meta['test_accuracy']*100:.2f}%")
    except Exception as e:
        print(f"\n✗ Error loading model: {e}")
        print("Make sure you've trained the model first: python train.py --data Indian_Climate_Dataset_2024_2025.csv --output model/")
        return
    
    while True:
        print("\n" + "-"*60)
        print("Choose an option:")
        print("1. Enter custom weather data")
        print("2. Test with predefined examples")
        print("3. Exit")
        print("-"*60)
        
        choice = input("Enter your choice (1-3): ").strip()
        
        if choice == "1":
            try:
                input_data = get_user_input()
                print(f"\n{'='*60}")
                print("  PREDICTION RESULTS")
                print(f"{'='*60}")
                
                result = predict_city(input_data, pipeline, le, meta, top_k=5)
                
                print(f"\nPredicted City: {result['predicted_city']}")
                print(f"Confidence: {result['confidence_pct']}")
                print(f"\nTop {len(result['top_predictions'])} Predictions:")
                for i, pred in enumerate(result['top_predictions'], 1):
                    print(f"{i}. {pred['city']}: {pred['probability']:.2%}")
                
                # Show input summary
                print(f"\nInput Summary:")
                for key, value in input_data.items():
                    print(f"  {key}: {value}")
                    
            except Exception as e:
                print(f"\n✗ Error during prediction: {e}")
                
        elif choice == "2":
            examples = test_with_examples()
            print(f"\n{'='*60}")
            print("  TESTING WITH PREDEFINED EXAMPLES")
            print(f"{'='*60}")
            
            for example in examples:
                print(f"\n{'-'*40}")
                print(f"Example: {example['name']}")
                print(f"{'-'*40}")
                
                try:
                    result = predict_city(example['data'], pipeline, le, meta, top_k=3)
                    
                    print(f"Predicted City: {result['predicted_city']}")
                    print(f"Confidence: {result['confidence_pct']}")
                    print(f"Top 3 Predictions:")
                    for i, pred in enumerate(result['top_predictions'], 1):
                        print(f"  {i}. {pred['city']}: {pred['probability']:.2%}")
                        
                except Exception as e:
                    print(f"✗ Error: {e}")
                    
        elif choice == "3":
            print("\nGoodbye! 👋")
            break
            
        else:
            print("\n✗ Invalid choice. Please enter 1, 2, or 3.")

if __name__ == "__main__":
    main()
