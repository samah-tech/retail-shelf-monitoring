# AI-Based Retail Shelf Monitoring

This project is an AI-based system for monitoring retail shelves using computer vision.  
It detects products on shelves, analyzes shelf conditions, and identifies stock shortages and visual gaps.

## Key Features
- Product detection using a YOLO-based model
- Shelf zoning using polygon annotations (LabelMe)
- Baseline-based comparison of shelf conditions
- Detection of low stock levels and visual gaps
- Configurable business thresholds

## Tech Stack
- Python
- YOLO (Ultralytics)
- OpenCV
- Streamlit
- LabelMe
- SQLite

## Project Structure


- **app.py** – Streamlit application  
- **src/** – Core logic  
- **configs/** – Zones & thresholds  
- **tools/** – Utilities & scripts  
- **data/** – Baseline database (local)




## How to Run
1. Install dependencies:
```bash
pip install -r requirements.txt


## Run the app
streamlit run app.py
