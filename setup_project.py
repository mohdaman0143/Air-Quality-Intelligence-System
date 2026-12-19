
from pathlib import Path

# Main project directory
BASE_DIR = Path(".")

# All project folders
folders = [
    "data/raw",
    "data/processed",
    "data/external",
    "notebooks",
    "src",
    "sql",
    "models",
    "app",
    "reports",
    "screenshots"
]

# Create folders
for folder in folders:
    (BASE_DIR / folder).mkdir(
        parents=True,
        exist_ok=True
    )
    print(f"Created folder: {folder}")

# Files and their initial contents
files = {
    "src/__init__.py": "",
    "src/collect_data.py": "# Data collection code\n",
    "src/clean_data.py": "# Data cleaning code\n",
    "src/database.py": "# Database connection code\n",
    "src/features.py": "# Feature engineering code\n",
    "src/train.py": "# Machine learning training code\n",
    "src/predict.py": "# Prediction code\n",

    "sql/schema.sql": "-- Database schema\n",
    "sql/queries.sql": "-- SQL analysis queries\n",

    "app/streamlit_app.py": "# Streamlit dashboard\n",

    "notebooks/README.md": "# Jupyter Notebooks\n",

    "requirements.txt": "",
    ".env": "OPENAQ_API_KEY=PASTE_YOUR_API_KEY_HERE\n",
    ".env.example": "OPENAQ_API_KEY=your_api_key_here\nDATABASE_URL=your_database_url_here\n",

    ".gitignore": """venv/
.env
__pycache__/
*.pyc
.ipynb_checkpoints/
data/raw/
models/
.DS_Store
""",

    "README.md": """# Air Quality Prediction & Intelligence System

## Project Overview

Real-world air quality analysis and forecasting.

## Technologies
- Python
- Pandas
- NumPy
- SQL
- PostgreSQL
- Scikit-learn
- XGBoost
- Streamlit

## Dataset
CPCB and OpenAQ

## Features
- Air quality analysis
- Pollution trends
- Machine learning forecasting
- Interactive dashboard
"""
}

# Create files
for filename, content in files.items():
    file_path = BASE_DIR / filename

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if not file_path.exists():
        file_path.write_text(
            content,
            encoding="utf-8"
        )
        print(f"Created file: {filename}")
    else:
        print(f"Already exists: {filename}")

print("\nProject structure created successfully!")
