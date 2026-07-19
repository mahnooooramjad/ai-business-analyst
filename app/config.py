# Load environment variables from a local .env file if it exists.
from dotenv import load_dotenv

# Read environment variables from .env into process environment values.
load_dotenv()

# Access operating-system environment variables and path tools.
import os
from pathlib import Path

# Store the absolute path to this file.
_THIS_FILE = Path(__file__).resolve()

# Store the absolute path to the app folder.
APP_DIR = _THIS_FILE.parent

# Store the absolute path to the project root folder.
PROJECT_ROOT = APP_DIR.parent

# Store the absolute path to the data folder.
DATA_DIR = PROJECT_ROOT / "data"

# Store the absolute path to the sample-data folder.
SAMPLE_DATA_DIR = DATA_DIR / "sample"

# Store the absolute path to the SQLite file we will use.
SQLITE_DB_PATH = DATA_DIR / "business_analyst.db"

# Store the absolute path to the Chroma vector-store folder.
VECTORSTORE_DIR = DATA_DIR / "vectorstore"

# Store the absolute path to where generated charts will be saved.
CHARTS_DIR = DATA_DIR / "charts"

# Read the OpenAI API key from environment variables.
# Default to an empty string so imports do not crash if key is missing.
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# Ensure key folders exist so later steps can write files safely.
DATA_DIR.mkdir(parents=True, exist_ok=True)
SAMPLE_DATA_DIR.mkdir(parents=True, exist_ok=True)
VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
CHARTS_DIR.mkdir(parents=True, exist_ok=True)
