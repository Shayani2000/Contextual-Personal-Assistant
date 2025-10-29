#!/usr/bin/env python3
"""
Setup script for the Contextual Personal Assistant
"""

import os
import sys
import subprocess
import platform
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e.stderr}")
        return False

def check_python_version():
    """Check if Python version is 3.8+"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"❌ Python 3.8+ required. Current version: {version.major}.{version.minor}")
        return False
    print(f"✅ Python version {version.major}.{version.minor}.{version.micro} is compatible")
    return True

def create_directories():
    """Create necessary directories"""
    directories = ["data", "logs"]
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"✅ Created directory: {directory}")

def install_dependencies():
    """Install Python dependencies"""
    print("📦 Installing Python dependencies...")
    
    # Upgrade pip first
    if not run_command(f"{sys.executable} -m pip install --upgrade pip", "Upgrading pip"):
        return False
    
    # Install requirements
    if not run_command(f"{sys.executable} -m pip install -r requirements.txt", "Installing dependencies"):
        return False
    
    return True

def download_spacy_model():
    """Download spaCy English model"""
    return run_command(f"{sys.executable} -m spacy download en_core_web_sm", "Downloading spaCy English model")

def setup_environment():
    """Set up environment variables"""
    env_file = Path(".env")
    if not env_file.exists():
        print("📝 Creating .env file...")
        with open(".env", "w") as f:
            f.write("""# Contextual Personal Assistant Environment Variables

# Database configuration
DATABASE_PATH=./data/assistant.db

# Logging level (DEBUG, INFO, WARNING, ERROR)
LOG_LEVEL=INFO

# Optional: OpenAI API key for advanced features
# OPENAI_API_KEY=your_openai_api_key_here

# Model configurations
SPACY_MODEL=en_core_web_sm
SENTENCE_TRANSFORMER_MODEL=all-MiniLM-L6-v2

# Agent settings
MAX_CONTEXT_KEYWORDS=5
DEFAULT_ENVELOPE_THRESHOLD=0.7
""")
        print("✅ Created .env file")
    else:
        print("✅ .env file already exists")

def test_installation():
    """Test the installation"""
    print("🧪 Testing installation...")
    
    try:
        # Test imports
        from src.agents.ingestion_agent import IngestionAgent
        from src.storage.database import DatabaseManager
        print("✅ Core modules import successfully")
        
        # Test database creation
        db_manager = DatabaseManager()
        print("✅ Database initialization successful")
        
        # Test spaCy model
        import spacy
        nlp = spacy.load("en_core_web_sm")
        print("✅ spaCy model loads successfully")
        
        print("🎉 Installation test passed!")
        return True
        
    except Exception as e:
        print(f"❌ Installation test failed: {str(e)}")
        return False

def print_next_steps():
    """Print next steps for the user"""
    print("""
🎉 Setup Complete!

Next steps:
1. Try the CLI interface:
   python cli.py process "Call Sarah about the meeting"

2. Start the web interface:
   streamlit run app.py

3. Run tests:
   pytest tests/

4. View available commands:
   python cli.py --help

📚 Documentation:
   - README.md contains detailed information
   - Check the src/ directory for code organization
   - Visit the web interface for interactive exploration

🔧 Configuration:
   - Edit .env file to customize settings
   - Add OpenAI API key for enhanced features
   - Adjust model settings as needed

Happy organizing! 🧠✨
""")

def main():
    """Main setup function"""
    print("🧠 Contextual Personal Assistant Setup")
    print("=====================================\n")
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Create directories
    create_directories()
    
    # Install dependencies
    if not install_dependencies():
        print("❌ Failed to install dependencies. Please check your internet connection and try again.")
        sys.exit(1)
    
    # Download spaCy model
    if not download_spacy_model():
        print("⚠️  Failed to download spaCy model. You may need to run this manually:")
        print("   python -m spacy download en_core_web_sm")
    
    # Setup environment
    setup_environment()
    
    # Test installation
    if test_installation():
        print_next_steps()
    else:
        print("""
❌ Installation test failed. Common solutions:

1. Make sure all dependencies installed correctly:
   pip install -r requirements.txt

2. Download spaCy model manually:
   python -m spacy download en_core_web_sm

3. Check Python version (3.8+ required):
   python --version

4. Try running from project root directory

5. Check error messages above for specific issues
""")
        sys.exit(1)

if __name__ == "__main__":
    main()