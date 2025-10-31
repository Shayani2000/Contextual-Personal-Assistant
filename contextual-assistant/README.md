# Contextual Personal Assistant

A sophisticated personal assistant system that transforms unstructured text notes into organized, actionable knowledge using AI agents.

## 🎯 Assignment Deliverables

This project fulfills all requirements of the ML Engineer assignment:

### ✅ Core Features Implemented
- **Ingestion & Organization Agent**: Complete LangChain-based agent with NLP pipeline
- **Context Management**: Dynamic user context with automatic refinement
- **Thinking Agent**: Proactive analysis generating insights and suggestions
- **Database**: SQLite with comprehensive schema for Cards, Envelopes, Context
- **Interfaces**: Both CLI and Streamlit web interface
- **Documentation**: Complete setup instructions and architecture explanation

## 🏗️ System Architecture

### Core Components
1. **Ingestion & Organization Agent**: Processes raw text into structured Cards using LangChain framework
2. **Context Management System**: Maintains dynamic user context with automatic updates
3. **Thinking Agent**: Analyzes patterns and generates proactive suggestions
4. **NLP Pipeline**: spaCy + Sentence Transformers for entity extraction and classification

### Technology Stack & Justification

**Agent Framework: LangChain**
- ✅ Robust ecosystem with extensive tool support
- ✅ Easy LLM integration (OpenAI, local models)
- ✅ Built-in agent patterns and prompt templates
- ✅ Active community and documentation

**NLP Models:**
- **spaCy**: Fast, reliable NER - perfect for entity extraction
- **Sentence Transformers**: Semantic similarity for envelope matching
- **Optional Deepseek Chat**: Enhanced classification via OpenRouter when API key provided
- **Cost-effective**: Primarily local models, API optional

**Storage: SQLite**
- ✅ Zero configuration required
- ✅ Perfect for local deployment
- ✅ ACID compliance for data integrity
- ✅ Easy to backup and migrate

**Interface: Streamlit**
- ✅ Rapid development and deployment
- ✅ Interactive widgets for data exploration
- ✅ Built-in charting capabilities
- ✅ Professional appearance with minimal code

### System Flow
```
Raw Note → NLP Processing → Card Classification → Entity Extraction → Envelope Assignment → Context Update → Insights Generation
```

## 🚀 Quick Start

### Option 1: Automated Setup (Recommended)
```bash
# Clone and setup everything automatically
git clone <repository-url>
cd contextual-assistant
python setup.py
```

### Option 2: Manual Setup
```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Download spaCy model
python -m spacy download en_core_web_sm

# Create data directory
mkdir data
```

### Configuration
Optional `.env` file for advanced features:
```env
# OpenRouter API key for Deepseek model access
OPENAI_API_KEY=your_openrouter_api_key_here  # OpenRouter uses the same format as OpenAI

# Database path (defaults to ./data/assistant.db)
DATABASE_PATH=./data/assistant.db

# Logging level
LOG_LEVEL=INFO
```

### Running the Application
```bash
# Try the demo first
python demo.py

# Start the web interface
streamlit run app.py

# Use the CLI
python cli.py process "Call Sarah about the Q3 budget next Monday"
```

## 📊 Data Models

### Card Types
- **Task**: Actionable items requiring completion
- **Reminder**: Time-based alerts and notifications  
- **Idea/Note**: General information and concept storage

### Card Entities
- `description`: Core text of the action/idea
- `date`: Extracted or inferred date/time
- `assignee`: Person or team mentioned
- `context_keywords`: Auto-extracted keywords
- `priority`: Inferred priority level
- `status`: Current state (pending, in-progress, completed)

### Envelopes
Logical groupings of related Cards representing:
- Projects
- Companies
- People
- Themes/Categories

## 🧠 Thinking Agent Design

The Thinking Agent analyzes the knowledge base to provide:

1. **Next Steps**: Suggests logical follow-up actions
2. **Recommendations**: Identifies patterns and optimization opportunities
3. **Conflict Detection**: Finds scheduling conflicts and resource overlaps
4. **Context Refinement**: Updates user context based on usage patterns

### Analysis Pipeline
```
Cards & Envelopes → Pattern Analysis → Cross-Reference → Generate Insights → Update Context
```

## 🔧 Usage Examples

### Input Examples
```
"Call Sarah about the Q3 budget next Monday"
→ Task Card: Call Sarah | Date: next Monday | Context: Q3 budget

"Idea: new logo should be blue and green"  
→ Idea Card: Logo design | Keywords: blue, green, branding

"Remember to pick up milk on the way home"
→ Reminder Card: Pick up milk | Context: home, shopping
```

### API Usage
```python
from src.agents.ingestion_agent import IngestionAgent

agent = IngestionAgent()
result = agent.process_note("Call John about the project deadline")
print(result.card_type)  # "Task"
print(result.entities)   # {"assignee": "John", "context": "project deadline"}
```

## 🧪 Testing
```bash
# Run all tests
pytest

# Run specific test
pytest tests/test_ingestion_agent.py

# Run with coverage
pytest --cov=src tests/
```

## 📁 Project Structure
```
contextual-assistant/
├── src/
│   ├── agents/           # Core agent implementations
│   ├── models/           # Data models and schemas
│   ├── nlp/             # NLP processing components
│   ├── storage/         # Database and persistence
│   └── utils/           # Utility functions
├── tests/               # Test suite
├── data/                # Local data storage
├── app.py               # Streamlit web interface
├── cli.py               # Command-line interface
└── requirements.txt     # Dependencies
```

## 🔄 Development Workflow

1. **Input Processing**: Raw text → Structured data
2. **Classification**: Determine Card type (Task/Reminder/Idea)
3. **Entity Extraction**: Extract key information using NER
4. **Envelope Assignment**: Group Cards by context
5. **Context Update**: Refine user context dynamically

## 🚧 Future Enhancements

- [ ] Multi-language support
- [ ] Voice input integration
- [ ] Mobile app interface
- [ ] Advanced analytics dashboard
- [ ] Team collaboration features
- [ ] Integration with external tools (calendar, email, etc.)

## 📝 License

MIT License - see LICENSE file for details.