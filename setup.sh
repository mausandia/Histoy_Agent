#!/bin/bash
# First-time setup for AI_Engineering project (M1 Mac)

echo "=== AI Engineering Setup ==="

# 1. Python environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Environment file
if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env — add your ANTHROPIC_API_KEY"
fi

# 3. Ollama models (M1 optimized via Metal)
echo ""
echo "Pulling Ollama models (requires Ollama running)..."
ollama pull llama3.2:3b
ollama pull nomic-embed-text

echo ""
echo "Setup complete. Run: source .venv/bin/activate"
echo "Then: python Level1_Fundamentals/01_tokenization/tokenization.py"
