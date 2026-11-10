# Executar testes unitários
C:\Users\rodri\.local\bin\python3.14.exe -m unittest discover -s tests -v
# Executar demonstração detalhada + benchmark em lote
C:\Users\rodri\.local\bin\python3.14.exe main.py --load 16 --diversity 0.5 --strategy Disagreement --w1 0.5 --episodes 60
# Executar com um LLM open-source local via HuggingFace Transformers
C:\Users\rodri\.local\bin\python3.14.exe main.py --llm-mode huggingface --model Qwen/Qwen2.5-1.5B-Instruct