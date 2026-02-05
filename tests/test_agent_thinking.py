import sys
import os
import unittest
import json

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import agent_fix_single_file, MockLLM, llm

class TestAgentThinking(unittest.TestCase):
    def test_thinking_propagation(self):
        # We need to ensure we are using the MockLLM or a compliant LLM
        # For this test, we assume the environment might be using the MockLLM defined in app.py
        # or we force it if possible.
        # Since I can't easily mock 'llm' global variable from here without reloading module trickery,
        # I will rely on the fact that if LLAMA_AVAILABLE is false (which it is in this environment),
        # it uses MockLLM.

        # However, agent_fix_single_file will fail if the file doesn't exist.
        # So I need to create a dummy file.
        dummy_path = "workspace/dummy_test.py"
        os.makedirs("workspace", exist_ok=True)
        with open(dummy_path, "w") as f:
            f.write("print('hello')")

        try:
            # The MockLLM returns a specific JSON.
            # Note: The current MockLLM implementation in app.py returns a JSON with "files": [src/app.py, ...]
            # agent_fix_single_file warns if files don't match but processes them.

            result = agent_fix_single_file(dummy_path, "error logs", "instruction")

            print("Result:", result)

            self.assertIn("thinking", result)
            self.assertTrue(result["thinking"]) # Should not be empty if MockLLM provides it

        finally:
            if os.path.exists(dummy_path):
                os.remove(dummy_path)

if __name__ == '__main__':
    unittest.main()
